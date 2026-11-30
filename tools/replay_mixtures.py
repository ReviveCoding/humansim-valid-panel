"""Exploratory convex combinations of E5's frozen, nonfinal contact forecasts."""
import csv
import json
from pathlib import Path
import sys


def analyze(work):
    from analysis_workspace import analysis_workspace
    with analysis_workspace(work) as (run, provenance):
        result = analyze_prepared(run)
        result['method_provenance'] = provenance
        return result


def analyze_prepared(run):
    import numpy as np
    from scipy.special import logit

    import joint_study as j

    def check(statement, reason):
        if not statement:
            raise ValueError(reason)

    def point_stats(p,y,w):
        normalized = w / np.sum(w)
        err = np.average(p-y, weights=w)
        return dict(n=len(p), yes=int(y.sum()), observed_pct=float(100*normalized@y),
                    predicted_pct=float(100*normalized@p), brier=float(normalized@(p-y)**2),
                    signed_pp=float(100*err), abs_pp=abs(float(100*err)),
                    centered_error_variance=float(normalized@((p-y)-err)**2),
                    wrong_at_boundary=int(((p==0)&(y==1)).sum()+((p==1)&(y==0)).sum()))

    def prepared_data():
        assets = j.config()
        path,adm,_,final = j.anes.setup(assets)
        lock = j.json_at(j.OUT/'lock.json')
        issued = j.load_item('contact','common')
        t,pc,fc=(j.load_item('contact',s) for s in ['ft','pc','fc'])
        for k, data in dict(contact_common=issued,contact_ft=t,contact_pc=pc,contact_fc=fc).items():
            check(j.digest(data)==lock['hashes'][k],k)
        target={k:v[~t['is_cal']] for k,v in t.items()}
        check(np.array_equal(issued['ids'],target['ids']) and not set(issued['ids']).intersection(final), 'cohort mismatch')
        y=j.observed(path,target['ids'],'contact',final)
        ok=np.isfinite(y); y=y[ok]
        target={k:v[ok] for k,v in target.items()}
        ids=target['ids']; w=adm.loc[ids,'V240103b'].to_numpy(float)
        pd=issued['E4'][ok]; fr=issued['fresh'][ok]; old=issued['E3'][ok]
        check(len(y)==1930 and int(y.sum())==201,'Published outcome counts differ')
        return assets,adm,target,pc,fc,y,w,pd,fr,old,int(lock['calibration']['contact']['first14_end_exclusive'])

    assets,adm,target,pc,fc,y,w,panel,fresh,baseline,cut=prepared_data()
    pairs=[('mix10',.1),('mix50',.5),('fresh',1.)]
    masks={'all':np.ones(len(y),bool), 'early':(target['day']>=0)&(target['day']<cut), 'late':target['day']>=cut}
    check(masks['early'].sum()+masks['late'].sum()==len(y),'Unknown issue date')
    fixed={'E3':baseline,'E4':panel,**{name:(1-lam)*panel+lam*fresh for name,lam in pairs}}
    stats={k:{stage:point_stats(p[m],y[m],w[m]) for stage,m in masks.items()} for k,p in fixed.items()}
    for key,p in fixed.items():
        masses={m:w[mask].sum()/w.sum() for m,mask in masks.items() if m!='all'}
        stats[key]['period_abs_pp']=float(sum(masses[m]*stats[key][m]['abs_pp'] for m in masses))
    rank_spread=0.
    for f,d in np.unique(np.column_stack((target['fold'],target['day'])),axis=0):
        g=(target['fold']==f)&(target['day']==d)
        rank_spread=max(rank_spread,float(np.ptp(logit(panel[g])-logit(fresh[g]))))
    check(rank_spread<1e-8,'Within issue day and fold offsets differ')
    div=np.average((panel-fresh)**2,weights=w)
    for k,l in pairs:
        lhs=stats[k]['all']['brier']
        rhs=(1-l)*stats['E4']['all']['brier']+l*stats['fresh']['all']['brier']-l*(1-l)*div
        check(abs(lhs-rhs)<2e-14,'Brier identity')
    def frame_factors(tag,group,ev=None):
        mult,groups,coeff=j.factors(j.ep.run.e2.e1.frame_design(adm,'V240001',tag))
        def indexed(ids):
            return mult(adm.loc[ids,tag+'d'].to_numpy(),adm.loc[ids,tag+'c'].to_numpy())
        return indexed(group), (indexed(ev) if ev is not None else None), groups, coeff
    pm,_,pg,px=frame_factors('V240106',pc['id'])
    fm,tm,fg,fx=frame_factors('V240103',fc['id'],target['ids'])
    covariances={k:np.zeros((3,3)) for k,_ in pairs}
    for stage,mat,groups,coeff in [('panel',pm,pg,px),('fresh',fm,fg,fx)]:
        grid={k:[] for k,_ in pairs}
        for start in range(0,len(mat),72):
            mul=mat[start:start+72]
            if stage=='panel':
                _,panel_rep=j.draw(pc,target,mul)
                fresh_rep=fresh[None,:]
                eval_factor=np.ones((len(mul),1))
            else:
                _,fresh_rep=j.draw(fc,target,mul)
                panel_rep=panel[None,:]
                eval_factor=tm[start:start+72]
            for name,l in pairs:
                pred={'ref':panel_rep, 'new':(1-l)*panel_rep+l*fresh_rep}
                grid[name].append(j.moments(pred,'ref','new',y,w,eval_factor))
        for name,_ in pairs:
            covariances[name]+=j.covariance(np.concatenate(grid[name]),groups,coeff)
    df=sum(len(g)-1 for g in pg+fg)
    contrasts={}
    for key,_ in pairs:
        point=j.moments({k:v[None,:] for k,v in fixed.items()},'E4',key,y,w,np.ones((1,1)))[0]
        ci_b, ci_abs=j.interval(assets,point,covariances[key],df)
        contrasts[key]={'delta_brier':float(point[0]),'brier95':ci_b.tolist(),
                        'delta_abs_pp':stats[key]['all']['abs_pp']-stats['E4']['all']['abs_pp'],
                        'abs95_pp':ci_abs.tolist(),'joint_pass':bool(ci_b[1]<.005 and ci_abs[1]<0)}
    ref=next(r for r in csv.DictReader((run/'aggregate/joint_contrasts.csv').open()) if (r['candidate'],r['reference'])==('fresh','E4'))
    z=contrasts['fresh']
    for val,key in [(z['delta_brier'],'delta_brier'),(z['brier95'][0],'brier95_lo'),(z['brier95'][1],'brier95_hi'),(z['delta_abs_pp'],'delta_abs_pp'),(z['abs95_pp'][0],'abs95_lo_pp'),(z['abs95_pp'][1],'abs95_hi_pp')]:
        check(abs(val-float(ref[key]))<2e-10,'Published joint contrast mismatch: '+key)
    out={'scope':'Post hoc fixed mixtures of previously issued E5 forecasts. Same 1,930 nonfinal fresh respondents.', 'stats':stats,'contrasts_vs_panel':contrasts,'delete_one_PSU_replicates':len(pm)+len(fm),'degrees_of_freedom':int(df),'max_within_day_fold_logodds_difference_range':rank_spread,'masses':masses,'final_outcomes_scored':0}
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    destination = Path(argv[1])
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Result destination already exists: ' + str(destination))
    out = analyze(Path(argv[0]).resolve())
    serialized = json.dumps(out, indent=2) + '\n'
    with destination.open('x') as stream:
        stream.write(serialized)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
