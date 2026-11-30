"""Prespecified, as-of contact calibration and bounded allocation for fresh recruits."""
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import math

import numpy as np
from scipy.special import expit, logit, xlogy, xlog1py
from scipy.stats import t

import e6_primary
from .contracts import Clock, binary, digest, require

VERSION = "contact-rate-interval-v1"
STRENGTH = "F3_common_supported"
MIX = "F3_block_brier_mix"
SETS = ("F13", "BF13")
WEIGHTS = ("balanced", "decay")
ALLOCATIONS = ("linear", "clip")


def arm_name(weight, endpoints, allocation):
    return f"rate_{weight}_{endpoints}_{allocation}"


def extra_counts():
    return {STRENGTH: 4, MIX: 4, **{arm_name(w,e,a): 5+int(e=="BF13")
            for w in WEIGHTS for e in SETS for a in ALLOCATIONS}}


def inference_arms():
    return ["F0","F1","F3","F3_common","B",*extra_counts()]


def comparisons():
    pairs=[(a,r) for a in inference_arms() for r in ("F1","F0") if a!=r]
    pairs.append((STRENGTH,"F3_common"))
    for w in WEIGHTS:
        for e in SETS:
            pairs.append((arm_name(w,e,"clip"),arm_name(w,e,"linear")))
        for m in ALLOCATIONS:
            pairs.append((arm_name(w,"BF13",m),arm_name(w,"F13",m)))
    for e in SETS:
        for m in ALLOCATIONS:pairs.append((arm_name("balanced",e,m),arm_name("decay",e,m)))
    return [list(v) for v in dict.fromkeys(pairs)]


def rules():
    return dict(version=VERSION, learning="original calibrator issue-day blocks, equal block mass",
        common="one-SE log loss; insufficient history -> zero only", mix=[0.,.5,1.],
        mix_guard="at least two issue dates; smaller move on tie; loss sign reversal after any one block -> F1",
        half_life_days=14, roster="known profile, same mode and target fold, roster mass before issue",
        proxy="strictly earlier issued forecasts from same mode; 14-day issue-age decay",
        interval="Monday-start seven-day arrival blocks, refit after each deletion, t .975 df=blocks-1",
        support="verified mode, >=2 arrival blocks, Kish >=2 and each positive target age and risk marginal present; support and Kish rechecked after each deletion",
        balance="bounded E6 age and risk marginal calibration; log(3) cap, .01 ridge, static risk cuts .05/.15",
        target="roster mean F1 + average of y minus original own issued F1; intersect probability scale by clipping both endpoints",
        endpoints=list(SETS), allocation=list(ALLOCATIONS), weights=list(WEIGHTS),
        candidates=extra_counts(), references=["F1","F0"], comparisons=comparisons(), domains=["full","selection_four"],
        tie_tolerance_pp=1e-6, cutoff_rule="fixed development boundary", default="issued F1", unissued=None)


def safe_shift(p,delta):
    p=np.asarray(p,float)
    if delta==0:return p.copy()
    result=p.copy()
    inside=(p>0)&(p<1)
    result[inside]=expit(logit(p[inside])+delta)
    return result


def strength(q,delta,y,mass,issue,now):
    """Use the archived common-grid loss and one-standard-error choice."""
    use=(delta!=0)&(np.floor(issue)<math.floor(now))
    q,delta,y,mass,days=[np.asarray(x)[use] for x in (q,delta,y,mass,np.floor(issue))]
    dates,ix=np.unique(days,return_inverse=True)
    counts=[int(np.sum(y==v)) for v in (0,1)]
    if len(dates)<2 or min(counts)<5:
        return 1.,0.,"insufficient_strength",counts
    denom=np.bincount(ix,weights=mass)
    fits=[]
    for scale in (0.,.5,1.):
        p=q.copy()
        active=(q>0)&(q<1)&(delta*scale!=0)
        p[active]=expit(logit(q[active])+delta[active]*scale)
        loss=-(xlogy(y,p)+xlog1py(1-y,-p))
        block=np.bincount(ix,weights=mass*loss)/denom
        if np.isfinite(block).all():
            fits.append((float(block.mean()),float(block.std(ddof=1)/math.sqrt(len(block))),scale))
    if not fits:return 1.,1.,"no_finite_loss",counts
    best=min(fits)
    chosen=min(s for avg,_,s in fits if avg<=best[0]+best[1])
    return chosen,chosen,"learned_zero" if chosen==0 else "learned_strength",counts


def brier_mix(f1,f3,y,mass,issue,now):
    use=np.floor(issue)<math.floor(now)
    days,ix=np.unique(np.floor(issue[use]),return_inverse=True)
    if len(days)<2:return 0.,"insufficient_mix_dates"
    w=mass[use]
    denom=np.bincount(ix,weights=w)
    def blocks(p):
        return np.bincount(ix,weights=w*(p[use]-y[use])**2)/denom
    losses=np.array([blocks(f1+a*(f3-f1)) for a in (0.,.5,1.)])
    means=losses.mean(axis=1)
    chosen=int(np.flatnonzero(means<=means.min()+1e-15)[0])
    diff=losses[chosen]-losses[0]
    if chosen and np.any((diff.sum()-diff)/(len(days)-1)>1e-15):
        return 0.,"delete_block_reversal"
    return chosen*.5,"block_brier" if chosen else "learned_zero"


def apply_move(f1,lo,hi,parameter,method):
    f1,lo,hi=map(np.asarray,(f1,lo,hi))
    if method=="clip":return np.clip(f1+parameter,lo,hi)
    return f1+abs(parameter)*((hi if parameter>=0 else lo)-f1)


def allocation(f1,lo,hi,w,band):
    """Solve both allocations at the same attainable mean. All inputs are pre-issue."""
    f1,lo,hi,w=map(lambda x:np.asarray(x,float),(f1,lo,hi,w))
    require(len(w)>0 and np.all(w>0) and np.all((0<=lo)&(lo<=f1)&(f1<=hi)&(hi<=1)),"invalid roster bounds")
    w=w/w.sum()
    mean=float(w@f1)
    wanted=float(np.clip(mean,*band))
    left,right=float(w@lo),float(w@hi)
    target=float(np.clip(wanted,left,right))
    direction=1 if target>=mean else -1
    cap=(hi-f1) if direction==1 else (f1-lo)
    needed=abs(target-mean)
    capacity=float(w@cap)
    fraction=min(1.,needed/capacity) if capacity else 0.
    shift=0.
    if needed and capacity:
        order=np.argsort(cap,kind="stable")
        radii=cap[order]; weights=w[order]
        cumulative=np.cumsum(weights*radii)
        remaining=np.maximum(0.,1-np.cumsum(weights))
        levels=cumulative+remaining*radii
        k=min(int(np.searchsorted(levels,needed)),len(w)-1)
        used=cumulative[k-1] if k else 0.
        live=remaining[k-1] if k else 1.
        shift=float(np.clip((needed-used)/live if live else radii[-1],0,radii[-1]))
    params={"linear":direction*fraction,"clip":direction*shift}
    achieved={a:float(w@apply_move(f1,lo,hi,p,a)) for a,p in params.items()}
    require(max(abs(v-target) for v in achieved.values())<=1e-10,"attainable target missed")
    return dict(lower=left,upper=right,mean=mean,desired=wanted,target=target,gap=wanted-target,
                achieved=achieved,parameters=params)


@lru_cache(maxsize=2048)
def critical(blocks):
    return float(t.ppf(.975,blocks-1))


CATEGORY_FEATURES=np.column_stack((np.repeat(np.eye(5),3,axis=0),np.tile(np.eye(3),(5,1))))


@lru_cache(maxsize=32768)
def balance_ratios(totals_bytes,goal_bytes):
    totals=np.frombuffer(totals_bytes,dtype=float)
    goal=np.frombuffer(goal_bytes,dtype=float)
    active=totals>0
    w,_,_,status=e6_primary.balance(CATEGORY_FEATURES[active],totals[active],goal,with_status=True)
    result=np.zeros(15)
    result[active]=w/totals[active]
    return result,status


@lru_cache(maxsize=4096)
def weekly_weights(category_bytes,weight_bytes,week_bytes,goal_bytes):
    category=np.frombuffer(category_bytes,dtype=np.int64)
    w=np.frombuffer(weight_bytes,dtype=float)
    week=np.frombuffer(week_bytes,dtype=np.int64)
    goal=np.frombuffer(goal_bytes,dtype=float)
    weeks=np.unique(week)
    designs={k:[] for k in WEIGHTS}
    audit={k:dict(n=len(w),blocks=len(weeks),df=max(0,len(weeks)-1),reason="ok") for k in WEIGHTS}
    for omitted in [None,*weeks]:
        keep=np.ones(len(w),bool) if omitted is None else week!=omitted
        cats=category[keep]
        weights=w[keep]
        totals=np.bincount(cats,weights=weights,minlength=15)
        missing=np.flatnonzero((goal>0)&((totals>0)@CATEGORY_FEATURES==0)).tolist()
        if not len(weights):
            for v in audit.values():v["reason"]="empty_support"
            break
        before=(totals@CATEGORY_FEATURES)/totals.sum()
        for k in WEIGHTS:
            record=audit[k]
            if record["reason"]!="ok":continue
            if omitted is not None and missing:
                record["reason"]="delete_unsupported_margins"
                continue
            if k=="balanced":
                ratios,status=balance_ratios(totals.tobytes(),goal_bytes)
                cal=weights*ratios[cats]
            else:cal=weights;status="decay"
            norm=cal/cal.sum()
            ess=float(1/(norm@norm))
            if omitted is None:
                after=(np.bincount(cats,weights=norm,minlength=15)@CATEGORY_FEATURES)
                record.update(ess=ess,max_share=float(norm.max()),unsupported=missing,
                    margin_before=float(np.max(np.abs(before-goal))),margin_after=float(np.max(np.abs(after-goal))),fit=status)
            all_weights=np.zeros(len(w));all_weights[keep]=norm
            designs[k].append(all_weights)
            why=("insufficient_arrival_blocks" if len(weeks)<2 else "unsupported_margins" if missing
                 else "insufficient_ess" if ess<2-1e-12 else "balance_failed" if status=="solver_failed" else None)
            if why:record["reason"]=("delete_" if omitted is not None else "")+why
        if all(v["reason"]!="ok" for v in audit.values()):break
    return {k:(audit[k],np.array(designs[k])) for k in WEIGHTS}


def group_rates(residual,weights,category,arrival,goal):
    # Identical case masses, references' categories, arrival blocks and target
    # margins imply identical refits; the replicate-specific residual is always fresh.
    week=np.floor((arrival+3)/7).astype(np.int64)
    fits=weekly_weights(np.asarray(category,np.int64).tobytes(),weights.tobytes(),week.tobytes(),goal.tobytes())
    result={}
    for k,(diagnosis,design) in fits.items():
        record=diagnosis.copy()
        if len(design):
            estimates=design@residual
            record.update(residual=float(estimates[0]),direction=int(np.sign(estimates[0])))
            if record["reason"]=="ok":
                reps=estimates[1:]
                se=float(np.sqrt((len(reps)-1)/len(reps)*np.sum((reps-reps.mean())**2)))
                if np.isfinite(se):record.update(se=se,half_width=critical(len(reps))*se)
                else:record["reason"]="variance_unavailable"
        result[k]=record
    return result


class PolicyLayout:
    """Immutable issue-clock, role and profile indices. No evaluation responses or weights."""
    def __init__(self,bundle,clock,events,answers):
        self.clock=clock
        self.events=events
        members={r["id"]:r for r in bundle["members"]}
        self.ids=[r["id"] for r in events]
        units=[members[i] for i in self.ids]
        self.issued=np.array([r["pred"].get("F1") is not None for r in events])
        self.time=np.array([float(r["issue"]) if r.get("issue") is not None else np.inf for r in events])
        self.pub=np.array([clock.at(u,"issue") if clock.kind!="receipt" else
            (c_time(u.get("issued_at"))) for u in units],float)
        self.folds=np.array([u["fold"] for u in units])
        self.mode=np.array([r["mode"] for r in events])
        self.B=np.array([u["B"] if u["B"] is not None else np.nan for u in units])
        self.age=np.array([u["age_band"] for u in units])
        self.risk=np.array([u["A"] if u["A"] is not None else np.nan for u in units])
        self.cal=np.array([i for i,r in enumerate(units) if r["role"]=="fresh_cal"],int)
        self.cal_ids=[self.ids[i] for i in self.cal]
        self.y=np.array([answers.get(i,np.nan) for i in self.cal_ids],float)
        self.arrival=np.array([clock.arrival(units[i]) for i in self.cal],float)
        self.inactive=np.array([c_time(units[i]["inactive_at"]) if units[i].get("inactive_at") else np.inf
                                for i in self.cal])
        self.pairrisk=np.full((len(self.cal),5),np.nan)
        for j,i in enumerate(self.cal):
            for f,p in events[i].get("pair_issues",{}).items():
                if "F1" in p and "F0" in p:self.pairrisk[j,int(f)]=p["A"]
        roster=bundle["roster"]
        self.roster_ids=[r["id"] for r in roster]
        self.roster_pre=np.array([clock.at(r,"profile") for r in roster],float)
        self.roster_mass=np.array([r.get("roster_weight",1.) for r in roster],float)
        require(np.isfinite(self.roster_mass).all() and (self.roster_mass>0).all(),"invalid preissue roster weights")
        self.rf=np.array([r.get("risk_fold",r.get("fold",-1)) for r in roster])
        self.rm=np.array([r["mode"] for r in roster])
        self.rb=np.array([r.get("B",np.nan) for r in roster],float)
        self.rx=np.array([int(r["age_band"])*3+int(np.digitize(r["A"],[.05,.15])) for r in roster],int)
        self.cal_mode=self.mode[self.cal]
        self.cells=defaultdict(list)
        for i in range(len(events)):
            if self.issued[i] and np.isfinite(self.time[i]):
                self.cells[self.time[i],self.folds[i],self.mode[i]].append(i)
        # Floating-point sums and nonlinear fits use a canonical order even when
        # the native issuer and a design checkpoint supply different row orders.
        cal_order=np.argsort(self.cal_ids,kind="stable")
        roster_order=np.argsort(self.roster_ids,kind="stable")
        event_order=np.argsort(self.ids,kind="stable")
        self.plans=[]
        self.cal_index={p:i for i,p in enumerate(self.cal_ids)}
        for (now,fold,mode),indices in sorted(self.cells.items()):
            calok=(self.arrival<now)&(self.pub[self.cal]<now)&(self.cal_mode==mode)&self.issued[self.cal]
            eligible=calok&(now<self.inactive)&np.isfinite(self.y)&np.isfinite(self.pairrisk[:,fold])
            refs=cal_order[eligible[cal_order]]
            if mode not in (1,2,3,4,5):refs=refs[:0]
            roster_mask=(self.roster_pre<now)&(self.rm==mode)
            unknown_fold=np.any(roster_mask & (self.rf<0))
            ri=roster_order[(roster_mask & (self.rf==fold))[roster_order]]
            if unknown_fold:ri=ri[:0]
            history=event_order[((self.pub<now)&self.issued&(self.mode==mode))[event_order]]
            self.plans.append((float(now),int(fold),int(mode),np.array(indices),refs,ri,history))

    def evaluate(self,values,pairs,factors=None,*,details=False,only_time=None,force_proxy=False):
        factors=factors or {}
        mass=np.array([factors.get(i,1.) for i in self.ids])
        rmass=np.array([factors.get(i,1.) for i in self.roster_ids])*self.roster_mass
        cmass=mass[self.cal]
        # Every permitted candidate starts at F1, including failed calibrations and unissued rows.
        output={a:values[:,1].copy() for a in [*extra_counts(),"F3_common"]}
        traces={}
        for now,fold,mode,ix,sources,roster,previous in self.plans:
            if only_time is not None and now!=only_time:continue
            js=sources[(cmass[sources]>0)&np.isfinite(pairs[sources,fold])]
            ji=self.cal[js]; w=cmass[js]
            f1=values[ix,1]; f3=values[ix,2]; raw=values[ix,5]
            hist_delta=np.where((values[ji,1]>0)&(values[ji,1]<1),values[ji,5],0.)
            old,scale,sreason,counts=strength(pairs[js,fold],hist_delta,self.y[js],w,self.time[ji],now)
            mix,mreason=brier_mix(values[ji,1],values[ji,2],self.y[js],w,self.time[ji],now)
            for arm,lam in (("F3_common",old),(STRENGTH,scale)):
                output[arm][ix]=f1 if lam==0 else f3 if lam==1 else safe_shift(f1,float(raw[0])*lam)
            output[MIX][ix]=f1+mix*(f3-f1)
            audit=dict(common_reason=sreason,common_lambda=scale,positive_negative=counts[::-1],
                       mix_reason=mreason,mix_lambda=mix,eligible=len(js))
            ri=roster[rmass[roster]>0]; pi=previous[mass[previous]>0]
            mode_shift=values[ix[0],4]; delta=raw[0]
            if len(ri) and np.isfinite(self.rb[ri]).all() and not force_proxy:
                basis="roster"; B=self.rb[ri]; R1=safe_shift(B,mode_shift); R3=safe_shift(R1,delta)
                W=rmass[ri]; cats=self.rx[ri]
            elif len(pi):
                basis="prior_issues"; B=self.B[pi]; R1=values[pi,1]; R3=values[pi,2]
                W=mass[pi]*np.exp2(-np.minimum((now-self.pub[pi])/14,1000))
                cats=self.age[pi]*3+np.digitize(self.risk[pi],[.05,.15])
            else:
                basis="none"; W=[]
            audit.update(basis=basis,frame_n=len(W),rates={},allocations={})
            if mode not in (1,2,3,4,5) or not len(W) or not len(js):
                why="unknown_mode" if mode not in range(1,6) else "no_prior_roster" if not len(W) else "empty_support"
                audit["rates"]={k:dict(reason=why,n=len(js),blocks=0) for k in WEIGHTS}
            else:
                # Profile composition always comes from known roster profiles where available.
                if len(ri):
                    target_cat=self.rx[ri]; target_mass=rmass[ri]
                else:target_cat=cats;target_mass=W
                counts_by_cat=np.bincount(target_cat,weights=target_mass,minlength=15)
                goal=(counts_by_cat@CATEGORY_FEATURES)/counts_by_cat.sum()
                C=self.age[ji]*3+np.digitize(self.pairrisk[js,fold],[.05,.15])
                ages=self.arrival[js].max()-self.arrival[js]
                weights=w*np.exp2(-np.minimum(ages/14,1000))
                rates=group_rates(self.y[js]-values[ji,1],weights,C,self.arrival[js],goal)
                mean=float(np.average(R1,weights=W))
                audit["rates"]=rates
                for kind,rate in rates.items():
                    if rate["reason"]!="ok":continue
                    center=mean+rate["residual"]
                    band=np.clip([center-rate["half_width"],center+rate["half_width"]],0,1)
                    rate.update(center=float(center),band=band.tolist(),roster_mean=mean)
                    lower=np.minimum(R1,R3);upper=np.maximum(R1,R3)
                    eval_lo=np.minimum(f1,f3);eval_hi=np.maximum(f1,f3)
                    for endpoints in SETS:
                        if endpoints=="BF13":
                            lower=np.minimum(lower,B);upper=np.maximum(upper,B)
                            eval_lo=np.minimum(eval_lo,self.B[ix]);eval_hi=np.maximum(eval_hi,self.B[ix])
                        plan=allocation(R1,lower,upper,W,band)
                        audit["allocations"][kind+"_"+endpoints]=plan
                        for method in ALLOCATIONS:
                            output[arm_name(kind,endpoints,method)][ix]=apply_move(f1,eval_lo,eval_hi,plan["parameters"][method],method)
            if details:
                for j,i in enumerate(ix):
                    disposition=("boundary" if f1[j] in (0.,1.) else "raw_zero" if raw[j]==0 else sreason)
                    traces[self.ids[i]]=dict(audit,common_disposition=disposition,raw_delta=float(raw[j]))
        return output,traces


def c_time(stamp):
    from .contracts import instant
    return instant(stamp)


def ledger_arrays(layout,rows):
    values=np.full((len(rows),6),np.nan)
    pairs=np.full((len(layout.cal),5),np.nan)
    for i,r in enumerate(rows):
        if not layout.issued[i]:continue
        p=r["pred"]; basis=r["policy_basis"]
        values[i]=[p["F0"],p["F1"],p["F3"],basis["panel_offset"],basis["mode_offset"],basis["fresh_offset"]]
        if r["role"]=="fresh_cal":
            j=layout.cal_index[r["id"]]
            for f,pair in r["pair_issues"].items():
                if "F1" in pair:pairs[j,int(f)]=pair["F1"]
    return values,pairs


def attach(bundle,bank,clock,rows,factors=None):
    require(bundle.get("contact_policy")==rules() and bundle["population"]=="fresh" and bundle["item"]=="contact",
            "unknown contact policy or population")
    require(clock.kind in ("day","receipt"),"contact policy requires completion-day or actual receipt clock")
    members={r["id"]:r for r in bundle["members"]}
    max_time=max((r["issue"] for r in rows if r.get("issue") is not None),default=-np.inf)
    issue_times=sorted(r["issue"] for r in rows if r.get("issue") is not None and r["pred"].get("F1") is not None)
    answers={}
    for r in rows:
        u=members[r["id"]]
        if r["role"]=="fresh_cal" and u.get("valid",True) and r["pred"].get("F1") is not None:
            arrival=clock.arrival(u)
            if arrival is not None and arrival<max_time:
                if u.get("inactive_at"):
                    next_issue=bisect_right(issue_times,arrival)
                    if next_issue==len(issue_times) or issue_times[next_issue]>=c_time(u["inactive_at"]):
                        continue
                y=binary(bank.get(u,"calibration"))
                if y is not None:answers[r["id"]]=y
    layout=PolicyLayout(bundle,clock,rows,answers)
    vals,pairs=ledger_arrays(layout,rows)
    predictions,traces=layout.evaluate(vals,pairs,factors,details=True)
    for i,r in enumerate(rows):
        for arm in extra_counts():
            p=predictions[arm][i]
            r["pred"][arm]=float(p) if np.isfinite(p) else None
        r["contact_policy_trace"]=traces.get(r["id"],dict(reason="unissued",common_disposition="unissued"))
        if layout.issued[i] and "F3_common" in r["pred"]:
            require(abs(predictions["F3_common"][i]-r["pred"]["F3_common"])<=1e-12,"archived strength changed")
    return rows


def prepare(parent,wording,parent_hash,provenance):
    """Enable contact candidates on a previously issued nonfinal fresh ANES release."""
    from .protocol import anes_metadata
    require(parent["population"]=="fresh" and parent["item"]=="contact" and parent["scope"]=="retrospective" and
            parent["release"]=="ANES-20260519" and digest(parent)==parent_hash,"wrong parent contact release")
    schema_keys={"issue_hash","attestation_hash","score_hash","historical_software","learner_source","roster_model_source"}
    require(set(provenance)==schema_keys and all(isinstance(v,str) and len(v)==64 for v in provenance.values()),
            "contact parent commitments incomplete")
    registry={r["id"]:r for r in parent["roster"]}
    overlap=[r for r in parent["members"] if r["role"] in ("fresh_cal","fresh_eval") and r["id"] in registry and r.get("B") is not None]
    require(overlap and all(r["B"]==r["A"] and abs(r["B"]-registry[r["id"]]["A"])<=1e-12 and
            r["fold"]==registry[r["id"]]["risk_fold"] for r in overlap),"pre-profile B identity failed")
    require(all(r.get("population")=="fresh" and r.get("risk_fold") in range(5) and r.get("h") is None
                for r in registry.values()),"unsupported roster history or fold")
    metadata=anes_metadata("contact",wording["outcome"])
    require(metadata["verified_equivalent"] and wording.get("exclude_regular_job_contact") is True,"missing official contact exclusion")
    return dict(parent,study_metadata=metadata,contact_policy=rules(),policy_parent=dict(provenance,bundle_hash=parent_hash),
                roster_B_origin=dict(model="original forward_predictions; adjusted(p, missing_history, alpha) equals p",
                                     overlap_checked=len(overlap),source=provenance["roster_model_source"]),
                roster=[dict(r,B=r["A"]) for r in parent["roster"]])
