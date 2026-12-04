"""Primary E6 development pilot: compare frozen E4 with roster-balanced panel calibration."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit, logit

PROTOCOL = Path(__file__).resolve().parents[1] / 'E6_PROTOCOL.md'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def profile(age, mode, risk):
    mode = np.asarray(mode)
    mode = np.where(np.isin(mode, [1, 2, 3, 4, 5]), mode, 0)
    categories = [np.asarray(age)[:, None] == np.arange(5),
                  mode[:, None] == np.arange(6),
                  np.digitize(risk, [0.05, 0.15])[:, None] == np.arange(3)]
    return np.column_stack(categories).astype(float)


def balance(features, base_weights, target_mean, *, with_status=False):
    """Bound each change to prior design weights and penalize weakly identified adjustments."""
    w = base_weights / np.sum(base_weights)
    start = w @ features
    active = np.ptp(features, axis=0) > 0
    candidate = base_weights
    status = 'no_varying_features'
    if np.any(active):
        x = features[:, active]
        goal = target_mean[active]
        limit = math.log(3.0)

        def multiplier(beta):
            return np.exp(np.clip(x @ beta, -limit, limit))

        def residual(beta):
            weights = w * multiplier(beta)
            return np.r_[np.average(x, weights=weights, axis=0) - goal, 0.1 * beta]

        fit = least_squares(residual, np.zeros(x.shape[1]), max_nfev=80)
        status = 'fitted' if fit.success else 'solver_failed'
        if fit.success:
            candidate = base_weights * multiplier(fit.x)
    end = np.average(features, weights=candidate, axis=0)
    result = candidate, float(np.linalg.norm(start-target_mean)), float(np.linalg.norm(end-target_mean))
    return (*result, status) if with_status else result


def issue(source, target, e4, roster, roster_features, source_features, methods):
    eligible = methods.eligible(source)
    pred = e4.copy()
    pairs = np.unique(np.c_[target['fold'], target['day']], axis=0)
    by_day = {}
    for index, (outer, day) in enumerate(pairs):
        by_day.setdefault(day, []).append((index, outer))
    diag = [None] * len(pairs)
    for day, folds in by_day.items():
        use = eligible & (source['endday'] < day)
        known = (roster >= 0) & (roster < day)
        n_use, n_known = int(use.sum()), int(known.sum())
        goal = roster_features[known].mean(axis=0) if n_use and n_known else None
        for index, outer in folds:
            sel = (target['fold'] == outer) & (target['day'] == day)
            row = dict(fold=int(outer), day=int(day), people=int(sel.sum()),
                       earlier_calibrators=n_use, known_roster=n_known)
            if goal is not None:
                weights, before, after, status = balance(source_features[outer][use], source['w'][use],
                                                         goal, with_status=True)
                delta = methods.one_offset(source['B'][outer, use], source['y'][use], weights)
                pred[sel] = expit(logit(target['B'][sel]) + delta)
                row.update(ess=float(methods.neff(weights)), events=int(source['y'][use].sum()),
                           gap_before=before, gap_after=after, balance_status=status, used_roster=status == 'fitted')
            else:
                row['used_roster'] = False
                row['balance_status'] = 'no_calibrators' if not n_use else 'no_roster'
            diag[index] = row
    require(np.all(np.isfinite(pred) & (pred > 0) & (pred < 1)), 'Invalid issued probabilities.')
    return pred, diag


def load_inputs(run):
    import freeze
    import score_study
    release = freeze.json_at(run/'aggregate/lock.json')
    a = freeze.config()
    path, adm, _, final = freeze.anes.setup(a)
    common = freeze.load_item('contact', 'common')
    ft = freeze.load_item('contact', 'ft')
    pc = freeze.load_item('contact', 'pc')
    for suffix, block in [('common',common),('ft',ft),('pc',pc)]:
        require(freeze.digest(block) == release['hashes']['contact_'+suffix], 'Changed E5 input '+suffix)
    t = freeze.subset_target(ft, ~ft['is_cal'])
    require(np.array_equal(t['ids'], common['ids']) and len(t['ids'])==1931, 'Common assessment changed.')
    require(set(t['ids']).isdisjoint(final) and set(pc['id']).isdisjoint(t['ids']), 'Cohort overlap.')
    pre = a.df.set_index('V240001', drop=False)
    days = freeze.ep.run.day_numbers(pre['V243052'])
    frame = pre.loc[pre['V240003'].isin([2,3]) & (days >= 0)].copy()
    pre_mode = pd.read_stata(path, columns=['V240001','V240002a'],
                             convert_categoricals=False).set_index('V240001')['V240002a']
    require(frame.index.is_unique and set(pc['id']).issubset(pre_mode.index), 'Missing pre-interview identifiers.')
    return freeze,score_study,a,path,adm,final,common,pc,t,frame,pre_mode,release


def training_cutoffs(folds, days, codes):
    """Last known completion of valid historical labels outside each target's fold."""
    valid = np.isin(codes, [1, 2])
    cutoffs = np.full(5, -1, dtype=int)
    for fold in range(len(cutoffs)):
        dates = days[valid & (folds != fold)]
        if dates.size and (dates >= 0).all():
            cutoffs[fold] = dates.max()
    return cutoffs


def issuance_timing(target, pre_days, cutoffs, eligible_enddays):
    day = target['day']
    trained = cutoffs[target['fold']]
    # The left insertion point excludes completions tied with the issue day.
    closed = np.sort(eligible_enddays)
    latest = np.r_[-1, closed][np.searchsorted(closed, day, side='left')].astype(int)
    pre_known = (pre_days >= 0) & (pre_days < day)
    return dict(fold=target['fold'], forecast_time=day, history_available_until=pre_days,
                training_label_cutoff=trained, calibration_label_cutoff=latest,
                date_order_verified=pre_known & (trained >= 0) & (trained < day))


def assessment_groups(day, cut):
    return dict(all=np.ones(len(day), bool), early=(day >= 0) & (day < cut),
                late=day >= cut, unknown_date=day < 0)


def point_rows(y, w, p, groups, name):
    rows = []
    valid_y = np.isin(y, [0, 1])
    valid_w = np.isfinite(w) & (w > 0)
    for period, group in groups.items():
        use = group & valid_y & valid_w
        yy, pp, ww = y[use], p[use], w[use]
        row = dict(arm=name, period=period, n=len(yy), yes=int(yy.sum()),
                   n_issued=int(group.sum()), n_scored=len(yy),
                   n_invalid_outcome=int((group & ~valid_y).sum()),
                   n_invalid_weight=int((group & valid_y & ~valid_w).sum()),
                   observed_pct=None, predicted_pct=None, signed_pp=None, abs_pp=None, brier=None)
        if len(yy):
            signed = float(100 * np.average(pp-yy, weights=ww))
            row.update(observed_pct=float(100*np.average(yy,weights=ww)),
                       predicted_pct=float(100*np.average(pp,weights=ww)), signed_pp=signed,
                       abs_pp=abs(signed), brier=float(np.average((pp-yy)**2,weights=ww)))
        rows.append(row)
    return rows


def self_test():
    x = np.eye(2)[[0,0,1,1]]
    w = np.ones(4)
    adjusted, b, a = balance(x,w,np.array([0.8,0.2]))
    require(a < b and np.all(adjusted <= 3*w) and np.all(adjusted >= w/3-1e-12), 'Weight balance test.')
    equal,_,_ = balance(x,w,np.array([0.5,0.5]))
    require(np.allclose(equal,w), 'Balanced baseline test.')
    class Synthetic:
        @staticmethod
        def eligible(c): return np.isfinite(c['y']) & (c['w'] > 0) & (c['endday']>=0)
        @staticmethod
        def neff(w): return np.sum(w)**2 / np.dot(w,w)
        @staticmethod
        def one_offset(b,y,w): return float(np.average(y-b,weights=w))
    s = dict(endday=np.array([2,3,7,8]),w=w,y=np.array([0.,1.,0.,1.]),B=np.full((1,4),.2))
    t = dict(fold=np.zeros(3,int),day=np.array([1,3,8]),B=np.array([.2,.2,.2]))
    base=np.array([.2,.18,.22])
    first,_ = issue(s,t,base,np.array([1,2,7,9]),x,[x],Synthetic)
    s['y'][1:] = 1-s['y'][1:]
    mod,_ = issue(s,t,base,np.array([1,2,7,9]),x,[x],Synthetic)
    require(first[0]==base[0] and np.array_equal(first[:2],mod[:2]),'Fallback or future-label leak.')
    stats = point_rows(np.array([1.,0.,np.nan]),np.array([1.,3.,1.]),np.array([.8,.2,.5]),
                       {'all':np.ones(3,bool)},'fixture')[0]
    require(stats['n']==2 and stats['yes']==1 and abs(stats['brier']-.04)<1e-12 and
            abs(stats['signed_pp']-10.)<1e-12,'Synthetic score or missing-outcome mask differs.')
    print('PASS synthetic balance, bounded weights, fallback, time ordering and weighted scoring.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--interface-only',action='store_true')
    ap.add_argument('--check-profiles',action='store_true')
    ap.add_argument('--work',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.work or (not (args.interface_only or args.check_profiles) and not args.out):
        ap.error('Supply the verified work directory and an empty output directory.')
    from analysis_workspace import analysis_workspace
    with analysis_workspace(args.work) as (run, provenance):
        run_pilot(args, run, provenance)


def run_pilot(args, run, provenance):
    freeze,scoring,a,path,adm,final,common,pc,t,frame,mode,release=load_inputs(run)
    try:
        if args.interface_only:
            require(len(frame)>len(t['ids']), 'Roster unexpectedly limited to assessment respondents.')
            print('PASS E5 locks, identifiers, pre-interview roster and input columns. No E6 forecasts issued.')
            return
        source,_,_=freeze.ep.run.collect(a)
        roster_ids=frame['V240001'].to_numpy(int)
        rt=dict(person=-roster_ids,history=np.full(len(frame),np.nan),x=a.old.features(frame,2024).to_numpy())
        prior,_=freeze.ep.models.forward_predictions(a,source,rt,'boost_7_10',1)
        common_roster = frame.index.get_indexer(t['ids'])
        known = common_roster >= 0
        require(known.any() and np.array_equal(np.digitize(prior['A'][common_roster[known]], [0.05,0.15]),
                np.digitize(t['B'][known], [0.05,0.15])), 'Profile risk groups differ from the historical reference.')
        rx=profile(freeze.age_band(frame['V241458x']),mode.loc[roster_ids],prior['A'])
        sx=[profile(pc['age'],mode.loc[pc['id']],base) for base in pc['A']]
        roster_days=freeze.ep.run.day_numbers(frame['V243052'])
        if args.check_profiles:
            print(f'PASS pre-election profiles for {len(frame)} recruits and risk groups for {known.sum()} common IDs. No E6 candidate issued.')
            return
        out=args.out.resolve()
        out.mkdir(parents=True,exist_ok=True)
        require(not any(p.name != 'run.log' for p in out.iterdir()),'Choose a fresh E6 directory.')
        p,diag=issue(pc,t,common['E4'],roster_days,rx,sx,freeze)
        source_dates = a.panel.frame.set_index('V160001_orig', verify_integrity=True).loc[source['person'], 'V203080']
        cutoffs = training_cutoffs(freeze.ep.models.folds(source['person'], 1),
                                   freeze.ep.run.day_numbers(source_dates), source['codes'])
        pre = a.df.set_index('V240001', verify_integrity=True).loc[t['ids'], 'V243052']
        timing = issuance_timing(t, freeze.ep.run.day_numbers(pre), cutoffs, pc['endday'][freeze.eligible(pc)])
        cut = release['calibration']['contact']['first14_end_exclusive']
        ledger=out/'issued.npz'
        np.savez_compressed(ledger,ids=t['ids'],E4=common['E4'],balanced=p,day=t['day'],
                            first14_end_exclusive=cut, **timing)
        digest=file_hash(ledger)
        dump(out/'issue-lock.json',dict(ledger_sha256=digest,protocol_sha256=file_hash(PROTOCOL),
             algorithm_sha256=file_hash(Path(__file__)),prior_lock=release['hashes']['contact_common'],
             method_provenance=provenance, first14_end_exclusive=cut,
             clock='Survey completion and start days since 1970-01-01; -1 denotes unknown or no eligible label.',
             training_cutoff_scope='Valid 2020 contact labels outside the target fold.',
             fold_salt=1, profile_model='boost_7_10', item='V242036',
             final_outcomes_read=0,assessment_outcomes_read_at_issue=0))
        dump(out/'balance-by-date.json',diag)
        require(file_hash(ledger)==digest,'Forecast ledger changed.')
        with np.load(ledger,allow_pickle=False) as frozen:
            require(np.array_equal(t['ids'],frozen['ids']), 'Assessment identifiers changed.')
            y=scoring.observed(path,frozen['ids'],'contact',final)
            w=adm.loc[frozen['ids'],'V240103b'].to_numpy(float)
            groups=assessment_groups(frozen['forecast_time'], frozen['first14_end_exclusive'].item())
            n_verified=int(frozen['date_order_verified'].sum())
            rows=[]
            for arm in ('E4','balanced'):
                rows.extend(point_rows(y,w,frozen[arm],groups,arm))
        pooled = {row['arm']: row for row in rows if row['period'] == 'all'}
        reference, candidate = pooled['E4'], pooled['balanced']
        require(reference['n']==1930 and reference['yes']==201 and
                abs(reference['brier']-0.08163326991509177)<1e-10, 'Frozen E4 comparator differs.')
        with (out/'scores.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        dump(out/'summary.json',dict(scope='Point estimates from the retrospective nonfinal development pilot.',
             delta_brier=candidate['brier']-reference['brier'], delta_abs_pp=candidate['abs_pp']-reference['abs_pp'],
             n_issued=reference['n_issued'], n_scored=reference['n_scored'],
             n_date_order_verified=n_verified, n_date_order_unverified=reference['n_issued']-n_verified,
             n_solver_fallback=sum(row['people'] for row in diag if row['balance_status']=='solver_failed'),
             independent_confirmation=False,joint_interval_computed=False,final_outcome_rows_read=0))
        print('E6 primary pilot written to',out)
    finally:
        a.bank.close()


if __name__=='__main__':
    main()
