"""Issue calibration and assessment forecasts in a single ordered pass."""
from collections import Counter, defaultdict
import math
import numpy as np

import e6_primary
from .contracts import Clock, instant, binary, digest, require, validate, validate_training_clock
from .references import reconstruct
from .scoring import REFERENCE_COUNTS
from .residual import adjustment, choose_strength, kish, offset, progress, shift

FAMILIES = {"age":slice(0,5), "mode":slice(5,11), "risk":slice(11,14)}
KERNELS = ("calendar","cumulative","recent","blend","progress","matched_ess")
VARIANTS = (("calendar","common"),("calendar","signed"),("progress","signed"))


def features(rows, fold=None):
    risk = [r["by_fold_A"][fold] if fold is not None and "by_fold_A" in r else r["A"] for r in rows]
    return e6_primary.profile([r["age_band"] for r in rows],[r["mode"] for r in rows],risk)


def member_mass(row, multipliers):
    return multipliers.get(row["id"],1.)


def matched(panel, fresh, age):
    def groups(rows):
        result = defaultdict(list)
        for r in rows:
            key = (r["arrival"], r["age_band"] if age else None)
            result[key].append(r)
        return result
    a,b = groups(panel),groups(fresh)
    def order(r):
        import hashlib
        return hashlib.sha256(("g8-e5-date-match-v1|"+r["id"]).encode()).digest()
    left,right = [],[]
    for key in sorted(a.keys() & b.keys()):
        n = min(len(a[key]),len(b[key]))
        left.extend(sorted(a[key],key=order)[:n])
        right.extend(sorted(b[key],key=order)[:n])
    return left,right


def mature(rows, now, clock, bank, masses, target=None, completion_only=False):
    result = []
    for r in rows:
        arrival = clock.arrival(r)
        if completion_only and clock.kind=="day" and clock.at(r,"issue") is None:
            completed=clock.at(r,"arrival")
            arrival=None if completed is None else completed+clock.lag
        if clock.kind=="intersection" and not clock.precedes(r,target):
            continue
        if r.get("as_of_at") is not None and not clock.known(r,clock.at(r,"issue")):
            continue
        if r.get("inactive_at") and now is not None and instant(r["inactive_at"]) <= now:
            continue
        mass = member_mass(r,masses)
        if arrival is None or now is None or arrival >= now or mass<=0 or not r.get("valid",True):
            continue
        y = binary(bank.get(r,"calibration"))
        if y is not None:
            result.append(dict(r, y=y, arrival=arrival, mass=mass))
    return result


def ref_probability(r, fold, name):
    return r["by_fold_"+name][fold] if "by_fold_"+name in r else r.get(name,r["A"])


def panel_updates(panel, roster_goal, fold):
    weights = np.array([r["mass"]*r["prior_weight"] for r in panel])
    y = np.array([r["y"] for r in panel])
    q = [ref_probability(r,fold,"B") for r in panel]
    delta, _, n = offset(q,y,weights)
    shifts = {"E4":delta}
    diagnostics = {}
    by_family = {}
    add = n/(20+n)*np.average(y-np.array([ref_probability(r,fold,"T") for r in panel]),weights=weights) if panel else 0.
    if not panel or roster_goal is None:
        for k in ("all","age","mode","risk","age_risk"):
            shifts[k] = delta
        return shifts,float(add),{"status":"no_calibrators" if not panel else "no_roster"}
    x = features(panel,fold)
    def variation(s, w):
        return float(np.abs(np.average(x[:,s],axis=0,weights=w)-roster_goal[s]).sum()/2)
    before = {g:variation(s,weights) for g,s in FAMILIES.items()}
    for name, groups in (("all",list(FAMILIES)), ("age",["age"]), ("mode",["mode"]),
                         ("risk",["risk"]), ("age_risk",["age","risk"])):
        columns = np.concatenate([np.arange(14)[FAMILIES[g]] for g in groups])
        new,_,_,status = e6_primary.balance(x[:,columns],weights,roster_goal[columns],with_status=True)
        shifts[name] = offset(q,y,new)[0]
        ratio = new/weights
        by_family[name]=dict(n=len(q),events=int(y.sum()),ess=kish(new),at_cap=float(np.mean(
            np.isclose(ratio,3)|np.isclose(ratio,1/3))),max_weight_share=float(max(new)/sum(new)),
            tv={g:[before[g],variation(s,new)] for g,s in FAMILIES.items()},status=status)
        if name=="all":
            diagnostics=dict(by_family[name],ess_before=n)
    diagnostics["ablations"]=by_family
    return shifts,float(add),diagnostics


def movement(base, raw, scale, emit=True, verified=True):
    reason=raw["reason"]
    delta=raw["delta"]
    if not emit or not verified or base in (0,1):
        reason="unissued" if not emit else "unknown_mode" if not verified else "target_boundary"
        applied=0.
    else:
        applied=delta*scale
        if scale==0 and delta!=0:
            reason="zero_strength"
    issued=shift(base,applied) if emit else None
    if emit and issued==base and reason=="ok":
        reason="zero_residual" if delta==0 else "unchanged_at_precision"
        applied=0.
    return dict(raw,raw_delta=delta,applied_lambda=scale,applied_delta=applied if emit else None,
                base_probability=base if emit else None,issued_probability=issued,
                delta=applied if emit else 0.,reason=reason)


def fresh_issue(bundle, bank, clock=Clock(), multipliers=None, fixed_roster=False, cache=True,
                selected=None, cap=None, extensions=True):
    validate(bundle)
    validate_training_clock(bundle["members"],clock)
    return _issue_rows(bundle, bank, clock, multipliers, fixed_roster, cache, selected, cap, extensions)


def _issue_rows(bundle, bank, clock, multipliers=None, fixed_roster=False, cache=True,
               selected=None, cap=None, extensions=True):
    """Compute forecasts for the validated frame or its explicit design-resample copies."""
    masses = multipliers or {}
    members = bundle["members"]
    panel = [r for r in members if r["role"]=="panel_cal" and r.get("prior_weight",0)>0]
    fresh = [r for r in members if r["role"]=="fresh_cal" and (selected is None or r["id"] in selected)]
    targets = [r for r in members if r["role"]=="fresh_eval"] + fresh
    roster = bundle["roster"]
    rx = features(roster) if roster else np.empty((0,14))
    prior, ledger, cells, roster_cache = {}, [], {}, {}
    def known_roster(now,mode,second_time):
        return [i for i,r in enumerate(roster) if clock.known(r,now) and
                (clock.kind!="intersection" or Clock("state_time").known(r,second_time)) and
                (mode is None or r["mode"]==mode) and (fixed_roster or member_mass(r,masses)>0)]

    def roster_mean(now, mode=None, second_time=None):
        key = now,mode,second_time
        if cache and key in roster_cache:
            return roster_cache[key]
        idx = known_roster(now,mode,second_time)
        value = None
        if idx:
            value = np.average(rx[idx],axis=0,weights=None if fixed_roster else
                               [member_mass(roster[i],masses) for i in idx])
        if cache:
            roster_cache[key] = value
        return value

    by_time = defaultdict(list)
    for r in targets:
        by_time[clock.at(r,"issue")].append(r)
    for now in sorted(by_time,key=lambda x:math.inf if x is None else x):
        for clock_target, time_group in clock.groups(by_time[now]):
            second_time=Clock("state_time").at(clock_target,"issue") if clock_target else None
            pc = mature(panel,now,clock,bank,masses,clock_target,completion_only=True)
            # E5 has a history-free masked control even when an original F0/F1
            # cannot be reconstructed. Keep its archived pool distinct from residuals.
            older=mature(fresh,now,clock,bank,masses,clock_target,completion_only=True)
            fc=[r for r in older if r.get("original_available",True) and r["id"] in prior]
            for f in fc:
                require(f["id"] in prior, "calibration answer predates original issuance")
                f.update(prior[f["id"]])
            fc = [f for f in fc if f.get("F0") is not None and f.get("F1") is not None]
            chronological = lambda r:(-r["arrival"],digest(r["id"]))
            for target in sorted(time_group,key=lambda r:r["id"]):
                i,fold = target["id"],target["fold"]
                known=clock.known(target,now) and (clock.kind!="intersection" or Clock("state_time").known(target,second_time))
                mode = target["mode"] if known else 0
                if target.get("original_available") is False and (target["A"] is None or target["B"] is None):
                    require(target["role"]=="fresh_cal" or bundle.get("survey_assignment"),"missing original forecast on an evaluator")
                    ledger.append(dict(id=i,person=target["person"],role=target["role"],fold=fold,item=bundle["item"],
                        model_version=target["model_version"],training_until=target["training_until"],day=target["day"],
                        mode=mode,issue=now,reason="unreconstructible",pred=dict.fromkeys((*REFERENCE_COUNTS,"E3")),
                        pair_issues={},raw_clock={"issued_at":target.get("issued_at")},
                        panel_n=len(pc),ref_n=0,fresh_n=len(older),unreconstructible_refs=len(older)-len(fc),reference_commit=digest([]),last_panel=None,
                        adjustment={},original_controls={}))
                    continue
                verified = mode in (1,2,3,4,5)
                controls=[j for j in older if "by_fold_A" in j or j["A"] is not None]
                limited_pc,limited_fc = pc,controls
                if cap is not None:
                    npanel,nfresh = cap[i][:2]
                    limited_pc = sorted(pc,key=chronological)[:npanel]
                    limited_fc = sorted(controls,key=chronological)[:nfresh]
                # The historical exception applies to a missing profile date. A known future
                # profile cannot supply today's baseline, even in a retrospective replay.
                profile_time=clock.at(target,"profile")
                historic_unknown=bundle["scope"]!="prospective" and profile_time is None
                emit=(now is not None and (clock.kind!="intersection" or second_time is not None) and
                      target.get("original_available",True) and (known or historic_unknown))
                cell = now,second_time,fold,tuple(r["id"] for r in limited_pc)
                if cell not in cells:
                    cells[cell] = panel_updates(limited_pc,roster_mean(now,second_time=second_time),fold)
                shifts,add,diag = cells[cell]
                base = target["B"]
                q0 = shift(base,shifts["E4"])
                all_e6 = shift(base,shifts["all"])
                q1 = all_e6 if mode==2 else q0
                pred = dict(F0=q0,F1=q1,E4=q0,E6=all_e6,B=base,E3=float(np.clip(base+add,0,1)),
                            E4_E6_half=(q0+all_e6)/2)
                for k in ("age","mode","risk","age_risk"):
                    pred["E6_"+k] = shift(base,shifts[k])
                def control(rows, masked, weighted):
                    b = [ref_probability(r,fold,"A" if masked else "B") for r in rows]
                    w = [r["mass"]*(r.get("prior_weight",1) if weighted else 1) for r in rows]
                    return shift(base,offset(b,[r["y"] for r in rows],w)[0])
                pred["fresh"] = control(limited_fc,True,False)
                if extensions:
                    pred["E3_clip"]=float(np.clip(pred["E3"],.001,.999))
                    if bundle.get("historical_rates"):
                        pred["historical_rate"]=bundle["historical_rates"][fold]
                    pred["masked_odds"] = control(limited_pc,True,True)
                    pred["panel_uniform"] = control(limited_pc,True,False)
                    ww = [r["mass"]*r["prior_weight"] for r in limited_pc]
                    resid = [r["y"]-ref_probability(r,fold,"A") for r in limited_pc]
                    pred["masked_add"] = float(np.clip(base+kish(ww)/(20+kish(ww))*np.average(resid,weights=ww),0,1)) if ww else base
                    for suffix, by_age in (("day",False),("day_age",True)):
                        left,right = matched(limited_pc,limited_fc,by_age)
                        pred["match_"+suffix+"_panel"] = control(left,True,False)
                        pred["match_"+suffix+"_fresh"] = control(right,True,False)
                for label,a in (("mix10",.1),("mix50",.5)):
                    pred[label] = (1-a)*q0+a*pred["fresh"]
                single=[r for r in fc if verified and r["known_mode"]==mode]
                strict=[]
                exclusions=Counter({"original_unavailable":len(older)-len(fc)}) if len(older)>len(fc) else Counter()
                for r in fc:
                    pair=r["pair_issues"].get(str(fold),{})
                    if "F0" not in pair or "F1" not in pair:
                        exclusions[pair.get("unavailable","missing_pair_issue")]+=1
                        continue
                    strict.append(dict(r,F0=pair["F0"],F1=pair["F1"],pair_hash=r["pair_hashes"][str(fold)],
                                       band=int(np.digitize(pair["A"],[.05,.15]))))
                group=[r for r in strict if verified and r["known_mode"]==mode]
                if cap is not None and len(cap[i])>2:
                    group=sorted(group,key=chronological)[:cap[i][2]]
                    single=sorted(single,key=chronological)[:cap[i][2]]
                moments = roster_mean(now,mode,second_time)
                state = progress(group,now,[] if moments is None else moments[-3:])
                trace, historical = {}, {}
                for key,q,arm in (("F0",q0,"F2"),("F1",q1,"F3")):
                    for kernel in KERNELS if extensions and arm=="F3" else ("calendar",):
                        a = adjustment(group,now,state,key,kernel,diagnose=extensions and kernel=="calendar")
                        raw=a
                        a=movement(q,raw,1.,emit,verified)
                        name = arm if kernel=="calendar" else arm+"_"+kernel
                        pred[name] = a["issued_probability"]
                        trace[name] = a
                        if kernel=="calendar":
                            sensitivity=adjustment(single,now,None,key,kernel)
                            pred[arm+"_single_issue"]=movement(q,sensitivity,1.,emit,verified)["issued_probability"]
                        historical[key+"_"+kernel] = a["delta"]
                        if extensions and arm=="F3":
                            history = [dict(issue=r["issue"],arrival=r["arrival"],q=r[key],y=r["y"],mass=r["mass"],
                                            delta=r["deltas"][key+"_"+kernel]) for r in group]
                            for ker,strength in VARIANTS:
                                if ker != kernel:
                                    continue
                                scales = choose_strength(history,now,strength)
                                move=movement(q,raw,scales[raw["delta"]<0],emit,verified)
                                pred[name+"_"+strength] = move["issued_probability"]
                                trace[name+"_"+strength] = dict(move,lambdas=scales)
                if extensions and group:
                    pool=[r for r in strict if r["known_mode"] in (1,2,3,4,5)]
                    if cap is not None:
                        pool=sorted(pool,key=chronological)[:cap[i][1]]
                    shared = adjustment(pool,now,state,"F1","calendar")
                    a = trace["F3"]
                    blend = a["ess"]/(a["ess"]+20)
                    raw=dict(a,delta=blend*a["raw_delta"]+(1-blend)*shared["delta"])
                    trace["F3_partial_mode"]=movement(q1,raw,1.,emit,verified)
                    pred["F3_partial_mode"]=trace["F3_partial_mode"]["issued_probability"]
                else:
                    pred["F3_partial_mode"] = pred["F3"]
                    trace["F3_partial_mode"]=trace["F3"]
                if not emit:
                    pred = dict.fromkeys(pred)
                pair_issues={}
                if target["role"]=="fresh_cal" and emit:
                    visible=[(roster[k],1. if fixed_roster else member_mass(roster[k],masses)) for k in
                             known_roster(now,None,second_time)] if mode==2 else []
                    for target_fold in range(5):
                        pair=reconstruct(bundle,target,target_fold,now,mode,limited_pc,visible)
                        pair["issued_at"]=instant(target["issued_at"]) if clock.kind=="receipt" else now
                        pair_issues[str(target_fold)]=pair
                if target["role"]=="fresh_cal":
                    prior[i] = dict(pair_issues=pair_issues,pair_hashes={k:digest(v) for k,v in pair_issues.items()},F0=pred["F0"],F1=pred["F1"],known_mode=mode,state=state,issue=instant(target["issued_at"]) if clock.kind=="receipt" and emit else now,
                                    band=int(np.digitize(target["A"],[.05,.15])),deltas=historical)
                ledger.append(dict(id=i,person=target["person"],role=target["role"],fold=fold,
                    item=bundle["item"],model_version=target["model_version"],training_until=target["training_until"],
                    clock=clock.kind,lag=clock.lag,issue=now,day=target["day"],mode=mode,
                    raw_clock=dict(issued_at=target.get("issued_at"),profile_at=target.get("profile_at") if known else None),
                    reason=None if emit else ("unreconstructible" if not target.get("original_available",True) else "missing_issue_or_profile"),panel_n=len(limited_pc),
                    fresh_n=len(limited_fc),unreconstructible_refs=sum(exclusions.values()),reference_exclusions=dict(exclusions),
                    pair_issues=pair_issues,ref_n=len(group),reference_commit=digest(sorted(
                    (r["id"],r["arrival"],r["y"],r["mass"],r["pair_hash"]) for r in group)),
                    last_panel=max((r["arrival"] for r in limited_pc),default=None),
                    base=dict(B=base,E4=q0,E6=all_e6) if emit else {}, recruitment=target.get("recruitment"),
                    survey_clock={k:v for k,v in target.get("survey_clock",{}).items() if k in ("V243060","V243061","V243008","basis")},history_available_until=target.get("pre_day") if known else None, source_version=bundle["version"], state=state, balance=diag, adjustment=trace,
                    pred=pred, original_controls=target.get("original_controls",{}) if emit and clock==Clock() else {}))
                if bundle.get("contact_policy"):
                    ledger[-1]["policy_basis"]=dict(panel_offset=shifts["E4"],mode_offset=shifts["all"] if mode==2 else shifts["E4"],
                        fresh_offset=trace["F3"]["raw_delta"])
    if bundle.get("contact_policy"):
        from .contact_policy import attach
        return attach(bundle,bank,clock,ledger,masses)
    return ledger
