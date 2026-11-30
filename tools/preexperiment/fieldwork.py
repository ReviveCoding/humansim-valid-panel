"""Response processing allocation, clock sensitivities and external-study contracts."""
from collections import Counter, defaultdict
from math import comb
import numpy as np

from .contracts import Clock, binary, digest, require
from .forecast import fresh_issue
from .residual import kish


def apportion(capacity, shares, total):
    require(all(v>=0 for v in shares.values()) and all(v>=0 for v in capacity.values()) and
            0<=total<=sum(capacity.values()),"invalid shares or insufficient supply")
    counts=Counter({k:0 for k in capacity})
    while sum(counts.values())<total:
        active=sorted(k for k in capacity if counts[k]<capacity[k])
        demand=total-sum(counts.values())
        norm=sum(shares.get(k,0) for k in active)
        quota={k:demand*(shares.get(k,0)/norm if norm else
                         (capacity[k]-counts[k])/sum(capacity[i]-counts[i] for i in active)) for k in active}
        saturated=[k for k in active if quota[k]>capacity[k]-counts[k]]
        if saturated:
            for k in saturated: counts[k]=capacity[k]
            continue
        for k in active:
            counts[k]+=int(quota[k])
        for k in sorted(active,key=lambda k:(-(quota[k]%1),k)):
            if sum(counts.values())<total and counts[k]<capacity[k]:
                counts[k]+=1
    return counts


def inclusion(cap, shares, audit_n, fit_n, policy):
    """Marginal P(fit) integrates over the uniformly drawn common audit sample."""
    modes=sorted(cap); total=sum(cap.values())
    fit_p=Counter()
    if policy=="uniform":
        return {m:fit_n/total for m in modes}
    def patterns(k,left,prefix):
        if k==len(modes):
            if left==0: yield prefix
            return
        for n in range(max(0,left-sum(cap[m] for m in modes[k+1:])),min(left,cap[modes[k]])+1):
            yield from patterns(k+1,left-n,prefix+[n])
    for counts in patterns(0,audit_n,[]):
        prob=1
        for m,n in zip(modes,counts):
            prob*=comb(cap[m],n)
        prob/=comb(total,audit_n)
        quota=apportion({m:cap[m]-n for m,n in zip(modes,counts)},shares,fit_n)
        for m in modes:
            fit_p[m]+=prob*quota[m]/cap[m]
    return fit_p


def allocate(bundle,bank,policy,seed,clock=Clock()):
    require(policy in ("uniform","proportional","deficit"),"unknown allocation policy")
    days=defaultdict(list)
    excluded=[]
    for r in bundle["members"]:
        if r["role"]!="fresh_cal":
            continue
        available=clock.arrival(r)
        if available is None:
            excluded.append(dict(id=r["id"],reason="missing_or_invalid_clock"))
        else:
            days[int(np.floor(available))].append(r)
    total=processed=audited=0
    fit=set(); audit=set(); log=[]
    previous=defaultdict(list)
    for day,rows in sorted(days.items()):
        total+=len(rows)
        budget=total//2
        daily=budget-processed
        audit_n=budget//5-audited
        fit_n=daily-audit_n
        def mode(r):return r["mode"] if clock.known(r,day+1) else 0
        cap=Counter(mode(r) for r in rows)
        roster=Counter(r["mode"] for r in bundle["roster"] if clock.known(r,day+1))
        target={k:v/sum(roster.values()) for k,v in roster.items()}
        effective={k:kish(v) for k,v in previous.items()}
        shares=target
        if policy=="deficit" and sum(effective.values()):
            before=Counter(r["mode"] for r in bundle["roster"] if clock.known(r,day))
            gaps={k:max(0.,n/sum(before.values())-effective.get(k,0)/sum(effective.values()))
                  for k,n in before.items()}
            if sum(gaps.values())>0: shares=gaps
        order=lambda r,kind:digest([seed,kind,day,r["id"]])
        common=sorted(rows,key=lambda r:order(r,"audit"))[:audit_n]
        audit_ids={r["id"] for r in common}
        available=sorted((r for r in rows if r["id"] not in audit_ids),key=lambda r:order(r,"fit"))
        if policy=="uniform":
            chosen=available[:fit_n]
        else:
            quotas=apportion(Counter(mode(r) for r in available),shares,fit_n)
            chosen=[r for cell,q in quotas.items() for r in [x for x in available if mode(x)==cell][:q]]
        fit_ids={r["id"] for r in chosen}
        marginal=inclusion(cap,shares,audit_n,fit_n,policy)
        for r in rows:
            selected="audit" if r["id"] in audit_ids else "fit" if r["id"] in fit_ids else "unread"
            p_audit=audit_n/len(rows)
            p_fit=marginal[mode(r)]
            y=binary(bank.get(r,"calibration")) if selected!="unread" else None
            if selected=="fit" and y is not None:
                previous[mode(r)].append(1.)
            log.append(dict(day=day,id=r["id"],mode=mode(r),eligible=len(rows),cell_n=cap[mode(r)],
                            selected=selected,p_audit=p_audit,p_fit=p_fit,zero_fit_probability=p_fit==0,cell_fit=sum(mode(j)==mode(r) for j in chosen),
                            cell_audit=sum(mode(j)==mode(r) for j in common),unsupported=sorted(set(target)-set(cap)),
                            audit_weight=(1/p_audit if selected=="audit" else None),
                            audit_y=y if selected=="audit" else None))
        fit.update(fit_ids); audit.update(audit_ids)
        processed=budget; audited+=audit_n
    require(fit.isdisjoint(audit) and len(fit)+len(audit)==processed,"allocation partition")
    return dict(fit=sorted(fit),audit=sorted(audit),records=log,excluded=excluded,
                flow=dict(roster=total+len(excluded),eligible=total,processed=processed,audit=audited,
                          fit=len(fit),unread=total-processed,invalid_clock=len(excluded)))


def allocation_replay(bundle,bank,seed):
    result={}
    for policy in ("uniform","proportional","deficit"):
        allocation=allocate(bundle,bank,policy,seed)
        ledger=fresh_issue(bundle,bank,selected=set(allocation["fit"]),extensions=False)
        result[policy]=dict(allocation=allocation,ledger=ledger)
    require(len({tuple(r["allocation"]["audit"]) for r in result.values()})==1,"unpaired audit")
    return result


def delays(bundle,bank,kind="day"):
    lags=(0,1,7,30) if kind=="day" else (0,.25,1)
    ledgers=[fresh_issue(bundle,bank,Clock(kind,l),extensions=False) for l in lags]
    last=ledgers[-1]
    cap={r["id"]:(r["panel_n"],r["fresh_n"],r["ref_n"]) for r in last}
    supported=({r["id"] for r in rows if r["role"]=="fresh_eval" and r["ref_n"]>0} for rows in ledgers)
    common=sorted(set.intersection(*supported))
    return dict(unit="days",common=common,variants=[
        dict(lag=l,ledger=v,count_matched=fresh_issue(bundle,bank,Clock(kind,l),cap=cap,extensions=False))
        for l,v in zip(lags,ledgers)])


def receipt_diagnostics(rows):
    out=defaultdict(lambda:dict(completion_to_receipt_hours=[],receipt_to_next_issue_hours=[],
                                missing=0,inverted=0,tied=0))
    from .contracts import instant
    issues=sorted(t for r in rows if (t:=instant(r.get("issued_at"))) is not None)
    for r in rows:
        if not r["role"].endswith("_cal"): continue
        g=out[r["mode"]]
        end=instant(r.get("completed_at")); recv=instant(r.get("received_at"))
        if end is None or recv is None:
            g["missing"]+=1
            continue
        g["inverted"]+=recv<end
        g["tied"]+=recv in issues
        g["completion_to_receipt_hours"].append(24*(recv-end))
        next_time=next((i for i in issues if i>recv),None)
        if next_time is not None: g["receipt_to_next_issue_hours"].append(24*(next_time-recv))
    return dict(out)


def compatibility(reference, other, registration=False):
    fields=("item_wording","recall_period","population","recruitment","profile_availability",
            "clock","evaluation_weight","calibration_role","evaluation_role")
    if registration:
        fields+=("item_id","period_rule")
    missing=[k for k in fields if not other.get(k) or not reference.get(k)]
    differences=[k for k in fields if k not in missing and other[k]!=reference[k]]
    return dict(status="waiting_for_input" if missing else "structural_transfer_only" if differences else "comparable",
                missing=missing,differences=differences)


def operations(events,cost_budget=None):
    """Join randomized offers to attempts, failures, completion and accounting events."""
    if not events:
        return {"status":"waiting_for_input","required":"randomized selection, cost and attempt events"}
    individuals=defaultdict(list)
    for e in events:
        from .contracts import instant
        require(instant(e["at"]) is not None,"missing collection event timestamp")
        individuals[e["id"]].append(e)
    counts=Counter(); expenses=Counter(); minutes=Counter()
    from .contracts import instant
    for records in individuals.values():
        policy=None
        closed=False
        for e in sorted(records,key=lambda v:instant(v["at"])):
            if e["event"]=="selected":
                if policy and not closed:counts[policy,"incomplete"]+=1
                require(0<e["probability"]<=1 and e["policy"],"missing randomized selection commitment")
                require(e.get("cost",0)>=0 and e.get("minutes",0)>=0,"negative selection cost")
                expenses[e["policy"]]+=e.get("cost",0)
                minutes[e["policy"]]+=e.get("minutes",0)
                policy=e["policy"];closed=False
                counts[policy,"selected"]+=1
                continue
            require(policy and not closed and e["policy"]==policy and
                    e["event"] in ("attempt","failed","completed","deferred","rejected","aborted","timed_out"),
                    "unexpected collection event")
            require(e["cost"]>=0 and e["minutes"]>=0,"negative cost")
            counts[policy,e["event"]]+=1
            expenses[policy]+=e["cost"]; minutes[policy]+=e["minutes"]
            closed=e["event"] in ("completed","deferred","rejected","aborted","timed_out")
        if policy and not closed:counts[policy,"incomplete"]+=1
    result={p:dict(counts={v:n for (k,v),n in counts.items() if k==p},cost=expenses[p],minutes=minutes[p],
                   cost_per_completed=expenses[p]/counts[p,"completed"] if counts[p,"completed"] else None)
            for p in expenses.keys()|{k for k,_ in counts}}
    if cost_budget is not None:
        require(np.isfinite(cost_budget) and cost_budget>=0,"invalid common cost budget")
        for policy,summary in result.items():
            running=0.
            prefix=[]
            ordered=sorted((e for e in events if e["policy"]==policy),key=lambda e:instant(e["at"]))
            for event in ordered:
                cost=event.get("cost",0.)
                if running+cost>cost_budget:
                    break
                prefix.append(event)
                running+=cost
            summary["equal_cost"]={"budget":cost_budget,"events_in_prefix":len(prefix),
                "events_total":len(ordered),"summary":operations(prefix)[policy] if prefix else None}
    return result




def randomized_offers(roster, prior_events, policy_probabilities, budget, seed, at):
    """Return an offer ledger for a bounded collection round. Dispatch is external."""
    from .contracts import instant
    now=instant(at)
    require(now is not None and 0<=budget<=len(roster),"invalid offer time or budget")
    require(all(p>0 for p in policy_probabilities.values()) and
            abs(sum(policy_probabilities.values())-1)<1e-12,"invalid randomization probabilities")
    require(len({r["id"] for r in roster})==len(roster),"duplicate offer identity")
    previous={e["id"] for e in prior_events if e["event"]=="completed" and instant(e["at"])<now}
    available=sorted({r["id"] for r in roster if instant(r["available_at"])<now}-previous)
    count=min(budget,len(available))
    rng=np.random.default_rng(seed)
    labels=sorted(policy_probabilities)
    return [dict(id=str(i),event="selected",at=at,policy=str(policy),probability=count/len(available),
                 policy_probability=policy_probabilities[policy],joint_probability=count/len(available)*policy_probabilities[policy])
            for i,policy in zip(rng.choice(available,size=count,replace=False),
                                rng.choice(labels,size=count,p=[policy_probabilities[k] for k in labels]))]


def field_score(bundle,bank,frozen):
    """Use one cached evaluation join for all previously locked policy/clock ledgers."""
    from .scoring import evaluation_rows, join, metrics
    require(frozen["source"]==digest(bundle),"field replay population differs")
    if frozen.get("status")=="waiting_for_input":return frozen
    if frozen["stage"]=="delay":
        ledgers=(variant[key] for variant in frozen["variants"] for key in ("ledger","count_matched"))
    else:
        require(frozen["stage"]=="allocate","unknown field artifact")
        ledgers=(run["ledger"] for policies in frozen["seeds"].values() for run in policies.values())
    for ledger in ledgers:
        evaluation_rows(ledger,bundle,bank.members)
    output={}
    def describe(ledger,common=None):
        rows=join(ledger,bundle,bank)
        if common is not None:
            rows=[r for r in rows if r["id"] in common]
        observed=[r for r in rows if r["ref_n"]>0]
        diag=[r["adjustment"]["F3"] for r in observed]
        ages=[r["issue"]-r["adjustment"]["F3"]["last_arrival"] for r in observed
              if r["adjustment"]["F3"]["last_arrival"] is not None]
        return dict(denominator=len(rows),issued=sum(r["pred"].get("F3") is not None for r in rows),coverage=len(observed)/len(rows) if rows else None,
                    fallback=sum(r["adjustment"]["F3"]["reason"]!="ok" for r in rows),
                    eligible_events_across_issues=sum(d["events"] for d in diag),
                    mean_ess=float(np.mean([r["adjustment"]["F3"]["ess"] for r in rows])) if rows else None,
                    min_ess=min((r["adjustment"]["F3"]["ess"] for r in rows),default=None),
                    mean_supported_ess=float(np.mean([d["ess"] for d in diag])) if diag else None,
                    mean_age_since_availability_days=float(np.mean(ages)) if ages else None,
                    mean_latest_age_days=float(np.mean(ages))+observed[0]["lag"] if ages else None,
                    scores={key:metrics(rows,key) for key in ("F0","F3")})
    if frozen["stage"]=="delay":
        common=set(frozen["common"])
        for r in frozen["variants"]:
            output[str(r["lag"])]=dict(all=describe(r["ledger"]),common=describe(r["ledger"],common),
                                      matched=describe(r["count_matched"],common))
    else:
        require(frozen["stage"]=="allocate","unknown field artifact")
        for seed,policies in frozen["seeds"].items():
            output[seed]={}
            for policy,run in policies.items():
                records=run["allocation"]["records"]
                audit=[r for r in records if r["selected"]=="audit" and r["audit_y"] is not None]
                output[seed][policy]=dict(result=describe(run["ledger"]),audit_n=len(audit),
                    audit_ipw_yes=float(np.average([r["audit_y"] for r in audit],weights=[
                    r["audit_weight"] for r in audit])) if audit else None)
        if len(output)>1:
            diffs={}
            for pol in ("proportional","deficit"):
                pairs=[(v[pol]["result"]["scores"]["F3"]["brier"],v["uniform"]["result"]["scores"]["F3"]["brier"])
                       for v in output.values()]
                vals=[a-b for a,b in pairs if None not in (a,b)]
                diffs[pol]=dict(seeds=len(pairs),estimable=len(vals),
                                sd=float(np.std(vals,ddof=1)) if len(vals)>1 else None)
            output["paired_seed_sd_brier"]={p:v["sd"] for p,v in diffs.items()}
            output["paired_seed_counts"]={p:{k:v[k] for k in ("seeds","estimable")} for p,v in diffs.items()}
    return output
