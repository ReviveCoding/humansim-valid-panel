"""One nonfinal outcome join, shared-weight reports, contrasts and preselection."""
from collections import Counter, defaultdict
import math
import numpy as np

from .contracts import EVAL, binary, digest, require, probability
from .residual import loss

PERIOD_RULE = "early-warmup-two-early-two-late-v2"
LEGACY_RULE = "design8-global-warmup-four-blocks-v1"
REFERENCE_COUNTS = {"F0":1, "F1":2, "F2":2, "F3":3, "F3_common":4,
                    "F3_progress":4, "F3_signed":4, "F3_progress_signed":5}


def candidate_counts(bundle):
    if not bundle.get("contact_policy"):
        return REFERENCE_COUNTS
    from .contact_policy import rules, extra_counts
    require(bundle["contact_policy"]==rules(),"contact policy rules changed")
    return {**REFERENCE_COUNTS, **extra_counts()}


def evaluation_rows(ledger, bundle, members):
    expected={i for i,r in members.items() if r["role"] in EVAL}
    seen=set()
    rows=[]
    for r in ledger:
        i=r["id"]
        member=members.get(i)
        require(member and i not in seen and (r["role"],r["person"],r["fold"],r["item"])==
                (member["role"],member["person"],member["fold"],bundle["item"]), "scoring roster mismatch")
        seen.add(i)
        if r["role"] in EVAL:
            require(r["pred"] and all(p is None or probability(p) for p in r["pred"].values()),
                    "invalid frozen forecast")
            rows.append(r)
    require({r["id"] for r in rows}==expected,"issued evaluation roster incomplete")
    return rows


def period_of(day,cutoff):
    if day is None or day<0:
        return "unknown"
    return "early" if day<cutoff else "late"


def join(ledger, bundle, bank):
    members=bank.members
    rows=[]
    for r in evaluation_rows(ledger,bundle,members):
        i=r["id"]
        rec = bank.get(members[i],"evaluation") if any(v is not None for v in r["pred"].values()) else {"code":None}
        rows.append(dict(r,assessment_clock={k:members[i][k] for k in ("survey_clock","completed_at","received_at") if k in members[i]} | {k:rec[k] for k in ("completed_at","received_at") if k in rec},recorded_mode=members[i]["mode"],y=binary(rec),w=rec.get("weight"),disposition=rec.get("disposition"),period=period_of(r["day"],bundle["cutoff"])))
    return rows


def metrics(rows, arm):
    flow = Counter()
    observations = []
    for r in rows:
        p, y, w = r["pred"].get(arm), r["y"], r["w"]
        if p is None:
            flow["unissued"] += 1
        elif y not in (0,1):
            flow["invalid_response"] += 1
        elif w is None or not math.isfinite(w) or w<=0:
            flow["invalid_weight"] += 1
        else:
            require(0 <= p <= 1, "prediction outside [0,1]")
            observations.append((p,y,w,r["period"]))
    stats = dict(n_total=len(rows),n_used=len(observations),yes=sum(y for p,y,w,k in observations),
                 excluded=dict(flow),dispositions=dict(Counter(r["disposition"] for r in rows if r.get("disposition"))),fallback=sum(r.get("adjustment",{}).get(arm,{}).get("reason")
                 not in (None,"ok") for r in rows))
    fields = ("brier","signed_pp","abs_pp","logloss","observed_pct","predicted_pct","T","O","U")
    stats["weight_sum"] = sum(w for p,y,w,k in observations)
    if not observations:
        return dict(stats,**dict.fromkeys(fields),boundary_wrong=0)
    den = sum(w for p,y,w,k in observations)
    obs = sum(y*w for p,y,w,k in observations)/den
    mean = sum(p*w for p,y,w,k in observations)/den
    error = 100*(mean-obs)
    parts = defaultdict(float)
    for p,y,w,k in observations:
        parts[k] += 100*w*(p-y)/den
    over = sum(max(0,v) for v in parts.values())
    under = sum(max(0,-v) for v in parts.values())
    ll = sum(w*loss(p,y) for p,y,w,k in observations)/den
    return dict(stats,brier=sum(w*(p-y)**2 for p,y,w,k in observations)/den,signed_pp=error,
                abs_pp=abs(error),observed_pct=100*obs,predicted_pct=100*mean,T=over+under,O=over,U=under,
                logloss="Infinity" if math.isinf(ll) else ll,
                boundary_wrong=sum((p==1 and y==0) or (p==0 and y==1) for p,y,w,k in observations))


def rank_pairs(rows,arm):
    cells = defaultdict(list)
    for r in rows:
        if r["y"] in (0,1) and r["pred"].get(arm) is not None and r["w"] and math.isfinite(r["w"]) and r["w"]>0:
            cells[r["day"],r["fold"]].append(r)
    pairs = ties = 0
    numerator = denominator = 0.
    for cell in cells.values():
        for a in (r for r in cell if r["y"]==1):
            for b in (r for r in cell if r["y"]==0):
                qa,qb = a["pred"][arm],b["pred"][arm]
                w=a["w"]*b["w"]
                pairs+=1
                ties+=qa==qb
                numerator+=w*((qa>qb)+.5*(qa==qb))
                denominator+=w
    return dict(pairs=pairs,ties=ties,weighted_auc=numerator/denominator if denominator else None)


def bounds(rows,arms):
    used = [r for r in rows if r["y"] in (0,1) and r["w"] and math.isfinite(r["w"]) and r["w"]>0
            and all(r["pred"].get(a) is not None for a in arms)]
    if not used:
        return {"n":0,"range":None}
    w = [r["w"] for r in used]
    p = np.array([[r["pred"][a] for a in arms] for r in used])
    return dict(n=len(w), range=[float(100*np.average(f(p,axis=1),weights=w)) for f in (np.min,np.max)],
                observed_pct=float(100*np.average([r["y"] for r in used],weights=w)))


def factorial_contrasts(table):
    fields=("brier","signed_pp","abs_pp","T","O","U")
    pairs=(("F3","F0"),("F1","F0"),("F2","F0"),("F3","F1"),("F3","F2"),("F1","E6"),
           ("fresh","E3"),("interaction","B"),("B_residual","B"),("interaction_residual","interaction"),
           ("interaction_residual","B_residual"),("interaction_residual","B"))
    out={}
    for a,b in pairs:
        if a in table and b in table:
            out[f"{a}-{b}"]={k:table[a][k]-table[b][k] if None not in (table[a][k],table[b][k]) else None
                              for k in fields}
    for label,first,second in (("interaction","F3-F1","F2-F0"),
                               ("panel_interaction","interaction_residual-interaction","B_residual-B")):
        if first in out and second in out:
            out[label]={k:out[first][k]-out[second][k] if None not in (out[first][k],out[second][k])
                        else None for k in fields}
    return out


def direction_summary(rows,arm):
    counts=Counter()
    reasons=Counter()
    fallbacks=Counter()
    applied=[]
    moves=[]
    flips=deletions=0
    for r in rows:
        predicted=r["pred"].get(arm)
        if predicted is None:
            counts["unissued"]+=1
            continue
        trace=r.get("adjustment",{}).get(arm,{})
        base_arm="F0" if arm=="F2" else "F1"
        base=r["pred"].get(base_arm)
        if base is None:
            base=trace.get("base_probability")
        if base is None:
            archived=r.get("base",{})
            base=archived.get("E6" if base_arm=="F1" and r.get("mode")==2 else "E4")
        if base is None:
            counts["unknown_direction"]+=1
            continue
        move=predicted-base
        moves.append(move)
        counts["up" if move>0 else "down" if move<0 else "unchanged"]+=1
        delta=trace.get("applied_delta")
        if delta is None:
            if not move:
                delta=0.
            elif 0<base<1 and 0<predicted<1:
                delta=math.log(predicted/(1-predicted))-math.log(base/(1-base))
        if delta is not None:
            applied.append(delta)
        reason=trace.get("reason","unknown")
        if not move:
            if reason=="ok" and "lambdas" in trace and trace.get("delta") and trace["lambdas"][trace["delta"]<0]==0:
                reason="zero_strength"
            reasons[reason]+=1
        fallbacks[reason]+=1
        flips+=trace.get("direction_flips",0)
        deletions+=trace.get("deletions",0)
    return dict(**{k:counts[k] for k in ("up","down","unchanged","unissued","unknown_direction")},
                issued=len(rows)-counts["unissued"],n_total=len(rows),unchanged_reasons=dict(reasons),
                mean_probability_change=float(np.mean(moves)) if moves else None,
                applied_n=len(applied),mean_applied_delta=float(np.mean(applied)) if applied else None,
                mean_positive=float(np.mean(np.maximum(applied,0))) if applied else None,
                mean_negative=float(np.mean(np.minimum(applied,0))) if applied else None,
                direction_flips=flips,deletions=deletions,flip_rate=flips/deletions if deletions else None,
                fallbacks=dict(fallbacks))


def report(rows):
    arms = sorted({k for r in rows for k in r["pred"]})
    slices = {"all":rows}
    for field in ("period","mode","recorded_mode","role","h"):
        for v in sorted({r.get(field) for r in rows},key=str):
            if field!="h" or any("h" in r for r in rows):
                slices[f"{field}={v}"] = [r for r in rows if r.get(field)==v]
    panel_roles=sorted({r["role"] for r in rows if "h" in r})
    for role in panel_roles:
        for h in (0,1,None):
            slices[f"role={role}/h={h}"]=[r for r in rows if r["role"]==role and r.get("h")==h]
    if any("ref_n" in r for r in rows):
        for available in (False,True):
            slices[f"residual_available={available}"] = [r for r in rows if r.get("ref_n") is not None and (r["ref_n"]>0)==available]
        unknown=[r for r in rows if r.get("ref_n") is None]
        if unknown:slices["residual_available=unknown"]=unknown
    scores = {s:{arm:metrics(part,arm) for arm in arms} for s,part in slices.items()}
    totals = scores["all"]
    contrasts_by_slice={s:factorial_contrasts(table) for s,table in scores.items()}
    contrasts=contrasts_by_slice["all"]
    ranges = {s:[bounds(part,a) for a in (("E4","E6"),("E3","E4","E6","fresh"))] for s,part in
              slices.items() if s=="all" or s.startswith("period=")}
    outside = {}
    for arm in ("F2","F3","F3_common","F3_signed","F3_progress_signed"):
        valid = [r for r in rows if all(r["pred"].get(k) is not None for k in (arm,"E4","E6"))]
        if valid:
            outside[arm]=sum(not min(r["pred"]["E4"],r["pred"]["E6"])<=r["pred"][arm]<=
                             max(r["pred"]["E4"],r["pred"]["E6"]) for r in valid)/len(valid)
    direction={name:direction_summary(rows,name) for name in arms
               if name in ("F2","F3") or name.startswith("F3_") and not name.endswith("_single_issue")}
    if "E3" in arms:
        slices["E3_zero"]=[r for r in rows if r["pred"].get("E3")==0]
        scores["E3_zero"]={a:metrics(slices["E3_zero"],a) for a in arms}
    gates={}
    for a,b in (("F3_progress","F3_matched_ess"),("F3_signed","F3_common"),("F3_signed","F3"),
                ("F3_progress_signed","F3_progress"),("F3_partial_mode","F3")):
        if a in totals and b in totals:
            gates[a+"-"+b]={k:totals[a][k]-totals[b][k] if None not in (totals[a][k],totals[b][k]) else None
                            for k in ("brier","T","abs_pp")}
    calibration={}
    outside_four={}
    for scope,part in slices.items():
        if not scope.startswith("mode="):continue
        trace=[r["adjustment"]["F3"] for r in part if "F3" in r.get("adjustment",{})]
        if trace:
            calibration[scope]=dict(issues=len(part),with_sources=sum(v["n"]>0 for v in trace),
                reference_uses=sum(v["n"] for v in trace),event_uses=sum(v["events"] for v in trace),
                min_ess=min(v["ess"] for v in trace),mean_ess=float(np.mean([v["ess"] for v in trace])),
                fallback=dict(Counter(v["reason"] for v in trace)))
    for arm in outside:
        group=[r["pred"] for r in rows if all(r["pred"].get(k) is not None for k in
               ("E3","E4","E6","fresh",arm))]
        if group:
            endpoints=lambda p:[p[k] for k in ("E3","E4","E6","fresh")]
            outside_four[arm]=sum(not min(endpoints(p))<=p[arm]<=max(endpoints(p)) for p in group)/len(group)
    return dict(scores=scores,contrasts=contrasts,contrasts_by_slice=contrasts_by_slice,attainable=ranges,outside_E4_E6=outside,
                outside_four_controls=outside_four,calibration_by_mode=calibration,
                direction=direction,extension_comparisons=gates,
                rank={s:{a:rank_pairs(part,a) for a in arms} for s,part in slices.items()
                      if s.startswith("h=") or s in ("all","E3_zero")})


def block_plan(ledger, cutoff, probability_hash, rule=PERIOD_RULE):
    """Called on the closed issuance, before opening the evaluation answer store."""
    days = sorted({r["day"] for r in ledger if r.get("role","fresh_eval")=="fresh_eval"
                   and r.get("day") is not None and r["day"]>=0 and r["pred"].get("F0") is not None})
    early = [d for d in days if d<cutoff]
    late = [d for d in days if d>=cutoff]
    def split(dates, n):
        return [part.astype(int).tolist() for part in np.array_split(dates,n)]
    if rule==PERIOD_RULE:
        warmup = early[:len(early)//3]
        blocks = split(early[len(warmup):],2) + split(late,2)
    else:
        require(rule==LEGACY_RULE,"unknown block rule")
        warmup = days[:len(days)//3]
        blocks = split(days[len(warmup):],4)
    return dict(rule=rule, cutoff=cutoff, probability_hash=probability_hash, warmup=warmup,
                blocks=blocks, issued_days=days)


def select_candidate(rows, evidence, input_counts, plan):
    rows=[dict(r,period=period_of(r["day"],plan["cutoff"])) for r in rows]
    blocks=plan["blocks"]
    dates=set(d for block in blocks for d in block)
    subset=[r for r in rows if r["day"] in dates]
    baseline=metrics(subset,"F0")
    periods=("early","late")
    def coverage(part):
        total=metrics(part,"F0")["weight_sum"]
        result={}
        for k in (*periods,"unknown"):
            group=[r for r in part if r["period"]==k]
            stats=metrics(group,"F0")
            result[k]=dict(days=sorted({r["day"] for r in group if r["day"] is not None}),
                           n_total=len(group), n_used=stats["n_used"], weight_sum=stats["weight_sum"],
                           weight_share=stats["weight_sum"]/total if total else None)
        return result
    used=lambda r,arm: (r["pred"].get(arm) is not None and r["y"] in (0,1)
                         and r["w"] is not None and math.isfinite(r["w"]) and r["w"]>0)
    parts=[[r for r in subset if r["day"] in b] for b in blocks]
    enough=all(any(used(r,"F0") for r in part) for part in parts)
    if plan["rule"]==LEGACY_RULE:
        enough &= len(plan["issued_days"])>=6
    baseline_verified=evidence.get("F0")=={"reproduced":True,"asof_verified":True}
    table={}
    for arm in input_counts:
        common=all(used(r,arm)==used(r,"F0") for r in subset)
        m=metrics(subset,arm)
        ok=(enough and baseline_verified and common and evidence.get(arm)=={"reproduced":True,"asof_verified":True}
            and m["brier"] is not None and m["brier"]-baseline["brier"]<.005
            and m["abs_pp"]<=baseline["abs_pp"])
        table[arm]=dict(eligible=ok,paired=common,total=m,blocks=[metrics(part,arm) for part in parts],
                        periods={p:metrics([r for r in subset if r["period"]==p],arm) for p in periods})
    chosen=registered_winner(table,input_counts)
    included=coverage(subset)
    return dict(candidate=chosen, decision="defer" if chosen is None else "retain_E4" if chosen=="F0" else "freeze_one",
                reason="insufficient_block_dates_or_valid_baseline" if not enough else
                "no_eligible_candidate" if chosen is None else None,
                blocks=blocks,plan=plan,plan_hash=digest(plan),table=table,comparison_hash=digest(table),
                selection_coverage=included,estimable_periods=[k for k in periods if included[k]["n_used"]],
                descriptive_coverage=coverage(rows),descriptive_scores={a:metrics(rows,a) for a in input_counts})


def registered_winner(table,input_counts):
    require(all(a in input_counts for a in table),"unknown candidate")
    eligible=[a for a,s in table.items() if s["eligible"]]
    if not eligible:
        return None
    best=min(table[a]["total"]["T"] for a in eligible)
    return min((a for a in eligible if table[a]["total"]["T"]<=best+1e-6),
               key=lambda a:(input_counts[a],list(input_counts).index(a)))
