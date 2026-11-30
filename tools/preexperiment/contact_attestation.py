"""Reuse an attested parent issuance and verify every new calculation in date-truncated views."""
from collections import defaultdict
import numpy as np
from .contracts import AnswerBank,Clock,binary,digest,require,scientific_version,forecast_commitment
from . import contact_policy as policy
from .scoring import candidate_counts


def attest(bundle,ledger,adapter,parent,prior):
    prov=bundle["policy_parent"]
    require(ledger["stage"]=="issued" and ledger["source"]==digest(bundle) and ledger["software"]==scientific_version() and
            digest(parent)==prov["issue_hash"] and digest(prior)==prov["attestation_hash"] and
            prior["issue_hash"]==prov["issue_hash"] and parent["source"]==prior["source"]==prov["bundle_hash"] and
            parent["software"]==prov["historical_software"] and prior["evaluation_reads"]==0,"parent proof differs")
    require(ledger["calibration_commitment"]==parent["calibration_commitment"] and
            ledger["probability_hash"]==forecast_commitment(ledger["rows"]) and ledger["clock"]==parent["clock"],"parent calibration or issue clock differs")
    old={r["id"]:r for r in parent["rows"]}
    rows=ledger["rows"]
    require(len(old)==len(rows)==len({r["id"] for r in rows}),"parent frame differs")
    clock=Clock(**ledger["clock"])
    require(clock==Clock(),"parent attestation requires original historical clock")
    for r in rows:
        o=old[r["id"]]
        fields=("role","issue","fold","mode","reference_commit","pair_issues","training_until","last_panel")
        require(all(r.get(k)==o.get(k) for k in fields) and all(r["pred"].get(k)==p for k,p in o["pred"].items()),
                "parent probabilities or as-of evidence changed")
        if r["pred"].get("F1") is not None:
            b=r["policy_basis"];raw=r["adjustment"]["F3"]["raw_delta"]
            require(b["fresh_offset"]==raw==o["adjustment"]["F3"]["raw_delta"] and 0<r["pred"]["B"]<1 and
                    abs(policy.safe_shift([r["pred"]["B"]],b["mode_offset"])[0]-r["pred"]["F1"])<=1e-12,
                    "unverified roster offset; run full native attestation")
    days=sorted({r["issue"] for r in rows if r["issue"] is not None})
    members={u["id"]:u for u in bundle["members"]}
    cal={r["id"]:members[r["id"]] for r in rows if r["role"]=="fresh_cal" and r["pred"]["F1"] is not None}
    bank=AnswerBank(bundle,adapter)
    comparisons=0
    for day in days:
        # The derived issuer receives only base forecasts already published at this cutoff.
        # Profiles and answers are truncated independently, including tied arrivals.
        visible=[r for r in rows if r["issue"] is not None and r["issue"]<=day]
        view=dict(bundle,members=[members[r["id"]] for r in visible],roster=[r for r in bundle["roster"] if clock.known(r,day)])
        answers={}
        for i,u in cal.items():
            a=clock.arrival(u)
            if u.get("valid",True) and a is not None and a<day:
                y=binary(bank.get(u,"calibration"))
                if y is not None:answers[i]=y
        layout=policy.PolicyLayout(view,clock,visible,answers)
        v,q=policy.ledger_arrays(layout,visible)
        prediction,detail=layout.evaluate(v,q,only_time=day,details=True)
        for i,r in enumerate(visible):
            if r["issue"]!=day:continue
            for a in policy.extra_counts():
                p=prediction[a][i];target=r["pred"][a]
                require((np.isnan(p) and target is None) or p==target,"truncated contact probability differs")
            require(r["contact_policy_trace"]==detail.get(r["id"],{"reason":"unissued","common_disposition":"unissued"}),"truncated contact evidence differs")
            comparisons+=1
    checks=dict(prior["checks"])
    require(all(checks[a]=={"reproduced":True,"asof_verified":True} for a in ("F0","F1","F3","F3_common")),"base as-of check failed")
    checks.update({a:dict(reproduced=True,asof_verified=True) for a in policy.extra_counts()})
    require(set(checks)==set(candidate_counts(bundle)) and bank.reads["evaluation"]==0,"as-of evidence incomplete")
    return dict(stage="attested",source=digest(bundle),issue_hash=digest(ledger),checks=checks,
        strict_reference_available=parent["strict_reference_source"],plans_hash=digest(ledger["selection_plans"]),
        reference_hash=ledger["reference_hash"],checked_issues=comparisons,checked_days=len(days),
        calibration_reads=bank.reads["calibration"],evaluation_reads=0,parent_attestation=prov["attestation_hash"],rule_hash=digest(policy.rules()))


def parent_evaluation(bundle,path):
    """Open only on the scoring service's first allowed join after the issue lock verifies."""
    from .contracts import thaw
    by_id=None
    def answer(row,purpose):
        nonlocal by_id
        require(purpose=="evaluation","parent ledger supplies assessment only")
        if by_id is None:
            spec=bundle["policy_parent"]
            prev=thaw(path,spec["score_hash"])
            require(prev["source"]==spec["bundle_hash"] and prev["issue_hash"]==spec["issue_hash"] and
                    prev["stage"]=="scored" and prev["release"]==bundle["release"] and prev["item"]==bundle["item"],
                    "parent assessment mismatch")
            by_id={r["id"]:r for r in prev["score_rows"]}
            require(len(by_id)==len(prev["score_rows"]) and set(by_id)=={u["id"] for u in bundle["members"]
                    if u["role"]=="fresh_eval"},"parent evaluation frame differs")
        r=by_id[row["id"]]
        require((r["role"],r["person"],r["fold"],r["day"])==(row["role"],row["person"],row["fold"],row["day"]),
                "parent respondent or issue differs")
        return dict(code={1:1,0:2,None:None}[r["y"]],weight=r["w"],disposition=r.get("disposition"))
    return answer
