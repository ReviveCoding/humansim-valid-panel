"""Independent checks of issued-time invariance and previously published summaries."""
from collections import Counter

from .contracts import AnswerBank, Clock, HISTORICAL, digest, require, scientific_version
from .scoring import bounds, metrics, candidate_counts
from .workflow import REFERENCE_COUNTS, predictions


def attest(bundle,ledger,adapter):
    require(ledger["stage"]=="issued" and ledger["source"]==digest(bundle) and bundle["population"]=="fresh"
            and bundle["scope"]!="prospective","wrong development issuance")
    require(ledger["software"]==scientific_version(),"issuance code changed")
    clock=Clock(**ledger["clock"])
    require(clock.kind=="day","development preselection requires the preregistered day clock")
    arms=list(candidate_counts(bundle))
    require(bundle["scope"]=="synthetic" or ledger["original"]["checked"]>0,"missing independent control comparison")
    # Reissue each date in a truncated world. No reader in that world can resolve an
    # evaluation label or an answer which will arrive at/after its cutoff.
    days=sorted({r["issue"] for r in ledger["rows"] if r["issue"] is not None})
    checks={a:{"reproduced":True,"asof_verified":True} for a in arms}
    strict=ledger.get("strict_reference_source",False) and any("F0" in p and "F1" in p and p["calibrator_fold"]!=p["target_fold"] for r in ledger["rows"] for p in r.get("pair_issues",{}).values())
    for arm in arms:
        if arm not in ("F0","F1"):
            checks[arm]["asof_verified"]=strict
    count=0
    memo={}
    for day in days:
        def present(r):
            issued=clock.at(r,"issue")
            end=clock.at(r,"arrival")
            return (issued is not None and issued<=day or issued is None and r["role"].endswith("_cal")
                    and end is not None and end+clock.lag<day)
        past=[r for r in bundle["members"] if present(r)]
        view=dict(bundle,members=past,roster=[r for r in bundle["roster"] if clock.known(r,day)])
        def previous(r,purpose):
            when=clock.arrival(r)
            if when is None and clock.at(r,"issue") is None:
                when=clock.at(r,"arrival")+clock.lag
            require(purpose=="calibration" and when is not None and when<day,"future answer read in replay")
            if r["id"] not in memo:memo[r["id"]]=adapter(r,purpose)
            return memo[r["id"]]
        issued=predictions(view,AnswerBank(view,previous),clock)
        original={r["id"]:r for r in ledger["rows"] if r["issue"]==day}
        current={r["id"]:r for r in issued if r["issue"]==day}
        require(original.keys()==current.keys(),"truncated replay membership differs")
        for i,r in current.items():
            source=original[i]
            if r.get("reason")=="unreconstructible" and r["role"]=="fresh_cal":
                require(r==source,"unreconstructible calibration status changed")
                count+=1
                continue
            for a in arms:
                genuine=(a in r["pred"] and r["pred"][a]==source["pred"].get(a))
                asof=(r["training_until"]<day and r["reference_commit"]==source["reference_commit"]
                      and all(t is None or t<day for t in (r["last_panel"],r["adjustment"].get(a,{}).get("last_arrival"))))
                if a not in ("F0","F1"):
                    asof &= r.get("pair_issues")==source.get("pair_issues")
                checks[a]["reproduced"] &= genuine
                checks[a]["asof_verified"] &= asof
            count+=1
    require(count and count==sum(r["issue"] is not None for r in ledger["rows"]),"no verifiable development issues")
    return dict(stage="attested",source=digest(bundle),issue_hash=digest(ledger),checks=checks,
                strict_reference_available=strict, plans_hash=digest(ledger["selection_plans"]), reference_hash=ledger.get("reference_hash"),
                checked_issues=count,checked_days=len(days),calibration_reads=len(memo),evaluation_reads=0)


# Printed precision in section 2. Errors here are percentage points.
RATE_TABLE={"E3": (.082406,.5413,1.9804,-.6585,1.2595),
            "E4": (.081633,.1463,1.5858,-1.0538,1.2957),
            "mix10": (.081547,-.0656,1.3208,-1.2215,1.2666),
            "mix50": (.081378,-.9133,.2606,-1.8921,1.1503),
            "fresh": (.081563,-1.9730,-1.0646,-2.7304,1.9730),
            "E6": (.081368,-.1630,1.4102,-1.4746,1.4453),
            "E4_E6_half": (.081484,-.0083,1.4980,-1.2642,1.3705),
            "F1": (.081454,-.0014,1.5027,-1.2555,1.3679)}
RANGES={"all":(9.36993,9.09199,9.63119,7.22192,10.29592),
        "early":(8.92761,10.14105,10.71016,7.74977,11.24366),
        "late":(9.73871,8.21736,8.73163,6.78185,9.50575)}


def compare(values,reference,tolerances):
    require(len(values)==len(reference)==len(tolerances) and all(v is not None and abs(v-r)<=t
            for v,r,t in zip(values,reference,tolerances)),"historical comparison outside printed precision")


def historical(bundle,scored):
    require(scored["stage"]=="scored" and scored["source"]==digest(bundle) and scored["original"]["checked"]>0
            and bundle.get("native_work") and bundle["item"]=="contact" and bundle["population"]=="fresh"
            and Clock(**scored["clock"])==Clock(),"requires reconstructed nonfinal contact controls")
    rows=scored["score_rows"]
    parts={"all":rows,**{k:[r for r in rows if r["period"]==k] for k in ("early","late")}}
    whole=metrics(rows,"E4")
    roles=Counter(r["role"] for r in bundle["members"])
    require(len(rows)==HISTORICAL["issued"],"historical evaluation roster differs")
    counts=dict(bundle["partition_counts"],panel_cal=roles["panel_cal"],fresh_cal=roles["fresh_cal"],
        issued=sum(all(r["pred"].get(k) is not None for k in ("E4","E6")) for r in rows),scored=whole["n_used"],yes=whole["yes"],early=metrics(parts["early"],"E4")["n_used"],
        late=metrics(parts["late"],"E4")["n_used"],unknown_pre=sum(r["history_available_until"] is None or
        r["history_available_until"]<0 for r in rows),days=len({r["day"] for r in rows}),
        cells=len({(r["day"],r["fold"]) for r in rows}),no_panel=sum(r["panel_n"]==0 for r in rows),
        fitted=sum(r["balance"].get("status")=="fitted" for r in rows))
    for k,v in counts.items():require(v==HISTORICAL[k],"historical denominator differs: "+k)
    checked={}
    for arm,expected in RATE_TABLE.items():
        a,e,l=[metrics(parts[k],arm) for k in ("all","early","late")]
        values=[a["brier"],a["signed_pp"],e["signed_pp"],l["signed_pp"],a["T"]]
        compare(values,expected,[5.01e-7]+[5.01e-5]*4)
        checked[arm]=values
    spans={}
    for k,data in parts.items():
        a=bounds(data,["E4","E6"]); b=bounds(data,["E3","E4","E6","fresh"])
        values=[a["observed_pct"],*a["range"],*b["range"]]
        compare(values,RANGES[k],[5.01e-6]*5)
        spans[k]=values
    return dict(source=digest(bundle),issue_hash=scored["issue_hash"],counts=counts,table=checked,ranges=spans,
                original=scored["original"],archived_E5_scope="19 locked blocks and five CSVs verified by validate_work")
