"""Design planning on nonfinal observations, with explicit sampled PSU copies."""
import numpy as np
from scipy.optimize import brentq

from .contracts import AnswerBank, Clock, digest, require, scientific_version
from .forecast import _issue_rows
from .inference import decide, intervals, jackknife, moments, power_plan, replicate_design
from .residual import shift


def cluster_copies(bundle, groups, draws):
    """Expand ordered (sample, stratum, PSU, included roles) draws; keep each original fold."""
    members={r["id"]:r for r in bundle["members"]}
    roster={r["id"]:r for r in bundle["roster"]}
    aliases={}
    frame=[]
    people=[]
    targets=[]
    for slot,(sample,h,psu,roles) in enumerate(draws):
        for origin in groups[sample,h][psu]:
            row=members.get(origin)
            role="panel_cal" if sample=="panel" else "assessment"
            if row and row["role"]=="fresh_cal":
                role="fresh_cal"
            if role not in roles:
                continue
            key=digest([sample,h,slot,origin])
            aliases[key]=origin
            frame.append(dict(id=key,sample=sample,stratum=h,psu=slot))
            if row:
                people.append(dict(row,id=key))
            if origin in roster:
                targets.append(dict(roster[origin],id=key))
        # An out-of-domain PSU still contributes to the design degrees of freedom.
        if not frame or frame[-1]["psu"]!=slot:
            frame.append(dict(id=digest([sample,h,slot,None]),sample=sample,stratum=h,psu=slot))
    return dict(bundle,members=people,roster=targets,design=frame),aliases


def scenario_offsets(rows, scenario):
    """Calibrate each period against the reissued baseline on this exact draw."""
    require(scenario in power_plan()["scenarios"],"unregistered power scenario")
    offsets={}
    for period in ("early","late"):
        used=[r for r in rows if r["period"]==period and r["y"] in (0,1) and
              r["w"] is not None and np.isfinite(r["w"]) and r["w"]>0 and r["pred"].get("F0") is not None]
        if not used:
            return None
        if scenario=="observed":
            offsets[period]=0.
            continue
        w=[r["w"] for r in used]
        target=np.average([r["y"] for r in used],weights=w)
        if scenario=="opposing_periods":
            target+=.01 if period=="early" else -.01
        q=[r["pred"]["F0"] for r in used]
        def error(d):
            return np.average([shift(p,d) for p in q],weights=w)-target
        if not error(-750)<0<error(750):
            return None
        offsets[period]=float(brentq(error,-750,750))
    return offsets


def simulate(bundle,adapter,scored,settings):
    require(bundle["scope"]!="prospective" and bundle["population"]=="fresh" and
            scored["stage"]=="scored" and scored["source"]==digest(bundle) and
            scored["software"]==scientific_version(),"power study provenance mismatch")
    if bundle.get("native_work"):
        from .anes import inference_design
        bundle=dict(bundle,design=inference_design(bundle))
    bank=AnswerBank(bundle,adapter)
    bank.verify_calibration(scored.get("calibration_commitment"))
    groups=replicate_design(bundle["design"])
    require({r["id"] for r in bundle["members"]+bundle["roster"]} <=
            {r["id"] for r in bundle["design"]},"power requires roster PSU coverage")
    observations={r["id"]:r for r in scored["score_rows"]}
    clock=Clock(**scored["clock"])
    arm=settings["arm"]
    trials=settings["trials"]
    require(type(trials) is int and trials>0 and arm!="F0" and any(arm in r["pred"] for r in observations.values()),
            "invalid power arm or trial count")
    result=[]
    for size in settings["sizes"]:
        require(set(size)=={"panel_cal","fresh_cal","assessment"} and
                all(np.isfinite(x) and x>0 for x in size.values()),"invalid relative PSU sample sizes")
        for scenario in power_plan()["scenarios"]:
            rng=np.random.default_rng(settings["seed"])
            metrics=[]
            for _ in range(trials):
                draws=[]
                for (sample,h),psus in groups.items():
                    units=list(psus)
                    roles=["panel_cal"] if sample=="panel" else ["fresh_cal","assessment"]
                    reps={role:max(2,round(size[role]*len(units))) for role in roles}
                    for j in range(max(reps.values())):
                        draws.append((sample,h,units[rng.integers(len(units))],{r for r in roles if j<reps[r]}))
                sampled,aliases=cluster_copies(bundle,groups,draws)
                class CopiedAnswers:
                    def get(self,row,purpose):
                        return bank.get(bank.members[aliases[row["id"]]],purpose)
                copied=CopiedAnswers()
                def reissue(factors):
                    rows=[]
                    for r in _issue_rows(sampled,copied,clock,factors):
                        old=observations.get(aliases[r["id"]])
                        if old and all(r["pred"].get(k) is not None for k in ("F0",arm)):
                            w=old["w"]
                            rows.append(dict(old,id=r["id"],pred=r["pred"],w=None if w is None else w*factors.get(r["id"],1)))
                    return rows
                base=reissue({})
                offsets=scenario_offsets(base,scenario)
                if offsets is None:
                    continue
                def statistic(factors):
                    rows=[]
                    for r in reissue(factors) if factors else base:
                        if r["period"] in offsets:
                            adjusted={k:shift(r["pred"][k],offsets[r["period"]]) for k in ("F0",arm)}
                            rows.append(dict(r,pred=adjusted))
                    return moments(rows,arm,"F0")
                try:
                    p,c,df,_=jackknife(sampled["design"],statistic)
                except ValueError as err:
                    if str(err) not in ("unestimable replicate domain","paired time domain unavailable"):
                        raise
                    continue
                ci=intervals(p,c,df)
                ncal=sum(r["role"].endswith("_cal") for r in sampled["members"])
                metrics.append((int(decide(ci,True,True)["adopt"]),np.ptp(ci["brier95"]),
                                np.ptp(ci["abs95_pp"]), (abs(p[1])-abs(p[1]+p[2]))/max(ncal,1)))
            result.append(dict(size=size,scenario=scenario,trials=trials,unestimable=trials-len(metrics),
                               joint_pass_probability=sum(r[0] for r in metrics)/trials,
                               mean_widths_and_gain_per_calibration=np.mean(metrics,axis=0)[1:].tolist() if metrics else None))
    return result
