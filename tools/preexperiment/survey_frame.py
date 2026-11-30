"""Outcome-free, stratified independent contact survey frame and its design diagnostics."""
from collections import Counter, defaultdict
import hashlib
import math
import random

from .contracts import canonical_fold, digest, instant, probability, require, validate_appointments
from .protocol import PERIOD, study_fields

WORDING_HASH = "dfcbb0acad310cf3aa3fd5974d611677ef47c14f4360cf9cfb75821b5379a5a0"
FRAME_FIELDS = {"id", "person", "recruitment", "mode", "age_band", "risk", "stratum", "psu",
                "sampling_probability", "profile_at"}
FINAL = {"refused", "withdrawn", "invalid", "nonresponse", "timed_out", "aborted", "ineligible"}
STATES = FINAL | {"invited", "attempt", "deferred", "pending", "unissued"}
ALGORITHM = "stratum-specific SHA256 seed / CPython 3.12 Random.sample / sorted stable identities v1"


def stratum(row):
    return row["recruitment"], row["mode"]


def prepare(manifest, selection, frame, exclusion):
    """The custodian supplies the authorized scope and same-namespace ANES exclusion index."""
    study = manifest["study_id"]
    require(study and selection["stage"] == "selected" and study != selection["release"]
            and selection["item"] == "contact", "independent study and contact selection required")
    require(manifest["identity_namespace"] == selection["identity_namespace"] == exclusion["identity_namespace"]
            and exclusion["development_release"] == selection["release"]
            and exclusion["coverage"] == "all_ANES_participants" and exclusion["source"],
            "development identity crosswalk coverage")
    item = manifest["metadata"]["questionnaire"]
    wording = hashlib.sha256(item["item_wording"].encode()).hexdigest()
    require(wording == WORDING_HASH == item["wording_sha256"] and item["item_id"] == "V242036"
            and item["recall_period"] == "preceding 12 months" and item["codes"] == {"1":"yes","2":"no"}
            and item["exclude_regular_job_contact"] is True, "V242036 wording, codes or recall mismatch")
    fields = study_fields(manifest["metadata"], study)
    require(all(isinstance(v,str) and v.strip() for v in fields.values())
            and fields["clock"] == "receipt" and fields["period_rule"] == PERIOD
            and fields["profile_availability"] == "before_issue"
            and fields["calibration_role"] != fields["evaluation_role"]
            and manifest["metadata"]["verified_equivalent"] is True, "incomplete study metadata")
    require(manifest["authority"]["study_id"] == study and manifest["authority"]["reference"]
            and "frame_processing" in manifest["authority"]["scopes"]
            and manifest["outcome_state"] == "unopened_before_fieldwork"
            and manifest["evidence_class"] in {"synthetic","independent"}, "frame handoff or authority missing")
    require(manifest["metadata"]["weights"].get("rule")=="inverse_sampling_times_role",
            "unimplemented design weight formula")
    require(type(manifest["seed"]) is int and type(manifest["period_anchor_day"]) is int,
            "integer seed and UTC period anchor required")
    opens = instant(manifest["fieldwork_opens_at"])
    require(opens is not None and manifest["period_anchor_day"] == math.floor(opens), "fieldwork anchor differs")
    require(digest(sorted(frame,key=lambda r:r["id"])) == manifest["frame_hash"]
            and digest(exclusion) == manifest["exclusion_hash"]
            and digest(selection) == manifest["selection_hash"], "handoff hash differs")
    require(type(exclusion.get("person_tokens",[])) is list and all(isinstance(t,str) and len(t)==64
            and all(c in "0123456789abcdef" for c in t) for t in exclusion.get("person_tokens",[])), "invalid identity token")
    blocked = set(selection["development_person_tokens"])
    if "person_tokens" in exclusion:
        require(blocked <= set(exclusion["person_tokens"]), "incomplete development exclusion index")
        blocked.update(exclusion["person_tokens"])
    else:
        require(exclusion.get("checked_frame_hash")==manifest["frame_hash"] and exclusion.get("overlap_count")==0
                and exclusion.get("authority_reference"),"custodian all-ANES overlap check missing")
    rows = sorted(frame,key=lambda r:r["id"])
    require(rows and len({r["id"] for r in rows}) == len(rows) == len({r["person"] for r in rows}),
            "empty frame or duplicate person")
    for row in rows:
        require(set(row) == FRAME_FIELDS and all(isinstance(row[k],str) and row[k].strip()==row[k]
                and row[k] for k in ("id","person","recruitment","stratum","psu")), "frame schema or identity")
        require(digest([manifest["identity_namespace"],row["person"]]) not in blocked, "development overlap")
        require(type(row["mode"]) is int and row["mode"] in range(6)
                and (row["age_band"] is None or type(row["age_band"]) is int and row["age_band"] in range(5))
                and (row["risk"] is None or type(row["risk"]) in (float,int) and probability(row["risk"]))
                and type(row["sampling_probability"]) in (float,int) and 0 < row["sampling_probability"] <= 1,
                "invalid profile or sampling probability")
        if row["profile_at"] is not None:
            require(instant(row["profile_at"]) < opens, "profile unavailable before fieldwork")
        else:
            require(row["age_band"] is None and row["risk"] is None and row["mode"] == 0,
                    "untimed profile values")
    allocation = manifest["allocation"]
    require(len({stratum(a) for a in allocation}) == len(allocation) and
            {stratum(r) for r in rows} <= {stratum(a) for a in allocation}, "missing or duplicate allocation stratum")
    sizes = Counter(stratum(r) for r in rows)
    for a in allocation:
        require(type(a["n"]) is int and 0 <= a["n"] <= sizes[stratum(a)], "impossible stratum allocation")
    return dict(stage="prepared_frame", manifest=manifest, rows=rows)


def draw(prepared,assigned_at=None):
    require(prepared["stage"]=="prepared_frame", "prepared frame required")
    m=prepared["manifest"]
    if assigned_at is not None:
        at=instant(assigned_at)
        require(at<instant(m["fieldwork_opens_at"]) and all(
            r["profile_at"] is None or instant(r["profile_at"])<=at for r in prepared["rows"]),
            "draw must follow available profiles and precede fieldwork")
    by=defaultdict(list)
    for row in prepared["rows"]:
        by[stratum(row)].append(row)
    rows, cells=[],[]
    for a in sorted(m["allocation"],key=stratum):
        group=sorted(by[stratum(a)],key=lambda r:r["person"])
        N,n=len(group),a["n"]
        rng=random.Random(int(digest([m["seed"], *stratum(a)]),16))
        selected={r["person"] for r in rng.sample(group,n)}
        p=n/N if N else None
        cell=dict(a,N=N,p_cal=p,p_eval=1-p if N else None)
        cells.append(cell)
        for r in group:
            rows.append(dict(r,role="fresh_cal" if r["person"] in selected else "fresh_eval",
                             N=N,n=n,p_cal=p,p_eval=1-p))
    return dict(stage="assigned_frame",prepared_hash=digest(prepared),manifest=m,algorithm=ALGORITHM,assigned_at=assigned_at,
                strata=cells,rows=rows,selected_hash=digest(sorted(r["id"] for r in rows if r["role"]=="fresh_cal")))


def bind(assigned, models, exclusion):
    """Attach presurvey forecasts by ID; the issued bundle gets its roles and design from the draw."""
    m=assigned["manifest"]
    require(models["study_id"]==m["study_id"] and models["assignment_hash"]==digest(assigned)
            and digest(exclusion)==m["exclusion_hash"], "model handoff / exclusion source differs")
    rows=assigned["rows"]
    profiles=models["profiles"]
    require(isinstance(models["reference_models"],dict) and models["version"],"missing model source")
    require(set(profiles)=={r["id"] for r in rows}, "forecast roster coverage")
    members, roster, design=[],[],[]
    allowed={"B","A","by_fold_A","pair_inputs","model_version","training_until","original_available"}
    for r in rows:
        f=profiles[r["id"]]
        require(set(f)<=allowed and f["A"]==r["risk"], "forecast/profile fields differ")
        age=r["age_band"] if r["age_band"] is not None else 4
        member=dict(f,id=r["id"],person=r["person"],role=r["role"],mode=r["mode"],age_band=age,
                    fold=canonical_fold(r["person"]),profile_at=r["profile_at"],day=None,
                    recruitment=r["recruitment"],pre_day=None)
        members.append(member)
        if f["A"] is not None:
            roster.append(dict(id=r["id"],A=f["A"],B=f["B"],age_band=age,mode=r["mode"],profile_at=r["profile_at"],
                           risk_fold=member["fold"],pair_inputs=f.get("pair_inputs",{})))
        design.append({**{k:r[k] for k in ("id","stratum","psu")},"sample":"survey"})
    tokens=set(exclusion.get("person_tokens",[]))
    if models.get("panel"):
        require(tokens or (exclusion.get("checked_panel_hash")==digest(models["panel"])
                and exclusion.get("panel_overlap_count")==0),"panel development overlap check required")
    for r in models.get("panel",[]):
        require(set(r) <= {"id","person","fold","A","B","by_fold_A","by_fold_T","by_fold_B","mode",
                "age_band","profile_at","prior_weight","model_version","training_until","stratum","psu",
                "pair_inputs","sample"} and digest([m["identity_namespace"],r["person"]]) not in tokens,
                "panel field or development overlap")
        require(r["sample"] and r["stratum"] and r["psu"] and r["prior_weight"]>0, "panel sampling design")
        design.append({k:r[k] for k in ("id","sample","stratum","psu")})
        members.append(dict(r,role="panel_cal",day=None))
    bundle=dict(schema=1,item="contact",scope="prospective",population="fresh",release=m["study_id"],
                version=models["version"],identity_namespace=m["identity_namespace"],study_metadata=m["metadata"],
                period_anchor_day=m["period_anchor_day"],cutoff=m["period_anchor_day"]+14,
                reference_models=models["reference_models"],members=members,roster=roster,design=design,
                survey_assignment=digest(assigned),survey_manifest=m,survey_weights={r["id"]:
                1/(r["sampling_probability"]*r["p_eval"]) for r in rows if r["role"]=="fresh_eval"})
    if models.get("contact_policy"):
        from .contact_policy import rules
        require(models["contact_policy"]==rules(),"unknown candidate family")
        bundle["contact_policy"]=rules()
    validate_appointments(bundle)
    return bundle


def survey_report(assigned, events, cutoffs):
    """Outcome-blind field export. Each observation is tied to the original draw and an actual server time."""
    require(events["assignment_hash"]==digest(assigned) and events["study_id"]==assigned["manifest"]["study_id"]
            and events["source"],"fieldwork source differs")
    frame={r["id"]:r for r in assigned["rows"]}
    trace=defaultdict(list)
    opened=instant(assigned["manifest"]["fieldwork_opens_at"])
    for e in events["events"]:
        require(set(e) <= {"id","kind","at","completed_at","as_of_at"} and e["id"] in frame
                and e["kind"] in STATES|{"issued","valid"} and instant(e["at"])>=opened, "invalid field event")
        if "as_of_at" in e:
            require(e["kind"] in {"issued","unissued"} and opened<=instant(e["as_of_at"])<=instant(e["at"]),
                    "invalid issue cutoff")
        if e["kind"]=="valid":
            require(instant(e["completed_at"]) is not None and opened<=instant(e["completed_at"])<=instant(e["at"]),
                    "missing server receipt or completion inversion")
        trace[e["id"]].append(e)
    cutoffs=sorted(set(cutoffs)|{e["as_of_at"] for e in events["events"] if "as_of_at" in e and
                               frame[e["id"]]["role"]=="fresh_eval"},key=instant)
    for history in trace.values():
        history.sort(key=lambda e:instant(e["at"]))
        seen=set()
        for e in history:
            require(not (seen & (FINAL|{"valid"}) and e["kind"]!="withdrawn")
                    and (e["kind"] not in {"issued","valid","withdrawn"} or e["kind"] not in seen),
                    "contradictory field disposition")
            seen.add(e["kind"])
    def available(row,at):
        return any(e["kind"]=="valid" and instant(e["at"])<at for e in trace[row["id"]]) and not any(
            e["kind"]=="withdrawn" and instant(e["at"])<=at for e in trace[row["id"]])
    def levels(row):
        q=row["risk"]
        return {"age_band":str(row["age_band"]) if row["age_band"] is not None else "missing",
                "mode":str(row["mode"]) if row["mode"] else "missing",
                "risk":"missing" if q is None else "<.05" if q<.05 else ".05-<.15" if q<.15 else ">=.15"}
    def distribution(rows,role):
        totals=defaultdict(Counter)
        weights=[]
        for r in rows:
            p=1 if role=="frame" else r["p_eval"] if role=="evaluation" else r["p_cal"]
            w=1/(r["sampling_probability"]*p)
            weights.append(w)
            for k,v in levels(r).items(): totals[k][v]+=w
        den=sum(weights)
        return dict(n=len(rows),weight_sum=den,kish=den**2/sum(x*x for x in weights) if den else None,
                    max_weight_share=max(weights)/den if den else None,reason=None if den else "empty_group",
                    shares={k:{v:x/den for v,x in counts.items()} for k,counts in totals.items()})
    def summary(group):
        cal=[r for r in group if r["role"]=="fresh_cal"]
        respondents=[r for r in cal if available(r,math.inf)]
        survey_cutoffs={}
        for t in cutoffs:
            at=instant(t)
            count=0
            for r in cal:
                if not available(r,at) or r["profile_at"] is None or r["risk"] is None:
                    continue
                valid=next(e for e in trace[r["id"]] if e["kind"]=="valid")
                if any(e["kind"]=="issued" and instant(r["profile_at"])<instant(e.get("as_of_at",e["at"]))
                       and instant(e["at"])<=instant(valid["completed_at"])
                       and instant(e["at"])<instant(valid["at"]) for e in trace[r["id"]]):
                    count+=1
            survey_cutoffs[t]=count
        ev=[r for r in group if r["role"]=="fresh_eval"]
        dist={k:distribution(v,k) for k,v in (("frame",group),("assigned",cal),("respondents",respondents),
                                               ("evaluation",ev))}
        def diff(a,b):
            out={}
            for k,counts in dist["frame"]["shares"].items():
                out[k]={v:(dist[a]["shares"].get(k,{}).get(v,0)-dist[b]["shares"].get(k,{}).get(v,0)
                           if dist[a]["n"] and dist[b]["n"] else None) for v in counts}
            return out
        return dict(groups=dist,assignment_minus_frame=diff("assigned","frame"),
                    respondents_minus_assignment=diff("respondents","assigned"),
                    unsupported={g:{k:sorted(set(levels)-set(dist[g]["shares"].get(k,{})))
                                    for k,levels in dist["frame"]["shares"].items()} for g in dist},
                    response_rate=len(respondents)/len(cal) if cal else None,
                    weighted_response_rate=dist["respondents"]["weight_sum"]/dist["assigned"]["weight_sum"] if cal else None,
                    assignment_fraction=len(cal)/len(group) if group else None,
                    base_weighted_assignment_fraction=(sum(1/r["sampling_probability"] for r in cal)/
                        dist["frame"]["weight_sum"] if group else None),
                    response_denominator=len(cal),issued_eligible_by_cutoff=survey_cutoffs,by_cutoff={t:sum(available(r,instant(t)) for r in cal) for t in cutoffs},
                    events=dict(Counter(e["kind"] for r in group for e in trace[r["id"]])),
                    last_status=dict(Counter(trace[r["id"]][-1]["kind"] if trace[r["id"]] else "no_event" for r in group)),
                    never_issued=sum(not any(e["kind"]=="issued" for e in trace[r["id"]]) for r in group))
    return dict(stage="representativeness",study_id=events["study_id"],evidence_class=assigned["manifest"]["evidence_class"],
                assignment_hash=digest(assigned),field_hash=digest(events),all=summary(list(frame.values())),
                strata=[dict(cell,**summary([r for r in frame.values() if stratum(r)==stratum(cell)]))
                        for cell in assigned["strata"]],weight="1 / (original inclusion probability × role probability); frame uses role probability 1; no nonresponse adjustment",
                missing="explicit missing category; empty denominators yield null; unavailable margins have no share",
                cutoff_rule="eligible respondent received strictly before cutoff, withdrawal effective at event time")


def check_draw(assigned):
    m=assigned["manifest"]
    base=sorted(({k:r[k] for k in FRAME_FIELDS} for r in assigned["rows"]),key=lambda r:r["id"])
    require(digest(base)==m["frame_hash"] and assigned==draw(dict(stage="prepared_frame",manifest=m,rows=base),assigned["assigned_at"]),
            "assignment, selection probability or role changed")
