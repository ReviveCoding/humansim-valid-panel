"""Server-side as-of verification, scoped outcome release, and aggregate fieldwork export."""
from .contracts import (AnswerBank, Clock, binary, digest, instant, read, require, scientific_version)
from .forecast import fresh_issue
from .survey_frame import FINAL


def authorized(bundle,scope):
    authority=bundle["survey_manifest"]["authority"]
    require(authority["study_id"]==bundle["release"] and scope in authority["scopes"],"survey authority missing: "+scope)


def enrollment(bundle,selection,contract):
    from .workflow import registration
    authorized(bundle,"shadow_issuance")
    require(digest(selection)==bundle["survey_manifest"]["selection_hash"],"unbound selection")
    if selection["candidate"]=="F0" and selection["decision"]=="retain_E4":
        result=dict(stage="registered",mode="baseline_observation",candidate=None,reference="F0",
                    source=digest(bundle),selection_hash=digest(selection),software=scientific_version(),
                    independent_release=bundle["release"],membership_hash=digest(sorted((r["id"],r["role"]) for r in bundle["members"])),
                    design_hash=digest(bundle["design"]),item=bundle["item"],cutoff=bundle["cutoff"])
    else:
        require(contract is not None,"candidate equivalence declaration required")
        authorized(bundle,"candidate_registration")
        result=registration(selection,bundle,contract,selection["release"])
    result.update(assignment_hash=bundle["survey_assignment"],evidence_class=bundle["survey_manifest"]["evidence_class"],
                  issue_rule="fresh_issue / receipt strictly before as_of / historical pair exclusions",
                  weights="inverse(original inclusion × evaluation assignment); complete paired cases",
                  weights_hash=digest(bundle["survey_weights"]),period_anchor_day=bundle["period_anchor_day"])
    return result


def attest_closure(bundle,ledger,events):
    """Reconstruct from frozen server stamps. Verify original probabilities, individual pair sources and reference hashes."""
    actual=ledger["actual_clocks"]
    rows=[dict(r,**actual[r["id"]],day=int(instant(actual[r["id"]]["issued_at"]))
               if actual[r["id"]]["issued_at"] else None) for r in bundle["members"]]
    full=dict(bundle,members=rows)
    def calibration(row,purpose):
        require(purpose=="calibration","forbidden role in closure")
        return events[row["id"],"received"]
    replay={r["id"]:r for r in fresh_issue(full,AnswerBank(full,calibration),Clock("receipt"))}
    counts={"issued_events":0,"calibration_pairs":0,"references":0,"unissued_evaluation":0}
    for (i,kind),e in events.items():
        if kind!="issued":continue
        counts["issued_events"]+=1
        at,published=instant(e["as_of_at"]),instant(e["issued_at"])
        require(at<=published and all(instant(actual[j]["received_at"])<at for j in e["calibration_ids"]),
                "issuance consulted a tied or later receipt")
        if "row" not in e:continue
        r=e["row"]
        other=replay[i]
        require(r["id"]==i and r["reference_commit"]==other["reference_commit"]
                and r["ref_n"]==other["ref_n"] and r["pair_issues"]==other["pair_issues"]
                and all(p==other["pred"].get(k) for k,p in r["pred"].items()),"as-of replay mismatch")
        counts["references"]+=r["ref_n"]
        counts["calibration_pairs"]+=sum("F1" in p for p in r["pair_issues"].values())
    counts["unissued_evaluation"]=sum(r.get("reason")=="unissued_at_close" for r in ledger["rows"])
    return dict(counts,asof_verified=True,source=digest(bundle),event_hash=ledger["event_hash"],
                probability_hash=ledger["probability_hash"],evaluation_reads=0)


def field_export(bundle,events):
    fresh={r["id"] for r in bundle["members"] if r["role"].startswith("fresh_")}
    out=[]
    for (i,k),v in events.items():
        if i not in fresh:continue
        if k=="issued":
            emitted=any(q is not None for q in v["row"]["pred"].values())
            out.append(dict(id=i,kind="issued" if emitted else "unissued",at=v["issued_at"],as_of_at=v["as_of_at"]))
        elif k=="received":
            out.append(dict(id=i,kind="valid" if type(v["code"]) is int and binary(v) is not None else "invalid",
                            at=v["received_at"],completed_at=v["completed_at"]))
        elif k.startswith("field:"):
            out.append(dict(id=i,**v))
    return dict(study_id=bundle["release"],assignment_hash=bundle["survey_assignment"],
                source="shadow server event journal",events=out)


def verify_seal(bundle,ledger,expected,db_events):
    seal=db_events.get(("study","closed"),{})
    a=ledger.get("timing_attestation",{})
    require(ledger["stage"]=="issued" and ledger["source"]==digest(bundle) and a.get("asof_verified")
            and seal.get("sha256")==expected==digest(ledger) and a["probability_hash"]==ledger["probability_hash"]
            and a["source"]==ledger["source"] and a["event_hash"]==ledger["event_hash"]
            and ledger["event_hash"]==digest([v for k,v in db_events.items() if k!=("study","closed")]),
            "evaluation join requires matching server closure and as-of verification")


def assessment_reader(bundle,ledger,release,directory):
    authorized(bundle,"score")
    require(ledger["registration"]["candidate"] and release["study_id"]==bundle["release"]
            and release["lock_hash"]==digest(ledger) and release["authority_reference"]
            and release["role"]=="evaluation_custodian","authorized registered comparison release required")
    ids={r["id"] for r in ledger["rows"]}
    require(set(release["cases"])==ids,"release disposition missing from denominator")
    for row in ledger["rows"]:
        case=release["cases"][row["id"]]
        require(case["status"] in FINAL|{"unissued","deferred","pending","responded"} and
                (case["status"]!="unissued" or all(x is None for x in row["pred"].values())),
                "release conflicts with issued ledger")
    def lookup(row,purpose):
        i=row["id"]
        require(purpose=="evaluation" and row["role"]=="fresh_eval","evaluation role")
        case=release["cases"][i]
        if case["status"]!="responded" or ledger["actual_clocks"][i]["inactive_at"]:
            require(case["status"] in FINAL|{"unissued","deferred","pending","responded"},"unknown evaluation disposition")
            return dict(code=None,disposition="ineligible" if ledger["actual_clocks"][i]["inactive_at"] else case["status"])
        record=read(directory/(digest(["contact",i])+".json"))
        require(case["record_hash"]==digest(record) and record["id"]==i and record["role"]==row["role"]
                and record["item"]=="contact" and record["release"]==bundle["release"],"evaluation record mismatch")
        published=instant(ledger["actual_clocks"][i]["issued_at"])
        completed,received=instant(record["completed_at"]),instant(record["received_at"])
        require(completed is not None and received is not None and published<completed<=received,
                "evaluation known before issuance or lacks a server receipt")
        require(type(record["code"]) is int,"invalid response code type")
        return dict(code=record["code"],weight=bundle["survey_weights"][i],disposition=case["status"],
                    completed_at=record["completed_at"],received_at=record["received_at"])
    return lookup
