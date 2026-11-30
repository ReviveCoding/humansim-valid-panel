"""Application services shared by command-line runs and isolated fixture adapters."""
from collections import Counter
from dataclasses import asdict

from .contracts import AnswerBank, Clock, instant, digest, freeze, require, thaw, validate, scientific_version, forecast_commitment, probability, validate_appointments
from .protocol import check_independent, development_reference
from .forecast import fresh_issue
from .references import has_pair_source
from .inference import decide, joint
from .panel import panel_issue
from .scoring import candidate_counts, join, report, select_candidate, registered_winner, block_plan, PERIOD_RULE, LEGACY_RULE, REFERENCE_COUNTS

BASELINE="F0"



def predictions(bundle,bank,clock,factors=None,fixed_roster=False):
    if bundle["population"]=="external":
        from .external import issue as external_issue
        return external_issue(bundle,bank,clock,factors)
    if bundle["population"]=="panel":
        return panel_issue(bundle,bank,clock,factors,fixed_roster)
    return fresh_issue(bundle,bank,clock,factors,fixed_roster)


def original_checks(rows,clock):
    checks=0; maximum=0.
    for row in rows:
        if row["role"]!="fresh_eval" or clock!=Clock(): continue
        for k,q in row["original_controls"].items():
            require(row["pred"].get(k) is not None,"missing frozen control")
            require(probability(q),"invalid frozen reference probability")
            maximum=max(maximum,abs(row["pred"][k]-q)); checks+=1
    require(maximum<2e-9,"reconstructed original controls differ")
    return dict(checked=checks,maximum=maximum)


def issue(bundle,adapter,clock,out,registration=None):
    validate(bundle)
    bank=AnswerBank(bundle,adapter)
    require(bundle["scope"]!="prospective" and registration is None,"actual issuance requires a registered shadow study")
    ledger=predictions(bundle,bank,clock)
    checks=original_checks(ledger,clock) if bundle["population"]!="panel" else {}
    require(bank.reads["evaluation"]==0,"assessment read at issuance")
    payload=dict(stage="issued",source=digest(bundle),scope=bundle["scope"],release=bundle["release"],
                 item=bundle["item"],cutoff=bundle["cutoff"],clock=asdict(clock),rows=ledger,
                 probability_hash=forecast_commitment(ledger),software=scientific_version(),original=checks,calibration_commitment=bank.calibration_commitment(),answer_reads=bank.reads,registration=registration)
    if bundle["population"]=="fresh":
        payload["selection_plans"]={rule:block_plan(ledger,bundle["cutoff"],payload["probability_hash"],rule)
                                    for rule in (PERIOD_RULE,LEGACY_RULE)}
        reference=development_reference(bundle)
        payload.update(strict_reference_source=has_pair_source(bundle),development_reference=reference, reference_hash=digest(reference) if reference else None)
    return freeze(out,payload)


def score(bundle,adapter,ledger_path,expected,out):
    ledger=thaw(ledger_path,expected)
    require(ledger["stage"]=="issued" and ledger["source"]==digest(bundle),"issue/assessment version mismatch")
    require(ledger["software"]==scientific_version(),"scoring software differs from issuance")
    require(forecast_commitment(ledger["rows"])==ledger["probability_hash"],"probability block differs")
    if bundle["scope"]=="prospective":
        require(ledger["registration"]["source"]==digest(bundle) and ledger.get("event_hash") and
                ledger["registration"]["software"]==ledger["software"],"invalid shadow study closure")
    if bundle["population"]=="fresh" and bundle["scope"]!="prospective":
        for rule in (PERIOD_RULE,LEGACY_RULE):
            require(ledger.get("selection_plans",{}).get(rule)==block_plan(
                ledger["rows"],bundle["cutoff"],ledger["probability_hash"],rule),"selection roster or dates changed")
        require(ledger.get("development_reference")==development_reference(bundle),"development reference differs")
    bank=AnswerBank(bundle,adapter)
    rows=join(ledger["rows"],bundle,bank)
    expected_ids={r["id"] for r in bundle["members"] if r["role"] in ("fresh_eval","panel_dev","panel_train")}
    require({r["id"] for r in rows}==expected_ids,"issued roster incomplete")
    # One permitted evaluation join; inference reuses precisely these contributions.
    payload=dict(stage="scored",source=digest(bundle),issue_hash=expected,probability_hash=ledger["probability_hash"],software=ledger["software"],scope=bundle["scope"],
                 item=bundle["item"],release=bundle["release"],score_rows=rows,report=report(rows),
                 answer_reads=bank.reads,clock=ledger["clock"],original=ledger["original"],
                 registration=ledger["registration"], actual_clocks=ledger.get("actual_clocks"),
                 calibration_commitment=ledger["calibration_commitment"])
    for key in ("selection_plans","development_reference","reference_hash","strict_reference_source"):
        if key in ledger:
            payload[key]=ledger[key]
    if bundle["population"]=="fresh":
        exclusions=Counter()
        for row in rows:
            exclusions.update(row.get("reference_exclusions",{}))
        payload["report"]["reference_reconstruction"]=dict(pair_source=ledger.get("strict_reference_source",False),
            eligible_reference_uses=sum(r.get("ref_n",0) for r in rows),excluded_reference_uses=dict(exclusions))
    if bundle["population"]=="external":
        from .external import verify_scores
        payload["external_comparison"]=verify_scores(bundle,Clock(**ledger["clock"]),payload["report"]["scores"]["all"])
        payload["external_frame_flow"]={k:bundle.get(k) for k in ("outside_clock_or_weight","missing_start")}
    payload["followup"]=next_decisions(payload["report"])
    return freeze(out,payload)


def inference(bundle,adapter,scored,arm,scope,domain=None,reference=None):
    require(scored["stage"]=="scored" and scored["source"]==digest(bundle),"score provenance mismatch")
    require(scored["software"]==scientific_version(),"scientific software differs from issuance")
    if arm in candidate_counts(bundle) and arm not in ("F0","F1"):
        require(scored.get("strict_reference_source"),"strict reference source unavailable for inference")
    if bundle.get("native_work"):
        from .anes import inference_design
        bundle=dict(bundle,design=inference_design(bundle))
    if scored.get("actual_clocks") is not None:
        members=[]
        for r in bundle["members"]:
            stamps=scored["actual_clocks"][r["id"]]
            when=instant(stamps["issued_at"])
            members.append(dict(r,**dict(stamps,day=int(when) if when is not None else None)))
        bundle=dict(bundle,members=members)
    bank=AnswerBank(bundle,adapter)
    if scope!="fixed_ledger":
        bank.verify_calibration(scored.get("calibration_commitment"))
    clock=Clock(**scored["clock"])
    def replay(factors,fixed_roster):
        return predictions(bundle,bank,clock,factors,fixed_roster)
    ref=reference or ("B" if bundle["population"]=="panel" else BASELINE)
    if scope!="fixed_ledger":
        # Confirm that resampling starts from the actual issued point, before deleting a PSU.
        reproduced={r["id"]:r for r in replay({},scope=="fixed_roster")}
        for row in scored["score_rows"]:
            require(row["id"] in reproduced,"refit assessment roster differs")
            predicted=reproduced[row["id"]]["pred"]
            for method in (arm,ref):
                require(method in predicted and method in row["pred"],"unknown inferential contrast")
                a,b=predicted[method],row["pred"][method]
                require((a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1e-12),
                        "unperturbed reissue differs from frozen forecast")
    ci=joint(bundle,scored["score_rows"],replay,arm,ref,scope,domain)
    registration=scored["registration"]
    independent=bundle["scope"]=="prospective" and registration is not None and registration["candidate"]==arm
    rows=scored["score_rows"]
    paired=bool(rows) and all(arm in r["pred"] and ref in r["pred"] and
                              (r["pred"][arm] is None)==(r["pred"][ref] is None) for r in rows)
    require(any(arm in r["pred"] and ref in r["pred"] for r in rows),"unknown inferential contrast")
    decision=decide(ci,independent and ref=="F0" and not domain and scope=="joint",paired)
    return dict(intervals=ci,decision=decision,followup=next_decisions(scored["report"],independent=decision)
                if independent else None)


def registration(selection,bundle,contract,development_release):
    arm=selection["candidate"]
    require(selection.get("stage")=="selected" and selection["decision"]=="freeze_one" and
            arm in candidate_counts(bundle) and arm!="F0","no registered candidate selected")
    require(selection["comparison_hash"]==digest(selection["table"]) and
            arm==registered_winner(selection["table"],candidate_counts(bundle)) and selection["release"]==development_release,
            "candidate comparison or development release differs")
    require(bundle["scope"]=="prospective" and bundle["release"]!=development_release,"reused development sample")
    require(selection["software"]==scientific_version(),"candidate software has changed since selection")
    development=set(selection["development_person_tokens"])
    require(selection["item"]==bundle["item"] and selection["identity_namespace"]==bundle["identity_namespace"] and
            not development.intersection(digest([bundle["identity_namespace"],r["person"]]) for r in bundle["members"]),
            "independent roster reuses development identities or a different identity namespace")
    require(selection.get("plan",{}).get("rule")==PERIOD_RULE and selection.get("plan_hash")==digest(selection["plan"]),
            "full-period selection plan missing or changed")
    reference=selection.get("development_reference")
    check_independent(reference,selection.get("reference_hash"),bundle,contract)
    if arm not in ("F0","F1"):
        require(has_pair_source(bundle),"independent survey lacks pair-excluded reference models")
    validate_appointments(bundle)
    return dict(stage="registered",selection_hash=digest(selection),software=selection["software"],source=digest(bundle),candidate=selection["candidate"],comparison_hash=selection["comparison_hash"],
                development_release=development_release,independent_release=bundle["release"],item=bundle["item"],
                cutoff=bundle["cutoff"],design_hash=digest(bundle["design"]),development_reference=reference,reference_hash=selection["reference_hash"],membership_hash=digest(
                sorted((r["id"],r["role"]) for r in bundle["members"])),compatibility=contract,
                clock="receipt",reference="F0",shadow="E3",primary=["delta_brier","delta_abs_pp"],
                upper_limits=[.005,0],period_rule=["delta_T_upper<0","late_abs_upper<=0"],
                uncertainty="refitted joint stratified delete-one-PSU Bonferroni projection")


def next_decisions(summary, selection=None, independent=None):
    scores=summary["scores"]
    all_=scores["all"]
    if "interaction" in all_:
        comparisons={}
        for k,v in scores.items():
            if k=="all" or k.startswith(("h=","role=")):
                comparisons[k]={m:v["interaction"][m]-v["B"][m] if None not in (v["interaction"][m],v["B"][m])
                                else None for m in ("brier","abs_pp","T")}
        stable=all((comparisons.get(k,{}).get("brier") is not None and comparisons[k]["brier"]<0)
                   for k in ("role=panel_train/h=1","role=panel_dev/h=1","role=panel_train","role=panel_dev"))
        return dict(panel="advance to independent confirmation" if stable else "retain B and T",
                    by_prior_response_and_role=comparisons)
    if independent:
        return dict(scope="independent",adopt=independent["adopt"],individual_superior=independent["individual_superior"],
                    period_stability=independent["period_stability"],reason=independent["reason"])
    if summary.get("reference_reconstruction",{}).get("pair_source") is False:
        return dict(scope="development",reason="strict pair-excluded reference source unavailable")
    if not all(a in all_ for a in ("F0","F1","F2","F3")):
        return {"scope":"shadow or external comparisons only"}
    f0,f1,f2,f3=(all_[k] for k in ("F0","F1","F2","F3"))
    late=scores.get("period=late",{})
    result=[]
    if all(m["brier"] is not None for m in (f0,f1,f2,f3)):
        if f1["abs_pp"]<f0["abs_pp"] and late and late["F1"]["signed_pp"] is not None and late["F1"]["signed_pp"]<min(0,late["F0"]["signed_pp"]):
            result.append("retain F1 as control; examine late information")
        if f2["brier"]<f0["brier"] and f3["brier"]<f0["brier"] and max(f2["abs_pp"],f3["abs_pp"])<=f0["abs_pp"] and abs(f2["T"]-f3["T"])<=1e-6:
            result.append("prefer simpler F2 if selection criteria also pass")
        if selection and selection["candidate"]=="F3" and f3["T"]<min(f1["T"],f2["T"]):
            result.append("freeze F3 for independent registration")
        unsupported=scores.get("residual_available=False",{}).get("F3",{}).get("n_total",0)
        if unsupported or f3["O"]>0 and f3["U"]>0:
            result.append("evaluate late and nonweb calibration supply and allocation")
        modes={}
        for label,values in scores.items():
            if label.startswith("mode=") and values["F3"]["brier"] is not None:
                modes[label]=values["F3"]["brier"]-values["F0"]["brier"]
        if any(d<0 for d in modes.values()) and any(d>=0 for d in modes.values()):
            result.append("test a restricted mode policy with fallback elsewhere")
        effects=summary.get("extension_comparisons",{})
        for comparison,action in (("F3_progress-F3_matched_ess","no progress-kernel gain after matching information"),
                                   ("F3_signed-F3_common","prefer common strength over direction-specific shrinkage")):
            measured=effects.get(comparison,{})
            if measured.get("brier") is not None and measured["brier"]>=0 and measured["T"]>=0:
                result.append(action)
    return dict(actions=result,scope="development" if not independent else "independent")


def select(scored,checks,bundle):
    require(scored["scope"]!="prospective","independent labels cannot select a candidate")
    require(scored["software"]==scientific_version() and scored["source"]==digest(bundle),"selection provenance differs")
    require(checks["stage"]=="attested" and checks["source"]==scored["source"] and
            checks["issue_hash"]==scored["issue_hash"],"candidate checks refer to a different issuance")
    require(bundle["item"]=="contact","other outcomes cannot select the primary contact candidate")
    if bundle.get("native_work"):
        from .verification import historical
        historical(bundle,scored)
    reference=development_reference(bundle)
    require(scored.get("development_reference")==reference and scored.get("reference_hash")==
            (digest(reference) if reference else None),"development reference commitment differs")
    plans=scored["selection_plans"]
    require(checks.get("plans_hash")==digest(plans) and checks.get("reference_hash")==scored.get("reference_hash"),
            "selection inputs differ from closed issuance")
    def evaluate(rule):
        return select_candidate(scored["score_rows"],checks["checks"],candidate_counts(bundle),plans[rule])
    table=evaluate(PERIOD_RULE)
    table.update(legacy=evaluate(LEGACY_RULE),development_reference=reference,reference_hash=scored["reference_hash"])
    ns=bundle.get("identity_namespace",bundle["release"])
    table.update(stage="selected",issue_hash=scored["issue_hash"],score_hash=digest(scored),attestation_hash=digest(checks),software=scored["software"],item=bundle["item"],identity_namespace=ns,development_person_tokens=sorted(
        digest([ns,r["person"]]) for r in bundle["members"]))
    table["release"]=scored["release"]
    table["next"]=next_decisions(scored["report"],table)
    return table
