"""G8 pre-experiment and nonfinal workflow. With no arguments, print a data-free plan."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from preexperiment.contracts import (CUTOFF, E6_LEDGER, HISTORICAL, ITEMS, AnswerBank, Clock,
                                    FileAdapter, digest, freeze, read, require, thaw, validate, validate_appointments)

ROOT=Path(__file__).resolve().parents[1]
STAGES=("prepare-contact","prepare-anes","prepare-independent","prepare-external","verify-historical","attest","issue","score","select","infer","delay","allocate","transfer","operations",
        "register","forward","holm","measure","power","field-score","offers","receive","close-forward")


def plan():
    from preexperiment.scoring import LEGACY_RULE, PERIOD_RULE, REFERENCE_COUNTS
    return dict(scope="pre-experiment", item_crosswalk=ITEMS,historical_checks=HISTORICAL,
                recorded_e6_sha256=E6_LEDGER,study_order=["original controls","fresh factorial and kernels",
                "panel transitions","lag and allocation","joint inference","registered prospective comparison"],
                factor_contrasts=["F3-F0","F1-F0","F2-F0","F3-F1","F3-F2","F1-E6","interaction"],
                selection_rule=PERIOD_RULE,historical_split=LEGACY_RULE,candidate_input_counts=REFERENCE_COUNTS,
                reference_date_cut=CUTOFF, paired_allocation_seeds=list(range(20261121,20261153)),
                clocks={"day_lags":[0,1,7,30],"hour_lags":[0,6,24]},
                benchmark=dict(roster=3065,cal=298,targets=1931,folds=5,cold_pairs=5,warm_pairs=10),
                waiting=["independent survey roster and actual receipt/issue times","randomized cost and attempt log",
                         "joint final custodian","missing design metadata for extra roster PSUs"],
                commands=[*STAGES,"survey"])


def preflight():
    pins=dict(line.split("==") for line in (ROOT/"release/G8_HumanSim/requirements.txt").read_text().splitlines() if line)
    versions={}
    for k in pins:
        try: versions[k]=importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError: versions[k]=None
    return dict(python=sys.version.split()[0],packages=versions,pinned=sys.version_info[:3]==(3,12,14) and
                pins==versions,threads={k:os.getenv(k) for k in
                ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")})


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage")
    from preexperiment.survey_cli import add_parser
    add_parser(sub)
    for name in ("plan","preflight","synthetic","verify-synthetic"): sub.add_parser(name)
    for name in STAGES:
        c=sub.add_parser(name)
        c.add_argument("--execute-nonfinal",action="store_true",help="explicitly enable nonfinal or operational file I/O")
        c.add_argument("--out",type=Path,required=True,help="new immutable JSON output path")
        if name=="prepare-contact":
            c.add_argument("--bundle",type=Path,required=True)
            c.add_argument("--expected",required=True)
            c.add_argument("--codebook",type=Path,required=True)
            c.add_argument("--contract",type=Path,required=True)
        elif name=="prepare-anes":
            c.add_argument("--work",type=Path,required=True)
            c.add_argument("--e6-ledger",type=Path)
            c.add_argument("--item",choices=ITEMS,default="contact")
            c.add_argument("--population",choices=("fresh","panel"),default="fresh")
            c.add_argument("--codebook",type=Path,help="wave crosswalks and optional verified outcome questionnaire entry")
            c.add_argument("--risk-cache",type=Path)
        elif name=="prepare-external":
            c.add_argument("--work",type=Path,required=True)
            c.add_argument("--external-dir",type=Path,required=True)
            c.add_argument("--dataset",choices=("joint2020","gss2024"),required=True)
            c.add_argument("--item",choices=ITEMS,required=True)
        elif name=="measure":
            c.add_argument("--resource-clearance",type=Path,required=True)
        elif name in ("prepare-independent","transfer","operations","holm","offers"):
            c.add_argument("--contract",type=Path,required=True)
        else:
            c.add_argument("--bundle",type=Path,required=True)
            c.add_argument("--answers",type=Path,help="normalized per-record answer directory")
        if name in ("issue","delay"):
            c.add_argument("--clock",choices=("day","receipt","interview","state_time","intersection"),default="day")
        if name=="issue":
            c.add_argument("--lag-days",type=float,default=0.)
        if name in ("verify-historical","attest","score","select","infer","power","register","forward","field-score","receive","close-forward"):
            c.add_argument("--artifact",type=Path,required=True)
            c.add_argument("--expected",required=True,help="previous command's commitment (64 hex)")
        if name in ("forward","receive","close-forward"): c.add_argument("--database",type=Path,required=True)
        if name in ("forward","receive"): c.add_argument("--person",required=True)
        if name=="receive": c.add_argument("--receipt",type=Path,required=True)
        if name=="select": c.add_argument("--checks",type=Path,required=True)
        if name in ("register","power"): c.add_argument("--contract",type=Path,required=True)
        if name=="score":
            c.add_argument("--parent-score",type=Path,help="reuse the verified parent assessment contributions")
        if name=="attest":
            c.add_argument("--parent-issue",type=Path)
            c.add_argument("--parent-attestation",type=Path)
        if name=="infer":
            c.add_argument("--contact-family",type=Path,help="verified component and joint family checkpoint directory")
            c.add_argument("--checks",type=Path,help="attested contact issuance")
            c.add_argument("--issued",type=Path,help="locked contact issuance")
            c.add_argument("--arm",default="F3")
            c.add_argument("--reference")
            c.add_argument("--scope",choices=("joint","fixed_roster","fixed_ledger"),default="joint")
            c.add_argument("--domain",type=json.loads)
        if name=="allocate":
            c.add_argument("--seed",type=int)
            c.add_argument("--all-seeds",action="store_true")
    return p


def live_adapter(bundle,args,purposes):
    require(not (bundle.get("native_work") or bundle.get("external_directory")) or bundle["scope"]=="retrospective",
            "native archive loaders require an explicit retrospective release")
    if bundle.get("external_directory"):
        from preexperiment.external import ExternalAnswers
        return ExternalAnswers(bundle,purposes)
    if bundle.get("native_work"):
        from preexperiment.anes import NativeAnswers
        return NativeAnswers(bundle,purposes)
    require(args.answers is not None,"supply per-record nonfinal answer store")
    return FileAdapter(args.answers,bundle,"calibration" in purposes,"evaluation" in purposes)


def execute(args,adapter_factory=live_adapter):
    from preexperiment import fieldwork, inference, workflow
    s=args.stage
    require(args.execute_nonfinal,"explicit nonfinal execution required")
    require(args.out.parent.is_dir() and (s=="close-forward" or not args.out.exists()) and not args.out.is_symlink(),"new output file required")
    if s=="prepare-contact":
        from preexperiment.contact_policy import prepare
        result=prepare(thaw(args.bundle,args.expected),read(args.codebook),args.expected,read(args.contract))
    elif s=="prepare-anes":
        from preexperiment.anes import prepare
        result=prepare(args.work,args.e6_ledger,args.item,args.population,args.risk_cache,
                       read(args.codebook) if args.codebook else None)
    elif s=="prepare-independent":
        result=read(args.contract)
        validate_appointments(result)
    elif s=="prepare-external":
        from preexperiment.external import prepare
        result=prepare(args.work,args.external_dir,args.dataset,args.item)
    elif s=="offers":
        config=read(args.contract)
        result=fieldwork.randomized_offers(**config)
    elif s=="operations":
        config=read(args.contract)
        result=fieldwork.operations(config["events"],config.get("cost_budget"))
    elif s=="transfer":
        cfg=read(args.contract)
        result={k:fieldwork.compatibility(cfg["reference"],v) for k,v in cfg["studies"].items()}
    elif s=="holm":
        cfg=read(args.contract)
        require(set(cfg["family"])==set(cfg["pvalues"]),"missing or additional confirmatory comparison")
        result=dict(family=cfg["family"],adjusted_p=inference.holm(cfg["pvalues"]))
    elif s=="measure":
        from preexperiment.benchmark import benchmark
        require(read(args.resource_clearance).get("performance_experiments_allowed") is True,"resource restriction active")
        result=benchmark()
    else:
        def reader(purposes):
            adapter=None
            def lookup(row,purpose):
                nonlocal adapter
                if adapter is None:
                    adapter=adapter_factory(bundle,args,purposes)
                return adapter(row,purpose)
            return lookup
        bundle=thaw(args.bundle)
        validate(bundle)
        require(not bundle.get("survey_assignment"),"use the survey CLI for assigned frames")
        if bundle["scope"]=="prospective":
            require(s in ("score","infer","register","forward","receive","close-forward"),
                    "prospective data require the registered shadow workflow")
        if s=="delay" and args.clock=="receipt" and not any(r.get("received_at") for r in bundle["members"]):
            return freeze(args.out,dict(stage="delay",status="waiting_for_input",required="actual receipt timestamps",
                                        source=digest(bundle)))
        if s in ("allocate","delay","attest","select","power"):
            require(bundle["population"]=="fresh","stage requires fresh recruitment")
        if s in ("verify-historical","attest","score","select","infer","register","forward","power","field-score","receive","close-forward"):
            artifact=thaw(args.artifact,args.expected)
        if s in ("forward","receive","close-forward"):
            from preexperiment.prospective import ShadowStudy
            study=ShadowStudy(args.database,bundle,artifact)
            if s=="close-forward":return study.close(args.out)
            if s=="forward":return freeze(args.out,study.issue(args.person))
            require(args.person in study.members and study.members[args.person]["role"].endswith("_cal"),
                    "unregistered calibration receipt")
            receipt=read(args.receipt)
            require(receipt["id"]==args.person and receipt["item"]==bundle["item"],"receipt identity")
            return freeze(args.out,study.receive(args.person,receipt["code"],receipt["completed_at"]))
        if s=="issue":
            require(bundle["scope"]!="prospective","use the registered shadow issuer for actual issuance")
            adapter=reader({"calibration"})
            return workflow.issue(bundle,adapter,Clock(args.clock,args.lag_days),args.out)
        if s=="score":
            require(artifact["stage"]=="issued" and artifact["source"]==digest(bundle),"issuance did not match bundle")
            adapter=reader({"evaluation"})
            if args.parent_score:
                from preexperiment.contact_attestation import parent_evaluation
                require(bundle.get("policy_parent") and bundle["scope"]=="retrospective","parent evaluation requires a linked development release")
                adapter=parent_evaluation(bundle,args.parent_score)
            return workflow.score(bundle,adapter,args.artifact,args.expected,args.out)
        if s in ("select","infer","power"):
            require(artifact["stage"]=="scored" and artifact["source"]==digest(bundle),"wrong assessment")
        if s=="verify-historical":
            from preexperiment.verification import historical
            result=historical(bundle,artifact)
        elif s=="attest":
            from preexperiment.verification import attest
            if args.parent_issue or args.parent_attestation:
                from preexperiment.contact_attestation import attest as contact_attest
                require(args.parent_issue and args.parent_attestation and bundle.get("policy_parent"),"missing parent evidence")
                prov=bundle["policy_parent"]
                result=contact_attest(bundle,artifact,reader({"calibration"}),thaw(args.parent_issue,prov["issue_hash"]),
                                      thaw(args.parent_attestation,prov["attestation_hash"]))
            else:
                result=attest(bundle,artifact,reader({"calibration"}))
        elif s=="field-score":
            require(artifact.get("source")==digest(bundle),"field source mismatch")
            if artifact.get("status")=="waiting_for_input":return freeze(args.out,artifact)
            bank=AnswerBank(bundle,reader({"evaluation"}))
            result=fieldwork.field_score(bundle,bank,artifact)
        elif s=="infer":
            def no_read(*_):
                raise ValueError("fixed-ledger inference must not open original calibrator records")
            infer_reader=no_read if args.scope=="fixed_ledger" else reader({"calibration"})
            if args.contact_family:
                from preexperiment.contact_inference import family
                require(args.scope=="joint" and not args.domain and args.checks and args.issued,"joint family needs issue and attestation")
                result=family(bundle,artifact,thaw(args.issued,artifact["issue_hash"]),thaw(args.checks),
                              infer_reader,args.contact_family)
            else:
                result=workflow.inference(bundle,infer_reader,artifact,args.arm,args.scope,args.domain,args.reference)
        elif s=="select":result=workflow.select(artifact,thaw(args.checks),bundle)
        elif s=="register":result=workflow.registration(artifact,bundle,read(args.contract),artifact["release"])
        elif s=="delay":
            bank=AnswerBank(bundle,reader({"calibration"}))
            result=fieldwork.delays(bundle,bank,args.clock)
            result.update(stage="delay",source=digest(bundle))
            result["receipt_diagnostics"]=fieldwork.receipt_diagnostics(bundle["members"])
        elif s=="allocate":
            bank=AnswerBank(bundle,reader({"calibration"}))
            require((args.seed is not None)!=args.all_seeds,"choose one seed or all paired seeds")
            seeds=plan()["paired_allocation_seeds"] if args.all_seeds else [args.seed]
            result=dict(stage="allocate",source=digest(bundle),seeds={str(seed):fieldwork.allocation_replay(bundle,bank,seed) for seed in seeds})
        elif s=="power":
            from preexperiment.study_power import simulate
            result=simulate(bundle,reader({"calibration"}),artifact,read(args.contract))
    return freeze(args.out,result)


def main(argv=None):
    args=parser().parse_args(argv)
    if args.stage in (None,"plan"): value=plan()
    elif args.stage=="preflight":
        value=preflight()
    elif args.stage=="verify-synthetic":
        sys.path.insert(0,str(ROOT/"tests"))
        from run_future_synthetic import run
        return 0 if run() else 1
    elif args.stage=="survey":
        from preexperiment.survey_cli import execute as survey_execute
        value={"sha256":survey_execute(args),"out":str(args.out)}
    elif args.stage=="synthetic":
        from preexperiment.synthetic import roundtrip
        value=roundtrip()
    else:
        require(args.execute_nonfinal,"explicit nonfinal execution required")
        value={"sha256":execute(args),"out":str(args.out)}
    print(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
    return 1 if args.stage=="preflight" and not value["pinned"] else 0


if __name__=="__main__":
    sys.exit(main())
