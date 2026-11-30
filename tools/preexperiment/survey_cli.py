"""Explicit handoffs between the independent sample custodian, issuer and assessment custodian."""
from pathlib import Path

from . import survey_frame as frame
from . import survey_operations as ops
from .contracts import digest, freeze, instant, read, require, thaw
from .prospective import ShadowStudy, utc_now


def add_parser(sub):
    s=sub.add_parser("survey",help="independent contact survey").add_subparsers(dest="action",required=True)
    inputs={"prepare":("manifest","frame","exclusion"),"draw":(),"bind":("models","exclusion"),
            "register":("bundle",),"forward":("bundle","database"),"receive":("bundle","database","receipt"),
            "event":("bundle","database"),"lock":("bundle","database"),"export":("bundle","database"),
            "field-import":("field",),"report":(),"score":("bundle","database","release","answers"),"infer":("bundle","database","lock")}
    for name,paths in inputs.items():
        p=s.add_parser(name)
        p.add_argument("--execute-nonfinal",action="store_true",required=True)
        for k in ("artifact","out",*paths):
            p.add_argument("--"+k,required=True,type=Path)
        p.add_argument("--expected",required=True)
        if name=="register":p.add_argument("--contract",type=Path)
        if name in ("forward","receive","event"):p.add_argument("--person",required=True)
        if name=="event":
            p.add_argument("--kind",choices=sorted(frame.STATES),required=True)
            p.add_argument("--event-id",required=True)
        if name in ("forward","receive","event","draw","register"):p.add_argument("--synthetic-at")
        if name=="report":
            p.add_argument("--field",type=Path)
            p.add_argument("--cutoff",action="append",default=[])


def save(path,payload):
    if path.exists():
        require(not path.is_symlink() and thaw(path)==payload,"conflicting frozen output")
        return digest(payload)
    try:return freeze(path,payload)
    except FileExistsError:
        require(thaw(path)==payload,"conflicting concurrent output")
        return digest(payload)


def clock(args,manifest):
    stamp=getattr(args,"synthetic_at",None)
    require(stamp is None or manifest["evidence_class"]=="synthetic","simulated clock requires synthetic study")
    return (lambda:stamp) if stamp else utc_now


def execute(a):
    from . import workflow
    data=thaw(a.artifact,a.expected)
    name=a.action
    require(not a.out.is_symlink() and a.out.parent.is_dir(),"unsafe output path")
    if name=="prepare":
        result=frame.prepare(read(a.manifest),data,read(a.frame),read(a.exclusion))
    elif name=="draw":
        m=data["manifest"]
        stamp=thaw(a.out)["assigned_at"] if a.out.exists() else clock(a,m)()
        result=frame.draw(data,stamp)
    elif name in ("bind","field-import","report"):
        require(data.get("assigned_at"),"missing pre-fieldwork draw stamp")
        frame.check_draw(data)
        if name=="bind":
            result=frame.bind(data,read(a.models),read(a.exclusion))
        elif name=="field-import":
            result=read(a.field)
            frame.survey_report(data,result,[])
        else:
            field=thaw(a.field) if a.field else dict(study_id=data["manifest"]["study_id"],
                assignment_hash=digest(data),source="allocation only; fieldwork not supplied",events=[])
            result=frame.survey_report(data,field,a.cutoff)
            result["fieldwork_observed"]=a.field is not None
    else:
        b=thaw(a.bundle)
        m=b["survey_manifest"]
        now=clock(a,m)
        if name=="register":
            if not a.out.exists():require(instant(now())<instant(m["fieldwork_opens_at"]),"registration after fieldwork opening")
            result=ops.enrollment(b,data,read(a.contract) if a.contract else None)
        else:
            if name in ("score","infer"):
                ledger=data if name=="score" else thaw(a.lock,data["issue_hash"])
                require(a.database.is_file(),"server ledger unavailable")
                reg=ledger["registration"]
            else:reg=data
            study=ShadowStudy(a.database,b,reg)
            if name in ("forward","receive","event"):
                require(instant(now())>=instant(m["fieldwork_opens_at"]),"fieldwork not yet open")
                ops.authorized(b,"shadow_issuance")
            if name=="forward":result=study.issue(a.person,now)
            elif name=="receive":
                ops.authorized(b,"calibration_receipt")
                rec=read(a.receipt)
                require(rec["id"]==a.person and rec["study_id"]==b["release"] and rec["item"]=="contact"
                        and type(rec["code"]) is int,"receipt identity")
                result=study.receive(a.person,rec["code"],rec["completed_at"],now)
            elif name=="event":result=study.field_event(a.person,a.kind,a.event_id,now)
            elif name=="lock":return study.close(a.out)
            else:
                with study.connect() as db:events=study._events(db)
                if name=="export":
                    result=ops.field_export(b,events)
                    # Export shares the same envelope format as every other stage.
                else:
                    ops.verify_seal(b,ledger,digest(ledger),events)
                    require(reg["candidate"] and reg["reference"]=="F0","registered challenger required")
                    if name=="score":
                        reader=ops.assessment_reader(b,ledger,read(a.release),a.answers)
                        return workflow.score(b,reader,a.artifact,a.expected,a.out)
                    require(data["registration"]==reg and data["issue_hash"]==digest(ledger),"unregistered inference")
                    def lookup(r,purpose):
                        require(purpose=="calibration","invalid replay role")
                        return events[r["id"],"received"]
                    result=workflow.inference(b,lookup,data,reg["candidate"],"joint",reference="F0")
                    result["evidence_class"]=m["evidence_class"]
    return save(a.out,result)
