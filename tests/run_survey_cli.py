"""Run the actual bash CLI with isolated, reproducible synthetic files. No external input."""
import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from preexperiment import contracts as c, protocol, synthetic
from preexperiment.references import fold_key
from test_survey_frame import inputs, stamp


def run(root,resume=False):
    root.mkdir(mode=0o700,parents=False,exist_ok=resume)
    commands=root/"commands.jsonl"
    def file(name):return root/name
    def put(name,value):
        if resume and file(name).exists():
            assert c.read(file(name))==value
        else:c.publish(file(name),value)
        return file(name)
    def cli(stage,out,*args,survey=True):
        argv=["bash","tools/g8.sh","future",*(["survey"] if survey else []),stage,"--execute-nonfinal",
              "--out",str(file(out)),*map(str,args)]
        if resume and file(out).exists() and commands.exists():
            prior=[json.loads(line) for line in commands.read_text().splitlines()]
            for entry in prior:
                if entry["argv"]==argv and entry["exit"]==0:
                    return c.thaw(file(out),json.loads(entry["stdout"])["sha256"])
        proc=subprocess.run(argv,cwd=ROOT,text=True,capture_output=True)
        with commands.open("a") as log:log.write(json.dumps(dict(argv=argv,exit=proc.returncode,stderr=proc.stderr[-1600:],
            stdout=proc.stdout.strip()))+"\n")
        if proc.returncode:raise RuntimeError(proc.stderr)
        result=json.loads(proc.stdout)["sha256"]
        return c.thaw(file(out),result)
    def source(name):return ["--artifact",file(name),"--expected",c.read(file(name))["sha256"]]
    m,_,rows,_=inputs()
    if not resume or not file("dev.json").exists():
        dev=synthetic.fixture(file("development"))
        dev["identity_namespace"]="toy"
        dev["study_metadata"]=dict(copy.deepcopy(m["metadata"]),study_id=dev["release"])
        dev["study_metadata"]["operations"]["clock"]="survey completion day proxy"
        for r in dev["members"]:
            r["mode"]=1
            if r["role"]=="fresh_cal":r.update(day=2,end_day=2)
            purpose="calibration" if r["role"].endswith("_cal") else "evaluation"
            path=file("development")/purpose/(c.digest(["contact",r["id"]])+".json")
            path.write_text(json.dumps(dict(c.read(path),code=2)))
        c.freeze(file("dev.json"),dev)
    base=["--bundle",file("dev.json"),"--answers",file("development")]
    cli("issue","dev-issue.json",*base,survey=False)
    cli("attest","dev-attest.json",*base,*source("dev-issue.json"),survey=False)
    cli("score","dev-score.json",*base,*source("dev-issue.json"),survey=False)
    selection=cli("select","selection.json",*base,*source("dev-score.json"),"--checks",file("dev-attest.json"),survey=False)
    assert selection["candidate"]=="F2"
    dev=c.thaw(file("dev.json"))
    m,_,rows,exclusion=inputs(selection)
    for n,v in (("manifest.json",m),("frame.json",rows),("exclusion.json",exclusion)):put(n,v)
    cli("prepare","prepared.json",*source("selection.json"),"--manifest",file("manifest.json"),"--frame",file("frame.json"),
        "--exclusion",file("exclusion.json"))
    draw=cli("draw","draw.json",*source("prepared.json"),"--synthetic-at",stamp(5))
    cli("draw","draw.json",*source("prepared.json"),"--synthetic-at",stamp(24))
    before=cli("report","pre-field.json",*source("draw.json"))
    assert not before["fieldwork_observed"] and before["all"]["groups"]["assigned"]["n"]==7
    profiles={}
    for r in rows:
        f=c.canonical_fold(r["person"])
        profiles[r["id"]]=dict(A=r["risk"],B=r["risk"],by_fold_A=[r["risk"]]*5,training_until=1,model_version="toy",
                 pair_inputs={fold_key(f,j,k):[r["risk"]]*2 for j in range(5) for k in range(5)})
    models=dict(study_id=m["study_id"],assignment_hash=c.digest(draw),profiles=profiles,reference_models=dev["reference_models"],version="toy")
    from preexperiment.contact_policy import rules
    models["contact_policy"]=rules()
    bundle=cli("bind","bundle.json",*source("draw.json"),"--models",put("models.json",models),"--exclusion",file("exclusion.json"))
    declaration=dict(reference_hash=selection["reference_hash"],observed=protocol.study_fields(m["metadata"],m["study_id"]))
    put("declaration.json",declaration)
    regargs=["--bundle",file("bundle.json"),*source("selection.json"),"--contract",file("declaration.json"),"--synthetic-at",stamp(5)]
    cli("register","registration.json",*regargs)
    cli("register","registration.json",*regargs)
    cal=[r for r in draw["rows"] if r["role"]=="fresh_cal"]
    ev=[r for r in draw["rows"] if r["role"]=="fresh_eval"]
    answered=ev[:4]+ev[6:10]
    issued=answered+[ev[10]]
    records={}
    for i,r in enumerate(issued):
        record=dict(id=r["id"],role="fresh_eval",item="contact",release=m["study_id"],code=1 if i%3==0 else 2,
                    completed_at=stamp(27),received_at=stamp(28))
        records[r["id"]]=record
    outdir=file("assessment")
    outdir.mkdir(exist_ok=resume)
    def write_answers(flip):
        for i,v in records.items():
            rec=dict(v,code=3-v["code"] if flip else v["code"])
            (outdir/(c.digest(["contact",i])+".json")).write_text(json.dumps(rec))
    def issue_stream(label):
        common=["--bundle",file("bundle.json"),"--database",file(label+".db"),*source("registration.json")]
        def step(action,suffix,row,when,*extra):
            return cli(action,label+"-"+suffix+".json",*common,"--person",row["id"],"--synthetic-at",when,*extra)
        for i,r in enumerate(cal[:2]):
            step("event","invite"+str(i),r,stamp(6+i),"--kind","invited","--event-id","invite")
            step("event","attempt"+str(i),r,stamp(6+i),"--kind","attempt","--event-id","1")
            step("forward","cal"+str(i),r,stamp(7))
        def receive(i,at):
            rec=file(f"receipt-{i}.json")
            if not rec.exists():put(rec.name,dict(id=cal[i]["id"],study_id=m["study_id"],item="contact",code=1,completed_at=stamp(8)))
            step("receive","receipt"+str(i),cal[i],at,"--receipt",rec)
        receive(0,stamp(9))
        step("forward","ev0",answered[0],stamp(9))
        step("forward","ev1",answered[1],stamp(10))
        receive(1,stamp(11))
        step("event","withdraw",cal[1],stamp(12),"--kind","withdrawn","--event-id","withdraw")
        step("event","refused",cal[-1],stamp(12),"--kind","refused","--event-id","refused")
        for i,r in enumerate(issued[2:],2):
            step("forward","ev"+str(i),r,stamp(13 if i%2 else 24) if i==2 else stamp(24+i,1))
        lock=cli("lock",label+"-lock.json",*common)
        cli("lock",label+"-lock.json",*common)
        assert lock["rows"] and lock["timing_attestation"]["evaluation_reads"]==0
        assert c.thaw(file(label+"-ev0.json"))["row"]["ref_n"]==0
        assert c.thaw(file(label+"-ev1.json"))["row"]["ref_n"]==1
        cli("export",label+"-field.json",*common)
        return lock
    write_answers(False)
    lock=issue_stream("one")
    # Change the assessment store before running a second, independent server journal.
    write_answers(True)
    lock2=issue_stream("two")
    assert c.digest(lock)==c.digest(lock2)
    rep=cli("report","report.json",*source("draw.json"),"--field",file("one-field.json"),
            "--cutoff",stamp(9),"--cutoff",stamp(10),"--cutoff",stamp(11),"--cutoff",stamp(12))
    g=rep["all"]
    assert [g["groups"][k]["n"] for k in ("frame","assigned","respondents","evaluation")]==[20,7,1,13]
    assert list(g["by_cutoff"].values()).count(0)==1 and g["by_cutoff"][stamp(12)]==1
    write_answers(False)
    cases={r["id"]:{"status":"unissued"} for r in ev}
    for r in answered:
        i=r["id"]
        rec=records[i]
        rec.update(completed_at=stamp(40),received_at=stamp(41))
        cases[i]=dict(status="responded",record_hash=c.digest(rec))
    write_answers(False)
    cases[issued[-1]["id"]]={"status":"nonresponse"}
    release=put("release.json",dict(study_id=m["study_id"],role="evaluation_custodian",authority_reference="synthetic",
                                    lock_hash=c.digest(lock),cases=cases))
    common=["--bundle",file("bundle.json"),"--database",file("one.db")]
    scored=cli("score","scored.json",*source("one-lock.json"),*common,"--release",release,"--answers",outdir)
    result=cli("infer","inference.json",*source("scored.json"),*common,"--lock",file("one-lock.json"))
    ci=result["intervals"]
    assert ci["df"]==4 and sum(ci["psu_repeats"].values())==6
    raw={r["id"]:r for r in rows}
    den=da=db=dc=0.
    for r in lock["rows"]:
        i=r["id"]
        if cases[i]["status"]!="responded":continue
        w=1/(raw[i]["sampling_probability"]*(.6 if raw[i]["mode"]==1 else .7))
        y=int(records[i]["code"]==1)
        a,b=r["pred"]["F2"],r["pred"]["F0"]
        den+=w
        da+=w*((a-y)**2-(b-y)**2)
        db+=w*(a-y)
        dc+=w*(b-y)
    stats=scored["report"]["scores"]["all"]["F2"]
    assert [stats["n_total"],stats["n_used"]]==[13,8]
    assert math.isclose(da/den,ci["point"][0],abs_tol=1e-12)
    assert math.isclose(100*(abs(db)-abs(dc))/den,abs(ci["point"][1]+ci["point"][2])-abs(ci["point"][1]),abs_tol=1e-12)
    assert abs(da)>1e-8 and math.isclose(stats["weight_sum"],den,rel_tol=1e-14)
    # Analytic F2 update for this fixture: one mature mode-1 calibrator, positive response,
    # no panel offset, one unit of Kish mass. Deleting its PSU removes the update.
    cal0=raw[cal[0]["id"]]
    q=cal0["risk"]
    shrunk=(20*q+1)/21
    odds=(shrunk/(1-shrunk))/(q/(1-q))
    def hand_delta(stratum,deleted):
        mass=total=0.
        for r in lock["rows"]:
            i=r["id"]
            if cases[i]["status"]!="responded":continue
            member=raw[i]
            factor=1 if member["stratum"]!=stratum else 0 if member["psu"]==deleted else 1.5
            w=factor/(member["sampling_probability"]*(.6 if member["mode"]==1 else .7))
            p=member["risk"]
            use=(member["mode"]==1 and c.instant(lock["actual_clocks"][i]["as_of_at"])>c.instant(stamp(9))
                 and (cal0["stratum"],cal0["psu"])!=(stratum,deleted))
            candidate=p*odds/(1-p+p*odds) if use else p
            y=int(records[i]["code"]==1)
            total+=w*((candidate-y)**2-(p-y)**2)
            mass+=w
        return total/mass
    variance=0.
    for stratum in ("s0","s1"):
        values=[hand_delta(stratum,psu) for psu in ("p0","p1","p2")]
        mean=sum(values)/3
        variance+=(2/3)*sum((v-mean)**2 for v in values)
    assert math.isclose(hand_delta(None,None),da/den,abs_tol=1e-12)
    assert math.isclose(variance,ci["covariance"][0][0],abs_tol=1e-12)
    assert math.isclose(ci["brier95"][1],da/den+2.7764451051977987*math.sqrt(variance),abs_tol=1e-10)
    summary=dict(scope="synthetic",seed=m["seed"],issue_invariance=c.digest(lock),flow=stats,paired_weight=den,
                 independent_delta_brier=da/den,independent_delta_abs_pp=100*(abs(db)-abs(dc))/den,
                 independent_delta_brier_variance=variance,brier95=ci["brier95"],df=ci["df"],psu_repeats=ci["psu_repeats"],receipt_cutoff=g["by_cutoff"],
                 groups={k:v["n"] for k,v in g["groups"].items()},decision=result["decision"])
    put("verified.json",summary)
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("new_synthetic_directory",type=Path)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    run(args.new_synthetic_directory.resolve(),args.resume)
