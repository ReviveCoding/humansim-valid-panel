"""Explicit toy adapter with schema-identical, per-record role stores in a temporary root."""
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from .contracts import Clock, FileAdapter, canonical_fold, digest, freeze, publish, thaw
from .workflow import issue, score


def fixture(root, population="fresh", *, n=16):
    root=Path(root)
    for role in ("calibration","evaluation"):
        (root/role).mkdir(parents=True,exist_ok=True)
    bundle=dict(schema=1,release="synthetic-wave",version="toy-v1",scope="synthetic",item="contact",
                cutoff=18,population=population,members=[],history=[],design=[],roster=[])
    def stamp(day):
        return datetime.fromtimestamp(day*86400,tz=timezone.utc).isoformat()
    def add(prefix,index,role,day,mode):
        i=f"{prefix}-{index}"; fold=canonical_fold(i)
        q=.13+.06*(index%5)
        r=dict(id=i,person=i,role=role,fold=fold,A=q,B=q,mode=mode,age_band=index%5,
               recruitment=1 if role.startswith("panel") else 3,pre_day=0,
               profile_at=stamp(.1),issued_at=stamp(day+.2),completed_at=stamp(day+.6),
               received_at=stamp(day+.7),day=day,end_day=day,model_version="toy-oof",training_until=0,
               state_profile_at=stamp(.1),state_issued_at=stamp(day+.24),state_completed_at=stamp(day+.64))
        if role.startswith("panel"):
            r.update(by_fold_B=[q+.01*k for k in range(5)],by_fold_T=[q]*5,by_fold_A=[q]*5,
                     e1_profile=q+.01,prior_weight=1.+index%3,h=index%2,from_wave=2020,to_wave=2024,
                     levels=[index%3,index%4],previous_levels=[(index+1)%3,index%4],
                     panel_controls={k:q for k in ("A","B","T","C","full","transition","transition_half","limited")})
        if role=="fresh_cal": r["by_fold_A"]=[q]*5
        bundle["members"].append(r)
        sample="panel" if role.startswith("panel") else "fresh"
        bundle["design"].append(dict(id=i,sample=sample,stratum="s",psu=str(index%2)))
        purpose="calibration" if role.endswith("_cal") else "evaluation"
        publish(root/purpose/(digest(["contact",i])+".json"),dict(id=i,role=role,item="contact",
            release=bundle["release"],code=1 if index%4 in (0,1) else 2,weight=1.+index%3))
        return r
    for i in range(6):
        add("pc",i,"panel_cal",i+1,2)
    if population=="fresh":
        for i in range(n):
            add("fc",i,"fresh_cal",i+2,[1,2,4][i%3])
    for i in range(n):
        r=add("eval",i,"fresh_eval" if population=="fresh" else "panel_dev",i+10,
              [1,2,4,0][i%4])
        if i==0: r.update(pre_day=None,profile_at=None)
        bundle["roster"].append({k:r[k] for k in ("id","pre_day","profile_at","state_profile_at","A","mode","age_band")})
    if population=="panel":
        for i in range(55):
            person=f"earlier-{i}" if i>=n else f"eval-{i}"
            bundle["history"].append(dict(person=person,from_wave=2016,to_wave=2020,fold=canonical_fold(person),
                A=.3,h=i%2,y=int(i%5<2),prior_weight=1.,levels=[i%3,i%4],previous_levels=[(i+1)%3,i%4]))
    if population=="fresh":
        from .references import fold_key
        from .protocol import PERIOD
        bundle["study_metadata"]=dict(study_id=bundle["release"],verified_equivalent=True,
            questionnaire=dict(source="synthetic questionnaire",version="1",item_id="V242036",
                item_wording="Did you contact the fixture office in the past year?",recall_period="past year"),
            recruitment=dict(source="synthetic sample plan",version="1",population="toy fresh sample",
                recruitment="toy invitation",calibration_role="separate panel and fresh",evaluation_role="fresh evaluation"),
            weights=dict(source="synthetic weight definition",version="1",evaluation_weight="fixture design weight"),
            operations=dict(source="synthetic field protocol",version="1",profile_availability="before_issue",
                clock="survey completion day proxy",period_rule=PERIOD))
        models={}
        for r in bundle["members"]+bundle["roster"]:
            own=r.get("fold",canonical_fold(r["id"]))
            r["risk_fold"]=own
            inputs={}
            for j in range(5):
                for f in range(5):
                    key=fold_key(own,j,f)
                    models[key]=dict(excluded=list(map(int,key.split(","))),training_until=0,
                        model_version="toy-pair-1",data_version="toy-v1",training_hash=digest(["toy",key]))
                    inputs[key]=[r["A"],r.get("B",r["A"])]
            r["pair_inputs"]=inputs
        bundle["reference_models"]=models
    return bundle


def roundtrip():
    with tempfile.TemporaryDirectory(prefix="g8-synthetic-") as tmp:
        root=Path(tmp); bundle=fixture(root)
        issue_hash=issue(bundle,FileAdapter(root,bundle),Clock(),root/"issued")
        score_hash=score(bundle,FileAdapter(root,bundle,False,True),root/"issued",issue_hash,root/"scored")
        result=thaw(root/"scored",score_hash)
        return dict(scope="synthetic",issued=len(result["score_rows"]),evaluation_reads=result["answer_reads"]["evaluation"],
                    issue_hash=issue_hash,score_hash=score_hash)
