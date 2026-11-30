"""Audit counterexamples. All input documents, forecasts, answers and receipts are synthetic."""
import copy
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_future import Fixture
from preexperiment import contracts as c, forecast, protocol, references, residual, scoring, workflow


class AuditTests(Fixture):
    def compare(self, rows, rule=scoring.PERIOD_RULE, cutoff=6, evidence=None):
        checks={arm:dict(reproduced=True,asof_verified=True) for arm in workflow.REFERENCE_COUNTS}
        checks.update(evidence or {})
        plan=scoring.block_plan(rows,cutoff,c.forecast_commitment(rows),rule)
        return scoring.select_candidate(rows,checks,workflow.REFERENCE_COUNTS,plan)

    def constant(self):
        return [dict(id=str(i),day=i,fold=0,item="contact",role="fresh_eval",mode=2,
                     period="early" if i<6 else "late",pred=dict.fromkeys(workflow.REFERENCE_COUNTS,.2),
                     y=0,w=1.) for i in range(18)]

    def test_two_period_blocks_are_bound_before_outcomes(self):
        rows=self.constant()
        for r in rows:r["pred"]["F3"]=.99 if r["day"]<6 else .10
        legacy=self.compare(rows,scoring.LEGACY_RULE)
        self.assertEqual((legacy["candidate"],legacy["estimable_periods"]),("F3",["late"]))
        chosen=self.compare(rows)
        self.assertEqual((chosen["candidate"],chosen["plan"]["warmup"]),("F0",[0,1]))
        self.assertEqual(chosen["blocks"],[[2,3],[4,5],list(range(6,12)),list(range(12,18))])
        self.assertAlmostEqual(chosen["descriptive_scores"]["F3"]["brier"],.3333666666666667)
        self.assertAlmostEqual(chosen["descriptive_scores"]["F0"]["brier"],.04)
        self.assertAlmostEqual(chosen["table"]["F3"]["total"]["brier"],.252525)
        self.assertEqual(chosen["selection_coverage"]["early"]["weight_share"],.25)
        self.assertEqual(self.compare([dict(r,y=1,w=3) for r in reversed(rows)])["plan_hash"],chosen["plan_hash"])
        self.assertEqual(self.compare(rows,cutoff=7)["blocks"][:2],[[2,3,4],[5,6]])
        self.assertEqual(self.compare(rows[6:])["decision"],"defer")
        missing=[dict(r,y=None) if r["day"] in (2,3) else r for r in rows]
        self.assertEqual(self.compare(missing)["decision"],"defer")
        rows[3]["pred"]["F3_common"]=None
        self.assertFalse(self.compare(rows)["table"]["F3_common"]["eligible"])
        # Multiple people on one day, odd early and late blocks, unequal weights.
        rows[0]["day"]=1; rows[-1]["day"]=16
        rows[4]["w"]=9.
        changed=self.compare(rows)
        self.assertEqual(changed["blocks"],[[2,3],[4,5],list(range(6,12)),list(range(12,17))])
        self.assertAlmostEqual(changed["selection_coverage"]["early"]["weight_share"],12/24)

    def test_common_candidate_gate_priority_and_attestation(self):
        rows=self.constant()
        self.assertEqual(self.compare(rows)["candidate"],"F0")
        for r in rows:r["pred"]["F3_common"]=.1
        chosen=self.compare(rows)
        self.assertEqual(chosen["candidate"],"F3_common")
        for arm,stats in chosen["table"].items():
            self.assertAlmostEqual(stats["total"]["brier"],.01 if arm=="F3_common" else .04)
        self.assertEqual(self.compare(rows,evidence={"F3_common":dict(reproduced=True,asof_verified=False)})["candidate"],"F0")
        for r in rows:r["pred"]["F3_signed"]=.1
        self.assertEqual(self.compare(rows)["candidate"],"F3_common")

    def test_pair_only_changes_exposed_target_and_receipt_clock(self):
        b=self.bundle
        cal=next(r for r in b["members"] if r["id"]=="fc-1")
        targets=[r for r in b["members"] if r["role"]=="fresh_eval" and r["mode"]==2]
        left=next(r for r in targets if r["fold"]!=cal["fold"])
        right=next(r for r in targets if r["fold"]!=left["fold"])
        chosen=[left,right,cal]
        b["members"]=[r for r in b["members"] if r in chosen or r["role"]=="panel_cal"]
        def readings(clock):
            return {r["id"]:r for r in self.issue(b,clock=clock,extensions=False)}
        key=references.fold_key(cal["fold"],left["fold"])
        for clock in (c.Clock(),c.Clock("receipt")):
            original=readings(clock)
            values=cal["pair_inputs"][key]
            cal["pair_inputs"][key]=[.8,.8]
            changed=readings(clock)
            cal["pair_inputs"][key]=values
            a,d=original[left["id"]],changed[left["id"]]
            self.assertNotEqual(a["reference_commit"],d["reference_commit"])
            self.assertEqual((a["ref_n"],d["ref_n"]),(1,1))
            for arm in ("F2","F3"):
                self.assertNotEqual(a["pred"][arm],d["pred"][arm])
            for arm in ("F0","F1","F2_single_issue","F3_single_issue"):
                self.assertEqual(a["pred"][arm],d["pred"][arm])
            self.assertEqual(original[right["id"]],changed[right["id"]])
            pairs=original[cal["id"]]["pair_issues"]
            self.assertIn(str(cal["fold"]),pairs[str(cal["fold"])]["models"])
            for base in ("F0","F1"):
                self.assertNotEqual(pairs[str(left["fold"])][base],changed[cal["id"]]["pair_issues"][str(left["fold"])][base])
        for when in (left["issued_at"],"1971-01-01T00:00:00Z"):
            cal["received_at"]=when
            self.assertEqual(readings(c.Clock("receipt"))[left["id"]]["ref_n"],0)
        del cal["pair_inputs"][key]
        unavailable=readings(c.Clock())[left["id"]]
        self.assertEqual(unavailable["reference_exclusions"],{"missing_pair_input":1})
        self.assertEqual(unavailable["pred"]["F2"],unavailable["pred"]["F0"])

    def test_model_lineage_and_prior_panel_inputs_are_pair_specific(self):
        b=self.bundle
        # Reconstruct at this calibrator's issue with a panel answer already available.
        j=next(r for r in b["members"] if r["id"]=="fc-4")
        pc=next(r for r in b["members"] if r["id"]=="pc-0")
        panel=[dict(pc,y=1,arrival=pc["end_day"],mass=1.)]
        roster=[(r,1.) for r in b["roster"] if c.Clock().known(r,j["day"])]
        f=next(f for f in range(5) if f not in (j["fold"],pc["fold"]))
        key=references.fold_key(f,j["fold"],pc["fold"])
        def issue():
            return references.reconstruct(b,j,f,j["day"],2,panel,roster)
        initial=issue()
        panel[0]["pair_inputs"][key]=[.9,.9]
        changed=issue()
        for field in ("F0","F1","calibration_hash"):
            self.assertNotEqual(initial[field],changed[field])
        b["reference_models"][key]["model_version"]="new-fit-version"
        updated=issue()
        self.assertNotEqual(changed["model_hash"],updated["model_hash"])
        self.assertEqual(changed["F0"],updated["F0"])
        b["reference_models"][key]["training_until"]=j["day"]
        self.assertEqual(issue(),{"unavailable":"pair_training_cutoff"})

    def test_two_fold_historical_fit_and_inner_calibration_are_isolated(self):
        folds=np.repeat(np.arange(5),4)
        codes=np.tile([1,2,2,1],5)
        features=np.arange(20,dtype=float).reshape(-1,1)
        source=dict(person=np.arange(20),codes=codes,history=np.tile([0.,1.],10),weight=np.ones(20),x=features)
        trained=[]
        def fit(x,y,w,model,k):
            trained.append(set(folds[x[:,0].astype(int)]))
            return float(np.average(y==1,weights=w))
        model=SimpleNamespace(fit_one=fit,predict=lambda m,x:np.full((len(x),2),m))
        adj=SimpleNamespace(fit_adjustments=lambda raw,h,y,w:np.average(raw+y,weights=w)/2,
                            predict_adjustments=lambda raw,h,m:{"A":(raw+m)/2,"B":(raw+m)/2})
        def calculate(exc):
            row={}
            specs=references.fit_inputs(source,folds,np.arange(20),[(row,0,[1.],np.nan,[exc])],model,adj,"data","model")
            self.assertTrue(all(not s.intersection(exc) for s in trained))
            trained.clear()
            return row["pair_inputs"],specs
        first=calculate((0,1))
        codes[folds<2]=2
        self.assertEqual(first,calculate((0,1)))
        self.assertEqual(first[1]["0,1"]["excluded"],[0,1])
        self.assertEqual(calculate((0,0))[1]["0"]["excluded"],[0])
        codes[folds==2]=2
        self.assertNotEqual(first,calculate((0,1)))

    def test_direction_counts_actual_issued_movement_and_legacy(self):
        rows=[]
        for raw,scale,q,emit in ((-.0277363795,0,.3,True),(-.2,.5,.3,True),
                                 (.2,1,.3,True),(.2,1,1.,True),(-.2,1,0.,True),(.2,.5,.3,False)):
            trace=forecast.movement(q,dict(delta=raw,reason="ok"),scale,emit)
            p=trace["issued_probability"]
            self.assertEqual(p,residual.shift(q,raw*scale) if emit else None)
            self.assertEqual(trace["raw_delta"],raw)
            preds={k:p for k in ("F2","F3","F3_common","F3_signed","F3_progress","F3_progress_signed")}
            row=dict(id=str(len(rows)),day=1,fold=0,role="fresh_eval",period="early",mode=2,w=1.,y=0,
                     pred=dict(preds,F0=q if emit else None,F1=q if emit else None),
                     adjustment={k:dict(trace,n=0,ess=0.,events=0) for k in preds})
            rows.append(row)
        first=scoring.report(rows[:1])["direction"]["F3_common"]
        self.assertEqual((first["down"],first["unchanged"],first["mean_applied_delta"]),(0,1,0.))
        report=scoring.report(rows)
        for stats in report["direction"].values():
            self.assertEqual((stats["up"],stats["down"],stats["unchanged"],stats["unissued"]),(1,1,3,1))
            self.assertEqual(stats["issued"],stats["up"]+stats["down"]+stats["unchanged"])
            self.assertAlmostEqual(stats["mean_applied_delta"],.02)
            self.assertEqual(stats["unchanged_reasons"],{"zero_strength":1,"target_boundary":2})
        legacy=copy.deepcopy(rows)
        for r in legacy:
            for a in r["adjustment"].values():
                a.update(delta=a["raw_delta"],lambdas=[a["applied_lambda"]]*2,reason="ok")
                for k in ("raw_delta","applied_delta","applied_lambda","issued_probability","base_probability"):del a[k]
        old=scoring.report(legacy)
        for arm in report["direction"]:
            self.assertEqual(old["scores"]["all"][arm]["brier"],report["scores"]["all"][arm]["brier"])
            self.assertEqual(old["direction"][arm]["down"],1)
        unidentified=dict(legacy[0],pred={"F3_common":.2})
        self.assertEqual(scoring.direction_summary([unidentified],"F3_common")["unknown_direction"],1)

    def command(self,stage,*extra,out,bundle="development"):
        argv=[stage,"--execute-nonfinal","--bundle",str(self.file(bundle)),"--out",str(self.file(out))]
        return self.call(argv+list(map(str,extra)))

    def develop(self,b):
        c.freeze(self.file("development"),b)
        ih=self.command("issue",out="issued")
        locked=("--artifact",self.file("issued"),"--expected",ih)
        self.command("attest",*locked,out="attested")
        sh=self.command("score",*locked,out="scored")
        selection=self.command("select","--artifact",self.file("scored"),"--expected",sh,
                               "--checks",self.file("attested"),out="selection")
        return c.thaw(self.file("selection"),selection)

    def appointments(self,b):
        new=copy.deepcopy(b)
        new.update(scope="prospective",period_anchor_day=0,cutoff=14,release="independent-toy")
        new["study_metadata"]["study_id"]=new["release"]
        new["study_metadata"]["operations"]["clock"]="receipt"
        for r in new["members"]:
            r["person"]=next(p for i in range(1000) if c.canonical_fold(p:=f'new-{r["id"]}-{i}')==r["fold"])
            for k in ("end_day","completed_at","received_at","state_completed_at"):r.pop(k)
        return new

    def declaration(self,selection,b):
        return dict(reference_hash=selection["reference_hash"],required=selection["development_reference"]["required"],
                    observed=protocol.study_fields(b["study_metadata"],b["release"]))

    def test_f2_registration_uses_development_reference_and_independent_sources(self):
        b=self.bundle
        b["identity_namespace"]="toy"
        for r in b["members"]:
            r["mode"]=1
            if r["role"]=="fresh_cal": r.update(day=2,end_day=2)
            path=self.file("calibration" if r["role"].endswith("_cal") else "evaluation")/(c.digest(["contact",r["id"]])+".json")
            path.write_text(json.dumps(dict(c.read(path),code=2)))
        selected=self.develop(b)
        self.assertEqual(selected["candidate"],"F2")
        new=self.appointments(b)
        def register(selection,bundle,contract):
            return workflow.registration(selection,bundle,contract,b["release"])
        contract=self.declaration(selected,new)
        self.assertEqual(register(selected,new,contract)["candidate"],"F2")
        for field,value in (("item_wording","오늘 사과를 몇 개 먹었습니까?"),("recall_period","today")):
            altered=copy.deepcopy(new)
            altered["study_metadata"]["questionnaire"][field]=value
            bad=self.declaration(selected,altered)
            bad["required"]=dict(bad["observed"])
            with self.assertRaisesRegex(ValueError,"reference"):register(selected,altered,bad)
            bad.pop("required")
            with self.assertRaisesRegex(ValueError,field):register(selected,altered,bad)
        for key in ("development_reference","reference_hash"):
            old=selected.copy()
            old.pop(key)
            with self.assertRaisesRegex(ValueError,"reference"):register(old,new,contract)
        with self.assertRaisesRegex(ValueError,"hash"):register(dict(selected,reference_hash="bad"),new,contract)
        with self.assertRaisesRegex(ValueError,"hash"):register(selected,new,dict(contract,reference_hash="bad"))
        with self.assertRaisesRegex(ValueError,"equivalence"):
            register(selected,dict(new,study_metadata=dict(new["study_metadata"],verified_equivalent=False)),contract)
        reused=copy.deepcopy(new)
        reused["members"][0]["person"]=b["members"][0]["person"]
        with self.assertRaisesRegex(ValueError,"reuses"):register(selected,reused,contract)
        self.assertIsNone(protocol.anes_metadata("contact")["questionnaire"]["item_wording"])

    def test_common_from_calibration_to_registered_shadow_score_and_refit(self):
        b=self.bundle
        b.update(cutoff=14,identity_namespace="toy")
        for r in b["members"]+b["roster"]:r["mode"]=2
        for r in b["members"]:
            if r["role"]=="fresh_eval":
                path=self.file("evaluation")/(c.digest(["contact",r["id"]])+".json")
                rate=.22 if r["day"]<14 else .15
                y=r["day"]%2
                path.write_text(json.dumps(dict(c.read(path),code=1 if y else 2,weight=rate if y else 1-rate)))
        selected=self.develop(b)
        self.assertEqual(selected["candidate"],"F3_common")
        issues=c.thaw(self.file("issued"))["rows"]
        strengths={r["adjustment"]["F3_common"]["applied_lambda"] for r in issues if r["role"]=="fresh_eval"}
        self.assertEqual(strengths,{0.,1.})
        new=self.appointments(b)
        missing=next(r for r in new["members"] if r["id"]=="fc-13")
        missing.update(original_available=False,A=None,B=None)
        roster=self.file("appointments")
        roster.write_text(json.dumps(new))
        self.call(["prepare-independent","--execute-nonfinal","--contract",str(roster),"--out",str(self.file("new"))])
        declaration=self.file("declaration")
        declaration.write_text(json.dumps(self.declaration(selected,new)))
        rh=self.command("register","--artifact",self.file("selection"),"--expected",c.digest(selected),
                        "--contract",declaration,bundle="new",out="registered")
        reg=("--artifact",self.file("registered"),"--expected",rh,"--database",self.file("toy.sqlite"))
        def event(stage,stamp,*args,out):
            with patch("preexperiment.prospective.datetime",wraps=datetime) as server:
                server.now.return_value=datetime.fromisoformat(stamp)
                return self.command(stage,*reg,*args,bundle="new",out=out)
        event("forward","1970-01-04T09:00:00+00:00","--person","fc-13",out="missing")
        self.assertIsNone(c.thaw(self.file("missing"))["row"]["pred"]["F3_common"])
        event("forward","1970-01-04T10:00:00+00:00","--person","fc-1",out="cal")
        receipt=self.file("receipt")
        receipt.write_text(json.dumps(dict(id="fc-1",item="contact",code=1,completed_at="1970-01-04T11:00:00Z")))
        event("receive","1970-01-04T12:00:00+00:00","--person","fc-1","--receipt",receipt,out="received")
        for person,day in (("eval-1",12),("eval-2",18)):
            event("forward",f"1970-01-{day}T10:00:00+00:00","--person",person,out=person)
        ih=self.command("close-forward",*reg,bundle="new",out="closed")
        for role,i in (("calibration","fc-1"),("evaluation","eval-1"),("evaluation","eval-2")):
            path=self.file(role)/(c.digest(["contact",i])+".json")
            path.write_text(json.dumps(dict(c.read(path),release=new["release"])))
        sh=self.command("score","--artifact",self.file("closed"),"--expected",ih,bundle="new",out="shadow-score")
        scored=c.thaw(self.file("shadow-score"),sh)
        used=[r for r in scored["score_rows"] if r["pred"]["F3_common"] is not None]
        self.assertEqual(len(used),2)
        for r in used:
            self.assertEqual(r["pred"],c.thaw(self.file(r["id"]))["row"]["pred"])
            self.assertEqual(set(r["pred"]),{"F0","E3","F3_common"})
            self.assertNotEqual(r["pred"]["F3_common"],r["pred"]["F0"])
        expected=sum(r["w"]*(r["pred"]["F3_common"]-r["y"])**2 for r in used)/sum(r["w"] for r in used)
        self.assertAlmostEqual(scored["report"]["scores"]["all"]["F3_common"]["brier"],expected)
        self.command("infer","--artifact",self.file("shadow-score"),"--expected",sh,"--arm","F3_common",
                     "--reference","F0","--scope","joint",bundle="new",out="inference")
        self.assertEqual(c.thaw(self.file("inference"))["intervals"]["df"],2)

    def test_archive_with_only_single_fold_inputs_cannot_attest_strict_comparison(self):
        b=self.bundle
        del b["reference_models"]
        selected=self.develop(b)
        checks=c.thaw(self.file("attested"))
        self.assertFalse(checks["strict_reference_available"])
        self.assertFalse(c.thaw(self.file("scored"))["report"]["reference_reconstruction"]["pair_source"])
        for arm in ("F2","F3","F3_common"):
            self.assertFalse(checks["checks"][arm]["asof_verified"])
            self.assertFalse(selected["table"][arm]["eligible"])
        self.assertTrue(any(r["pred"]["F3_single_issue"]!=r["pred"]["F3"] for r in
                            c.thaw(self.file("issued"))["rows"]))
