"""All study rows are generated here. Production loader entry points are tripwires."""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import g8_future as cli
from preexperiment import contracts as c, fieldwork, inference, panel, residual, scoring, workflow
from preexperiment.forecast import features, fresh_issue
from preexperiment.prospective import ShadowStudy
from preexperiment.storage import Reservation, cached_risks
from preexperiment.synthetic import fixture


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.bundle=fixture(self.root)
        for name in ("preexperiment.anes.prepare","preexperiment.anes.NativeAnswers",
                     "preexperiment.external.prepare","preexperiment.external.ExternalAnswers",
                     "check.validate_inputs","analysis_workspace.analysis_workspace"):
            guard=patch(name,side_effect=AssertionError("production loader called during synthetic verification"))
            self.addCleanup(guard.stop)
            guard.start()
    def bank(self,b=None,score=False):
        b=self.bundle if b is None else b
        return c.AnswerBank(b,c.FileAdapter(self.root,b,not score,score))
    def file(self,name):
        return self.root/name
    def call(self,argv):
        args=cli.parser().parse_args(argv)
        def fixture_adapter(bundle,args,purposes):
            self.assertTrue(bundle["scope"] in ("synthetic","prospective"))
            return c.FileAdapter(self.root,bundle,"calibration" in purposes,"evaluation" in purposes)
        return cli.execute(args,fixture_adapter)
    def issue(self,b=None,**kwargs):
        b=self.bundle if b is None else b
        return fresh_issue(b,self.bank(b),**kwargs)


class IssuanceTests(Fixture):
    def test_analytic_offset_boundaries_and_failure(self):
        d,status,n=residual.offset([.2,.2],[1,0],[1,1])
        self.assertEqual((status,n),("ok",2))
        self.assertAlmostEqual(residual.shift(.2,d),5/22,places=11)
        self.assertAlmostEqual(d,math.log(20/17),places=11)
        for q,y,w,reason in [([],[],[],"empty"),([0],[1],[1],"reference_boundary"),
                              ([np.nan],[1],[1],"nonfinite_or_weight")]:
            self.assertEqual(residual.offset(q,y,w)[:2],(0.,reason))
        with patch("preexperiment.residual.brentq",side_effect=ValueError):
            self.assertEqual(residual.offset([.3],[0],[1])[1],"solve_failed")
        self.assertLess(residual.offset([.9],[0],[1])[0],0)
    def test_factorial_reference_clocks_and_lag(self):
        rows=self.issue(extensions=False)
        ev=[r for r in rows if r["role"]=="fresh_eval"]
        self.assertEqual({r["mode"] for r in ev},{0,1,2,4})
        for r in rows:
            p=r["pred"];expected=p["E6"] if r["mode"]==2 else p["E4"]
            self.assertEqual(expected,p["F1"])
            self.assertEqual(r["adjustment"]["F2"]["n"],r["adjustment"]["F3"]["n"])
            for key in ("F2","F3"):
                arrival=r["adjustment"][key]["last_arrival"]
                self.assertTrue(arrival is None or arrival<r["issue"])
            if not r["ref_n"]:
                self.assertEqual((p["F2"],p["F3"]),(p["F0"],p["F1"]))
        self.assertTrue(any(abs(r["adjustment"]["F3"]["delta"]-r["adjustment"]["F2"]["delta"])>1e-9 for r in rows))
        delayed=self.issue(clock=c.Clock("day",30),extensions=False)
        self.assertTrue(all(r["panel_n"]==r["ref_n"]==0 for r in delayed))
        self.assertTrue(any(a["pred"]["F0"]!=b["pred"]["F0"] for a,b in zip(rows,delayed)))
    def test_future_flips_and_weights_invariance(self):
        past=self.issue(extensions=False)
        for row in self.bundle["members"]:
            cal=row["role"].endswith("_cal")
            f=self.root/("calibration" if cal else "evaluation")/(c.digest(["contact",row["id"]])+".json")
            obj=c.read(f)
            if cal and row["end_day"]>=14: obj["code"]=3-obj["code"]
            if not cal: obj["weight"]=10000
            f.write_text(json.dumps(obj))
        again=self.issue(extensions=False)
        self.assertEqual([r for r in past if r["day"]<=14],[r for r in again if r["day"]<=14])
    def test_roles_cutoffs_and_missing_appointment(self):
        for field,value in (("role","final"),("training_until",100)):
            b=copy.deepcopy(self.bundle); b["members"][0][field]=value
            with self.assertRaises(ValueError):c.validate(b)
        b=copy.deepcopy(self.bundle)
        b["members"][-1]["person"]=b["members"][0]["person"]
        with self.assertRaises(ValueError):c.validate(b)
        b=copy.deepcopy(self.bundle);b["scope"]="prospective"
        r=next(r for r in self.issue(b,clock=c.Clock("receipt"),extensions=False) if r["id"]=="eval-0")
        self.assertTrue(all(v is None for v in r["pred"].values()))
        with self.assertRaises(ValueError):self.bank().get(self.bundle["members"][-1],"calibration")
    def test_receipt_ties_timezone_and_bad_clocks(self):
        source=self.bundle["members"][0]
        other=dict(source,issued_at="2024-05-01T08:00:00-04:00",
                   completed_at="2024-05-01T13:00:00Z",received_at="2024-05-01T13:00:00Z")
        clock=c.Clock("receipt")
        self.assertEqual(clock.arrival(other),c.instant("2024-05-01T09:00:00-04:00"))
        self.assertIsNone(clock.arrival(dict(other,received_at=other["issued_at"])))
        with self.assertRaises(ValueError):c.instant("2024-05-01T01:00:00")
        b=copy.deepcopy(self.bundle)
        target=next(r for r in b["members"] if r["id"]=="eval-1")
        for r in b["members"]:
            if r["role"]=="fresh_cal":
                r["received_at"]=target["issued_at"]
        row=next(r for r in self.issue(b,clock=clock,extensions=False) if r["id"]==target["id"])
        self.assertEqual(row["ref_n"],0)
    def test_features_cache_and_cap(self):
        r=self.bundle["roster"][1]
        self.assertEqual(features([dict(r,A=.05),dict(r,A=.15)])[:,-3:].tolist(),[[0,1,0],[0,0,1]])
        import e6_primary as e
        x=np.eye(2)[[0]*19+[1]]
        w,_,_=e.balance(x,np.ones(20),np.array([0.,1.]))
        self.assertTrue(np.all(w<=3+1e-12) and np.all(w>=1/3-1e-12))
        self.assertEqual(self.issue(cache=False,extensions=False),self.issue(cache=True,extensions=False))
        calls=[]
        kw=dict(inputs="1",encoding="v1",model="m",fold=1,ids=["a","b"],roster="r",
                compute=lambda:(calls.append(1) or [.05,.15]))
        self.assertEqual(cached_risks(None,**kw),cached_risks(self.root,**kw))
        cached_risks(self.root,**kw)
        self.assertEqual(len(calls),2)
        for k in ("inputs","encoding","model","fold","ids","roster","cuts"):
            change=dict(kw);change[k]=["b","a"] if k=="ids" else [0,.1] if k=="cuts" else "changed"
            cached_risks(self.root,**change)
        self.assertEqual(len(calls),9)
    def test_kernels_and_sparse_strength(self):
        rows=[dict(mass=1.,arrival=i,state=None,band=0,F1=.2,y=i%2) for i in (1,2)]
        a=residual.kernel_weights(rows,4,None,"calendar")
        np.testing.assert_allclose(a,residual.kernel_weights(rows,4,None,"progress"))
        self.assertAlmostEqual(residual.kish(a),residual.kish(residual.kernel_weights(rows,4,None,"matched_ess")),places=8)
        self.assertEqual(residual.choose_strength([],3,"signed"),(1,1))
        history=[dict(issue=i,arrival=i+.5,q=.5,y=i%2,delta=.4) for i in range(14)]
        common=residual.choose_strength(history,20,"signed")
        self.assertEqual(common,(0.,0.))
        self.assertEqual(residual.choose_strength(history,3,"signed"),(1.,1.))
        out=self.issue()
        self.assertTrue({"F3","F3_progress","F3_signed","F3_progress_signed","F3_matched_ess"} <= out[-1]["pred"].keys())


class StatisticsTests(unittest.TestCase):
    def test_cancellation_boundary_and_rank(self):
        rows=[dict(id="a",day=1,fold=0,pred={"F0":.02,"wrong":1},y=0,w=1,period="early"),
              dict(id="b",day=2,fold=1,pred={"F0":.98,"wrong":0},y=1,w=1,period="late")]
        m=scoring.metrics(rows,"F0")
        np.testing.assert_allclose([m[k] for k in ("signed_pp","T","O","U")],[0,2,1,1],atol=1e-12)
        self.assertEqual(scoring.metrics(rows,"wrong")["logloss"],"Infinity")
        self.assertEqual(scoring.metrics(rows,"wrong")["boundary_wrong"],2)
        self.assertIsNone(scoring.rank_pairs(rows,"F0")["weighted_auc"])
        rows[-1].update(day=1,fold=0,pred=rows[0]["pred"])
        self.assertEqual(scoring.rank_pairs(rows,"F0"),dict(pairs=1,ties=1,weighted_auc=.5))
    def test_paired_reestimate_hand_example(self):
        frame=[dict(id=str(i),sample="fresh",stratum=str(i//2),psu=i%2) for i in range(4)]
        x=np.array([1.,3.,2.,4.])
        def stat(factors):
            w=[factors.get(str(i),1) for i in range(4)]
            theta=np.average(x,weights=w)
            return [theta,2*theta,2.5]
        p,cov,df,n=inference.jackknife(frame,stat)
        np.testing.assert_allclose(p,[2.5,5,2.5])
        np.testing.assert_allclose(cov,[[.5,1,0],[1,2,0],[0,0,0]])
        self.assertEqual((df,n),(2,{"fresh":4}))
    def test_absolute_projection_gates_and_multiplicity(self):
        lo,hi=inference.projected_abs([-.5,.2],[-.2,.1])
        self.assertGreaterEqual(hi,0)
        ci=inference.intervals(np.array([-.001,0.,.001,2.,-1.,-2.,1.,.5]),np.eye(8)*.001,8)
        self.assertFalse(inference.decide(ci,True,True)["adopt"])
        self.assertEqual(inference.holm({"a":.01,"b":.04}),{"a":.02,"b":.04})
        exact=dict(brier95=[-.1,.005],abs95_pp=[-1,-.1],period95_pp=[-1,-.2],late95_pp=[-2,0])
        self.assertFalse(inference.decide(exact,True,True)["adopt"])
        self.assertTrue(inference.decide(exact,True,True)["period_stability"])


class FieldTests(Fixture):
    def test_selected_only_common_audit_and_probability(self):
        results={}
        for policy in ("uniform","proportional","deficit"):
            b=self.bank()
            run=fieldwork.allocate(self.bundle,b,policy,7)
            self.assertEqual({i for purpose,i in b.cache},set(run["fit"]+run["audit"]))
            self.assertTrue(set(run["fit"]).isdisjoint(run["audit"]))
            self.assertEqual(len(run["audit"]),1)
            self.assertEqual(len(run["fit"]),7)
            self.assertEqual(run,fieldwork.allocate(self.bundle,self.bank(),policy,7))
            results[policy]=run["audit"]
        self.assertEqual(results["uniform"],results["deficit"])
        self.assertEqual(fieldwork.apportion({1:0,2:1,4:6},{1:.8,2:.2},4),{1:0,2:1,4:3})
        p=fieldwork.inclusion({1:2,2:3},{1:.4,2:.6},1,2,"proportional")
        self.assertAlmostEqual(2*p[1]+3*p[2],2)
    def test_31_days_count_match_and_delay(self):
        b=copy.deepcopy(self.bundle)
        for r in b["members"]:
            if r["role"]=="fresh_eval": r["day"]+=38
        data=fieldwork.delays(b,self.bank(b))
        self.assertEqual([x["lag"] for x in data["variants"]],[0,1,7,30])
        self.assertTrue(data["common"])
        for variant in data["variants"]:
            for a,b in zip(variant["count_matched"],data["variants"][-1]["count_matched"]):
                self.assertEqual((a["panel_n"],a["ref_n"]),(b["panel_n"],b["ref_n"]))
    def test_event_contract(self):
        at="2025-01-01T12:00:00Z"
        offers=fieldwork.randomized_offers([{"id":"a","available_at":"2024-12-01T00:00:00Z"}],[],{"A":1},1,9,at)
        out=fieldwork.operations(offers+[dict(id="a",event="failed",at=at,cost=4,minutes=10,policy="A")])
        self.assertEqual(out["A"]["cost"],4)
        self.assertEqual(out["A"]["counts"]["failed"],1)
        self.assertEqual(fieldwork.compatibility({}, {})["status"],"waiting_for_input")


class PanelTests(Fixture):
    def test_transition_levels_missing_folds_and_controls(self):
        folder=self.file("panel"); folder.mkdir()
        b=fixture(folder,"panel")
        r=next(r for r in b["members"] if r["role"]=="panel_dev")
        r.update(h=None,pre_day=0)
        other=b["members"][-1];other["previous_levels"]=[None,None]
        bank=c.AnswerBank(b,c.FileAdapter(folder,b))
        out=panel.panel_issue(b,bank)
        missing=next(j for j in out if j["id"]==r["id"])
        self.assertEqual(missing["pred"]["interaction"],r["A"])
        self.assertEqual(out[-1]["pred"]["change"],out[-1]["pred"]["level"])
        self.assertTrue({"B","B_residual","interaction","interaction_residual","T","transition_half"}<=out[-1]["pred"].keys())
        b["history"][0]["fold"]=(b["history"][0]["fold"]+1)%5
        with self.assertRaisesRegex(ValueError,"fold"):panel.panel_issue(b,bank)


class ReservationTests(unittest.TestCase):
    def test_race_retry_alias_and_interrupted_reconciliation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);db=root/"mock.db"
            parent=list(range(661));nested=parent[:298]
            req=dict(cohort="parent661",release="mock",item="contact",owner="custodian",purpose="locked",
                     membership_hash=c.digest(parent),forecast_hash="synthetic")
            first=root/"first";second=root/"second";first.mkdir();second.mkdir()
            a,b=Reservation(first/"../mock.db"),Reservation(second/"../mock.db"); calls=[]; errors=[]
            barrier=threading.Barrier(2)
            def request(reg,r):
                barrier.wait()
                try:reg.access(r,lambda:(calls.append(1) or {"n":1}))
                except ValueError as exc:errors.append(str(exc))
            ts=[threading.Thread(target=request,args=(a,req)),threading.Thread(target=request,args=(b,
                 dict(req,cohort="g8panel298",membership_hash=c.digest(nested))))]
            for t in ts:t.start()
            for t in ts:t.join()
            self.assertEqual((len(calls),len(errors)),(1,1))
            reserved=dict(req,item="protest")
            self.assertEqual(a.reserve(reserved),"reserved")
            self.assertEqual(b.access(reserved,lambda:{"recover-before-read":True}),{"recover-before-read":True})
            self.assertEqual(a.access(reserved,self.fail),{"recover-before-read":True})
            key=dict(req,item="petition")
            def fail():raise RuntimeError("synthetic interrupted read")
            with self.assertRaises(RuntimeError): a.access(key,fail)
            with self.assertRaises(ValueError):b.access(key,self.fail)
            a.recover(key,{"n":4},c.digest({"n":4}))
            self.assertEqual(b.access(key,self.fail),{"n":4})


class ApplicationTests(Fixture):
    def command(self,stage,*extra,out):
        command=[stage,"--execute-nonfinal","--bundle",str(self.file("bundle")),"--out",str(self.file(out))]
        return self.call(command+list(map(str,extra)))

    def test_cli_from_plan_and_allocation_to_locked_scoring_and_joint_inference(self):
        self.assertIn("F3-F0",cli.plan()["factor_contrasts"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["preflight"]),0)
        b=self.bundle
        c.freeze(self.file("bundle"),b)
        ah=self.command("allocate","--seed",42,out="choices")
        choices=c.thaw(self.file("choices"),ah)
        self.assertEqual(set(choices["seeds"]["42"]),{"deficit","uniform","proportional"})
        self.command("field-score","--artifact",self.file("choices"),"--expected",ah,out="field")
        ih=self.command("issue",out="issued")
        issued=c.thaw(self.file("issued"),ih)
        self.assertEqual(issued["answer_reads"]["evaluation"],0)
        with self.assertRaisesRegex(ValueError,"commitment"):
            self.command("score","--artifact",self.file("issued"),"--expected","0"*64,out="invalid")
        sh=self.command("score","--artifact",self.file("issued"),"--expected",ih,out="scored")
        scored=c.thaw(self.file("scored"),sh)
        self.assertEqual((scored["answer_reads"]["evaluation"],scored["report"]["scores"]["all"]["F3"]["n_used"]),(16,16))
        for scope in ("fixed_ledger","joint"):
            h=self.command("infer","--artifact",self.file("scored"),"--expected",sh,"--scope",scope,out=scope)
            finding=c.thaw(self.file(scope),h)
            self.assertEqual(finding["intervals"]["df"],2)
            self.assertFalse(finding["decision"]["adopt"])
        fixed=c.thaw(self.file("fixed_ledger"))["intervals"]
        joint=c.thaw(self.file("joint"))["intervals"]
        self.assertEqual(fixed["point"],joint["point"])
        self.assertNotEqual(fixed["covariance"],joint["covariance"])
        text=c.read(self.file("issued"));text["payload"]["rows"][0]["pred"]["F0"]=.999
        self.file("bad").write_text(json.dumps(text))
        with self.assertRaisesRegex(ValueError,"commitment"):
            self.command("score","--artifact",self.file("bad"),"--expected",ih,out="invalid")
        with self.assertRaisesRegex(ValueError,"explicit"):
            cli.main(["issue","--bundle","fake/fixture","--out","unused"])
        self.assertFalse(self.file("invalid").exists())

    def test_attestation_chronological_selection_and_wrong_artifact(self):
        folder=self.file("selection");folder.mkdir()
        b=fixture(folder,n=8)
        # Eight distinct evaluation days, with both periods and canonical folds.
        b["cutoff"]=14
        c.freeze(self.file("bundle"),b)
        ih=workflow.issue(b,c.FileAdapter(folder,b),c.Clock(),self.file("issued"))
        sh=workflow.score(b,c.FileAdapter(folder,b,False,True),self.file("issued"),ih,self.file("scored"))
        from preexperiment.verification import attest
        receipt=attest(b,c.thaw(self.file("issued"),ih),c.FileAdapter(folder,b))
        self.assertTrue(all(all(r.values()) for r in receipt["checks"].values()))
        c.freeze(self.file("checks"),receipt)
        self.command("select","--artifact",self.file("scored"),"--expected",sh,"--checks",self.file("checks"),out="selection-result")
        selection=c.thaw(self.file("selection-result"))
        self.assertEqual(len(selection["blocks"]),4)
        self.assertGreater(min(selection["blocks"][0]),10)
        self.assertIn(selection["candidate"],selection["table"])
        with self.assertRaisesRegex(ValueError,"different issuance"):
            workflow.select(c.thaw(self.file("scored")),dict(receipt,issue_hash="other"),b)
        bad=c.thaw(self.file("issued"));bad["rows"][-1]["pred"]["F3"]+=.001
        self.assertFalse(attest(b,bad,c.FileAdapter(folder,b))["checks"]["F3"]["reproduced"])

    def test_registered_prospective_issuance_and_idempotent_receipts(self):
        b=copy.deepcopy(self.bundle)
        b.update(scope="prospective",identity_namespace="toy",period_anchor_day=b["cutoff"]-14)
        for member in b["members"]:
            for k in ("end_day","completed_at","received_at","state_completed_at"):member.pop(k)

        comparison={"F2":{"eligible":True,"total":{"T":1.0}}}
        selection=dict(stage="selected",release="development-wave",table=comparison,software=c.scientific_version(),
                       candidate="F2",decision="freeze_one",comparison_hash=c.digest(comparison),item="contact",
                       identity_namespace="toy",development_person_tokens=[c.digest(["toy","old-person"])])
        from preexperiment.protocol import development_reference, study_fields
        dev=copy.deepcopy(b)
        dev["release"]=dev["study_metadata"]["study_id"]="development-wave"
        ref=development_reference(dev)
        plan=scoring.block_plan([],b["cutoff"],"toy")
        selection.update(development_reference=ref,reference_hash=c.digest(ref),plan=plan,plan_hash=c.digest(plan))
        b["study_metadata"]["operations"]["clock"]="receipt"
        contract=dict(reference_hash=c.digest(ref),observed=study_fields(b["study_metadata"],b["release"]))
        reg=workflow.registration(selection,b,contract,"development-wave")
        with self.assertRaisesRegex(ValueError,"reuses"):
            workflow.registration(dict(selection,development_person_tokens=[c.digest(["toy","eval-0"])]),b,contract,"development-wave")
        with self.assertRaisesRegex(ValueError,"comparison"):
            workflow.registration(dict(selection,table={"F2":{"eligible":False}}),b,contract,"development-wave")
        study=ShadowStudy(self.file("shadow.db"),b,reg)
        times=["1970-01-03T12:00:00Z","1970-01-03T12:00:01Z"]
        row=study.issue("fc-1",iter(times).__next__)
        self.assertEqual(study.issue("fc-1"),row)
        self.assertEqual((row["as_of_at"],row["issued_at"]),(times[0],times[1]))
        with self.assertRaisesRegex(ValueError,"inversion"):
            study.receive("fc-1",1,times[0],lambda:times[1])
        with self.assertRaisesRegex(ValueError,"backwards"):
            study.issue("pc-0",lambda:times[0])
        study.issue("pc-0",lambda:"1970-01-03T12:30:00Z")
        with self.assertRaisesRegex(ValueError,"backwards"):
            study.receive("fc-1",1,"1970-01-03T12:10:00Z",lambda:"1970-01-03T12:15:00Z")
        rec=study.receive("fc-1",1,"1970-01-03T13:00:00Z",lambda:"1970-01-03T13:01:00Z")
        self.assertEqual(rec,study.receive("fc-1",1,rec["completed_at"]))
        with self.assertRaisesRegex(ValueError,"conflicting"):study.receive("fc-1",2,rec["completed_at"])
        with self.assertRaisesRegex(ValueError,"calibration"):study.receive("eval-1",1,rec["completed_at"])
        row=study.issue("eval-1",lambda:"1970-01-04T10:00:00Z")
        self.assertEqual(set(row["row"]["pred"]),{"F0","E3","F2"})
        self.assertEqual(row["row"]["ref_n"],1)
        ih=study.close(self.file("issued"))
        self.assertEqual(ih,study.close(self.file("issued")))
        with self.assertRaisesRegex(ValueError,"closed"):study.issue("eval-2")
        sh=workflow.score(b,c.FileAdapter(self.root,b,False,True),self.file("issued"),ih,self.file("scored"))
        scored=c.thaw(self.file("scored"),sh)
        self.assertEqual(scored["actual_clocks"]["fc-1"]["as_of_at"],times[0])
        self.assertEqual(scored["calibration_commitment"]["ids"],["fc-1"])
        self.assertEqual(scored["answer_reads"]["evaluation"],1)
        # The only consulted calibrator has toy answer code 1; the rest remain unread.
        def original_receipt(row,purpose):
            self.assertEqual((row["id"],purpose),("fc-1","calibration"))
            return {"code":1}
        ci=workflow.inference(b,original_receipt,scored,"F2","joint")
        self.assertEqual(ci["intervals"]["df"],2)
        self.assertEqual(scored["report"]["scores"]["all"]["F2"]["excluded"],{"unissued":15})

    def test_external_control_transfer_and_codebook_contract(self):
        from preexperiment.external import issue
        from preexperiment.anes import validate_codebook
        from preexperiment.verification import compare
        b=dict(self.bundle,population="external",external_prior=.2,
               members=[r for r in self.bundle["members"] if r["role"].startswith("fresh")])
        result=issue(b,self.bank(b))
        self.assertTrue(all({"B","E3","E4"}<=r["pred"].keys() for r in result))
        self.assertTrue(any(r["pred"]["B"]!=r["pred"]["E4"] for r in result))
        fields=c.CHANGE_ITEMS["interest"]
        rule=dict(verified_equivalent=True,waves={f:{"1":3,"2":2,"3":1} for f in fields},
                  wording={f:"Election interest" for f in fields},source={f:"synthetic codebook" for f in fields})
        validate_codebook({"interest":rule})
        rule["waves"][fields[-1]]={"1":1,"2":3,"3":2}
        with self.assertRaisesRegex(ValueError,"ordered"):validate_codebook({"interest":rule})
        with self.assertRaisesRegex(ValueError,"precision"):compare([1.1],[1.0],[.01])

    def test_unreconstructible_prior_and_sparse_mode(self):
        b=copy.deepcopy(self.bundle)
        r=next(r for r in b["members"] if r["role"]=="fresh_cal")
        r["original_available"]=False
        r["A"]=None;r["B"]=None
        bank=self.bank(b)
        rows=fresh_issue(b,bank,extensions=False)
        self.assertTrue(any(x["unreconstructible_refs"]>0 for x in rows))
        self.assertEqual(next(x["reason"] for x in rows if x["id"]==r["id"]),"unreconstructible")
        self.assertTrue(all(x["ref_n"]==0 for x in rows if x["mode"]==0))

    def test_joint_refit_by_hand_on_shared_fresh_clusters(self):
        # Each PSU carries one calibrator and both an early and a late evaluator.
        b=copy.deepcopy(self.bundle)
        people=[]
        frame=[]
        answers={}
        for r in b["members"]:
            prefix,index=r["id"].split("-");j=int(index)
            if prefix=="pc" or j>=(2 if prefix=="fc" else 4):continue
            day=2 if prefix=="fc" else 4+j//2
            people.append(dict(r,A=.2,B=.2,pair_inputs=dict.fromkeys(r["pair_inputs"],[.2,.2]),
                               mode=2,day=day,end_day=day,pre_day=0))
            frame.append(dict(id=r["id"],sample="fresh",stratum="s",psu=j%2))
            answers[r["id"]]=dict(code=1 if j%2 else 2,weight=1.)
        b.update(members=people,roster=[],design=frame,cutoff=5)
        bank=c.AnswerBank(b,lambda r,_:answers[r["id"]])
        def predict(factors,fixed):
            return fresh_issue(b,bank,multipliers=factors,fixed_roster=fixed,extensions=False)
        rows=scoring.join(predict({},False),b,bank)
        point=5/22
        score=lambda p,y:(p-y)**2-(.2-y)**2
        expected=(score(point,0)+score(point,1))/2
        for scope in ("joint","fixed_ledger"):
            ci=inference.joint(b,rows,predict,"F2","F0",scope)
            self.assertAlmostEqual(ci["point"][0],expected)
            # Single remaining reference shrinks with effective size 1, not 2.
            ps=[4/21,5/21] if scope=="joint" else [point,point]
            reps=[score(ps[y],y) for y in (0,1)]
            self.assertAlmostEqual(ci["covariance"][0][0],(reps[0]-reps[1])**2/4)
            self.assertEqual(ci["df"],1)
        early=inference.joint(b,rows,predict,"F2","F0","joint",{"period":"early"})
        self.assertIsNone(early["late95_pp"])
        self.assertIsNotNone(early["brier95"])

    def test_directional_blocks_and_falsification_rules(self):
        records=[]
        for day in range(1,7):
            for sign in (1,-1):
                # Both signs contain events and nonevents. Positive shifts help,
                # negative shifts hurt a deliberately underpredicting toy baseline.
                for y in (0,1,1):
                    records.append(dict(issue=day,arrival=day+0.5,delta=sign*.5,q=.15,y=y))
        self.assertEqual(residual.choose_strength(records,8,"signed"),(1.,0.))
        reversed_future=[dict(r,issue=9,arrival=10,y=1-r["y"]) for r in records]
        self.assertEqual(residual.choose_strength(records+reversed_future,8,"signed"),(1.,0.))
        from preexperiment.verification import historical
        with self.assertRaises(ValueError):
            historical(self.bundle,{"stage":"scored","source":c.digest(self.bundle),"original":{"checked":0}})
        from preexperiment.storage import benchmark_plan
        self.assertEqual((benchmark_plan()["cold_pairs"],benchmark_plan()["warm_pairs"]),(5,10))

    def test_selection_tie_and_independent_input_contract(self):
        rows=[dict(day=i,period="early" if i<4 else "late",pred={"F0":.2,"F1":.2},y=i%2,w=1.) for i in range(8)]
        checks={k:{"asof_verified":True,"reproduced":True} for k in ("F0","F1")}
        result=scoring.select_candidate(rows,checks,{"F0":1,"F1":2},scoring.block_plan(rows,4,"toy"))
        self.assertEqual((result["candidate"],result["decision"]),("F0","retain_E4"))
        b=copy.deepcopy(self.bundle)
        b.update(scope="prospective",identity_namespace="toy",period_anchor_day=b["cutoff"]-14)
        for r in b["members"]:
            r.pop("received_at");r.pop("completed_at");r.pop("end_day");r.pop("state_completed_at")
        manifest=self.file("appointments.json")
        manifest.write_text(json.dumps(b))
        args=["prepare-independent","--execute-nonfinal","--contract",str(manifest),"--out",str(self.file("registered-input"))]
        sha=self.call(args)
        self.assertEqual(c.thaw(self.file("registered-input"),sha)["cutoff"],18)
        b["members"][0]["received_at"]="2025-01-01T00:00:00Z"
        manifest.write_text(json.dumps(b))
        args[-1]=str(self.file("invalid"))
        with self.assertRaisesRegex(ValueError,"post-issue"):self.call(args)

class DesignReviewTests(Fixture):
    def test_incomplete_roster_is_rejected_before_first_answer(self):
        bank=self.bank(score=True)
        rows=self.issue(extensions=False)
        missing=next(r for r in rows if r["role"]=="fresh_eval")
        with self.assertRaisesRegex(ValueError,"roster"):
            scoring.join([r for r in rows if r is not missing],self.bundle,bank)
        self.assertEqual(bank.reads["evaluation"],0)

    def test_mixed_issued_and_unissued_are_order_independent(self):
        rows=[dict(id="a",role="fresh_eval",day=10,fold=1,mode=2,period="early",pred={"F0":.2},y=1,w=1.,ref_n=1),
              dict(id="b",role="fresh_eval",day=None,fold=1,mode=2,period="unknown",pred={"F0":None},y=None,w=None)]
        a=scoring.report(rows)
        self.assertEqual(a,scoring.report(list(reversed(rows))))
        self.assertEqual(a["scores"]["all"]["F0"]["excluded"],{"unissued":1})

    def test_partial_pool_ignores_ref_with_unrecoverable_issue(self):
        b=copy.deepcopy(self.bundle)
        src=next(r for r in b["members"] if r["role"]=="fresh_cal")
        src["original_available"]=False
        src["A"]=src["B"]=None
        rows=self.issue(b)
        self.assertTrue(any(r["ref_n"] and r.get("unreconstructible_refs") for r in rows))

    def test_future_completion_and_receipt_are_absent_from_issue_record(self):
        b=copy.deepcopy(self.bundle)
        first=self.issue(b,extensions=False)
        for r in b["members"]:
            if r["role"]=="fresh_eval":
                r.update(received_at=None,completed_at=None,end_day=-1)
        self.assertEqual(first,self.issue(b,extensions=False))

    def test_reestimated_intervals_reject_changed_calibration_outcome(self):
        b=self.bundle
        ih=workflow.issue(b,c.FileAdapter(self.root,b),c.Clock(),self.file("issue"))
        sh=workflow.score(b,c.FileAdapter(self.root,b,False,True),self.file("issue"),ih,self.file("score"))
        scored=c.thaw(self.file("score"),sh)
        def changed(row,purpose):
            value=c.FileAdapter(self.root,b)(row,purpose)
            return dict(value,code=3-value["code"]) if row["id"]=="pc-1" else value
        with self.assertRaisesRegex(ValueError,"calibration"):
            workflow.inference(b,changed,scored,"F3","joint")

    def test_panel_histories_and_roster_are_time_and_population_specific(self):
        root=self.file("panel-check"); root.mkdir()
        b=fixture(root,"panel",n=4)
        for r in b["members"]:
            if r["role"]=="panel_cal":r["pre_day"]=r["day"]
        bank=c.AnswerBank(b,c.FileAdapter(root,b))
        rows=workflow.predictions(b,bank,c.Clock())
        self.assertEqual(bank.reads["calibration"],0)
        self.assertTrue(all(r["ref_n"]==0 for r in rows))
        self.assertTrue(all(r["pred"]["B_residual_roster"]==r["pred"]["B"] for r in rows))
        for r in b["members"]:
            if r["role"]=="panel_cal":r["pre_day"]=0
        bank=c.AnswerBank(b,c.FileAdapter(root,b))
        factors={r["id"]:0 for r in b["roster"]}
        current=workflow.predictions(b,bank,c.Clock(),factors)
        fixed=workflow.predictions(b,bank,c.Clock(),factors,True)
        self.assertEqual(current[-1]["roster_n"],0)
        self.assertGreater(fixed[-1]["roster_n"],0)
        self.assertNotAlmostEqual(current[-1]["pred"]["B_residual_roster"],fixed[-1]["pred"]["B_residual_roster"])
        b["roster"][0]["population"]="fresh"
        with self.assertRaisesRegex(ValueError,"population"): c.validate(b)

    def test_panel_prior_yes_reversal_and_four_observed_blocks(self):
        rows=[]
        for role,p in (("panel_train",.95),("panel_dev",.1)):
            for i,h in enumerate([0,0,0,1]):
                rows.append(dict(id=role+str(i),day=i,fold=1,period="early",mode=2,role=role,h=h,w=1.,
                                 y=1,pred={"B":.5,"interaction":p if h else .95}))
        summary=scoring.report(rows)
        self.assertLess(summary["scores"]["all"]["interaction"]["brier"],summary["scores"]["all"]["B"]["brier"])
        self.assertEqual(workflow.next_decisions(summary)["panel"],"retain B and T")
        rows=[dict(day=i,period="early",pred={"F0":.2,"F1":.3},y=1 if i<7 else None,w=1.) for i in range(9)]
        checks={a:{"asof_verified":True,"reproduced":True} for a in ("F0","F1")}
        chosen=scoring.select_candidate(rows,checks,{"F0":1,"F1":2},scoring.block_plan(rows,10,"toy"))
        self.assertEqual((chosen["candidate"],chosen["decision"]),(None,"defer"))

    def test_explicit_psu_copies_keep_joint_roles_and_scenario_rates(self):
        from preexperiment.study_power import cluster_copies,scenario_offsets
        groups=inference.replicate_design(self.bundle["design"])
        draws=[("fresh","s","0",{"fresh_cal","assessment"})]*2+[("fresh","s","1",{"assessment"})]
        copied,aliases=cluster_copies(self.bundle,groups,draws)
        unit=[r for r in copied["members"] if aliases[r["id"]]=="fc-0"]
        self.assertEqual(len(unit),2)
        self.assertNotEqual(unit[0]["id"],unit[1]["id"])
        self.assertEqual(unit[0]["fold"],unit[1]["fold"])
        self.assertEqual(residual.kish([1. for _ in unit]),2.)
        self.assertFalse(any(i=="fc-1" for i in aliases.values()))
        for ids in list(inference.replicate_design(copied["design"]).values())[0].values():
            if any(aliases[i]=="fc-0" for i in ids):self.assertIn("eval-0",[aliases[i] for i in ids])
        rows=[dict(period=period,pred={"F0":q},y=i,w=i+1) for period in ("early","late")
              for i,q in enumerate((.1,.2))]
        for scenario,errors in (("near_zero",(0,0)),("opposing_periods",(.01,-.01))):
            offsets=scenario_offsets(rows,scenario)
            for k,expected in zip(("early","late"),errors):
                self.assertAlmostEqual(sum(r["w"]*(residual.shift(r["pred"]["F0"],offsets[k])-r["y"])
                                           for r in rows if r["period"]==k)/3,expected,places=10)

    def test_allocation_denominator_and_same_cost_event_order(self):
        b=copy.deepcopy(self.bundle)
        r=next(j for j in b["members"] if j["role"]=="fresh_cal");r["end_day"]=-1
        run=fieldwork.allocate(b,self.bank(b),"deficit",20261121)
        self.assertEqual((run["flow"]["roster"],run["flow"]["eligible"],run["flow"]["invalid_clock"]),(16,15,1))
        self.assertEqual(run["excluded"][0]["id"],r["id"])
        events=[dict(id="x",policy="A",at="2025-01-01T09:00:00Z",event="selected",probability=.5,cost=1),
                dict(id="x",policy="A",at="2025-01-01T10:00:00Z",event="failed",cost=2,minutes=3),
                dict(id="x",policy="A",at="2025-01-01T11:00:00Z",event="completed",cost=6,minutes=4)]
        config=self.file("events");config.write_text(json.dumps(dict(events=events,cost_budget=4)))
        out=self.file("summary")
        sha=self.call(["operations","--execute-nonfinal","--contract",str(config),"--out",str(out)])
        a=c.thaw(out,sha)["A"]
        self.assertEqual(a["cost"],9)
        self.assertEqual(a["equal_cost"]["summary"]["cost"],3)
        self.assertEqual(a["equal_cost"]["summary"]["counts"]["incomplete"],1)
        self.assertEqual(fieldwork.operations([])["status"],"waiting_for_input")

    def test_signed_selection_has_a_fallback_for_infinite_raw_losses(self):
        past=[dict(arrival=i+1.,issue=i,q=0.,delta=2.,y=i%2) for i in range(12)]
        self.assertEqual(residual.choose_strength(past,20.,"signed"),(1.,1.))

    def test_external_registered_control_scores_are_compared(self):
        from preexperiment.external import verify_scores
        rows=[dict(period="early",day=1,y=1,w=.5,pred={k:0. for k in ("B","E3","E4")})]
        table={k:scoring.metrics(rows,k) for k in rows[0]["pred"]}
        expected=dict(n=1,yes=1,obs_pct=100.,pred_pct=0.,signed_pp=-100.,abs_pp=100.,brier=1.,certain_wrong=1,raw_logloss=None)
        b={"archived_summary":{"day":{k:dict(expected) for k in table}}}
        self.assertEqual(verify_scores(b,c.Clock(),table)["status"],"matched")
        b["archived_summary"]["day"]["E3"]["n"]=2
        with self.assertRaisesRegex(ValueError,"precision"):verify_scores(b,c.Clock(),table)

    def test_native_anes_assembly_with_tiny_stata_and_locked_array_layout(self):
        import pandas as pd
        from types import SimpleNamespace as NS
        from zipfile import ZipFile
        from preexperiment import anes
        def toy_id(component,role):
            return next(i for i in range(100*component,100*component+96) if anes.role(component,i)==role)
        pid,fc,ev,final=toy_id(1,"cal"),toy_id(2,"cal"),toy_id(2,"train"),toy_id(2,"final")
        ids=[ev,pid,final,fc]
        pre=pd.DataFrame({"V240001":ids,"V240003":[2,1,2,2],"V243052":[1,1,1,1],"V241458x":[34]*4,
                          "V240108b":[1]*4,"V240002c":[2]*4,"V240002b":[2]*4},index=[5,8,1,2])
        adm=pre.iloc[::-1].reset_index(drop=True).copy()
        for field in ("V243008","V243060","V243061","V243062","V243063","V240103c","V240103d","V240106c","V240106d"):
            adm[field]=1
        adm["V240002a"]=2
        stata=self.file("synthetic-native.dta");adm.to_stata(stata,write_index=False)
        pre_days=lambda a:np.array(a,int)
        old_ids=[1001,1002,1003,1004,1005,1006]
        history=pd.DataFrame({"V200001":old_ids,"V160001_orig":old_ids,"V200004":3,"V200011b":1.,
                              "V162198":[1,2]*3,"V202034":[2,1]*3,"V203080":2,"X":1})
        def folds(people,_):
            return np.array([c.canonical_fold(str(int(i))) for i in people])
        def calendar(person_ids,adm):
            day=np.array([4 if i==ev else 8 for i in person_ids])
            return dict(day=day,endday=day,start=day*86400,end=day*86400+3600,shift=np.full(len(day),3600))
        def earlier_fit(assets,source,targets,model,version):
            self.assertEqual(set(source["person"]),set(old_ids))
            return {"A":np.full(len(targets["person"]),.2)},None
        old=NS(age_band=lambda x:np.array([1]*len(x)),calendar=calendar,OUT=self.root,
               json_at=lambda _:{"calibration":{"contact":{"first14_end_exclusive":c.CUTOFF}}},
               ep=NS(run=NS(day_numbers=pre_days,yes=lambda codes:np.where(codes==1,1.,0.)),
                     models=NS(folds=folds,forward_predictions=earlier_fit)))
        assets=NS(df=pre,bank={"train_ids":[5],"dev_ids":[],"cal_ids":[2,8]},old=NS(INPUTS={"x":"X"},
                  features=lambda rows,_:pd.DataFrame({"x":np.zeros(len(rows))})),
                  panel=NS(frame=history,read=lambda cols,rows:history.loc[rows,cols].copy(),
                           f24=pd.DataFrame({"V160001_orig":[old_ids[0]]},index=[pid])))
        bank_names=("A","B","T","C","full","transition","transition_half","limited")
        panel_block={"ids":[pid],"fold":folds([old_ids[0]],1),"role":["cal"],"h":[1],**{k:[.2] for k in bank_names}}
        expected=("E4","E3","fresh","masked_odds","masked_add","panel_uniform","match_day_panel","match_day_fresh",
                  "match_day_age_panel","match_day_age_fresh")
        blocks={"panel":panel_block,"pc":{"id":[pid],"valid":[True],"w":[1.],**{k:np.full((5,1),.2) for k in ("A","B","T")}},
                "ft":{"ids":[fc,ev],"fold":folds([-fc,-ev],1),"is_cal":[True,False],"B":[.2,.2]},
                "fc":{"id":[fc],"A":np.full((5,1),.2)},"common":{"ids":[ev],**{k:[.2] for k in expected}}}
        archive=self.file("predictors.zip")
        with ZipFile(archive,"w") as store:
            for name,block in blocks.items():
                buf=io.BytesIO()
                np.savez(buf,**block,unavailable_outcome=np.array([object()],dtype=object))
                store.writestr("contact_"+name+".npz",buf.getvalue())
        e6=self.file("old.npz");np.savez(e6,ids=[ev],E4=[.2],balanced=[.2])
        # The small adapter exercises the archived classifier and adjustment interfaces
        # without loading a survey model. Some exclusions leave one historical fold.
        assets.old.fit_one=lambda x,codes,w,config,k: float(np.average(codes==1,weights=w))
        assets.old.predict=lambda model,x: np.full((len(x),2),model)
        old.ep.models.fit_adjustments=lambda raw,h,y,w: float(np.average(y,weights=w))
        old.ep.models.predict_adjustments=lambda raw,h,pars: {"A":(raw+pars)/2,"B":(raw+pars)/2}
        with ZipFile(archive) as store:
            b=anes.assemble(assets,old,store,self.root,stata,dict(e5_evidence_sha256="toy",module_sha256="toy"),
                            e6,"contact","fresh",None,None)
        self.assertEqual(b["partition_counts"],{"parent_final":1,"nested_final":0})
        self.assertEqual({r["training_until"] for r in b["members"]},{2})
        self.assertNotIn(str(final),{r["id"] for r in b["members"]})
        self.assertTrue(all(r["state_profile_at"] for r in b["roster"]))
        ledger=workflow.predictions(b,c.AnswerBank(b,lambda r,k:{"code":1}),c.Clock())
        self.assertEqual(workflow.original_checks(ledger,c.Clock())["checked"],len(expected)+1)
        self.assertEqual(next(r["pred"]["F3"] for r in ledger if r["id"]==str(ev)),.2)

    def test_issuance_checks_actual_training_time_and_masks_future_profile(self):
        b=copy.deepcopy(self.bundle)
        target=next(r for r in b["members"] if r["role"]=="fresh_eval")
        target["issued_at"]="1970-01-01T23:00:00Z"
        with self.assertRaisesRegex(ValueError,"training"):self.issue(b,clock=c.Clock("receipt"))
        target["pre_day"]=target["day"]+1
        target["original_controls"]={"F0":.9}
        row=next(r for r in self.issue(b) if r["id"]==target["id"])
        self.assertTrue(all(p is None for p in row["pred"].values()))
        self.assertEqual((row["base"],row["original_controls"]),({},{}))

    def test_cli_incomplete_frozen_roster_never_instantiates_label_reader(self):
        b=self.bundle
        path=self.file("input")
        c.freeze(path,b)
        good=self.file("issued")
        sha=workflow.issue(b,c.FileAdapter(self.root,b),c.Clock(),good)
        payload=c.thaw(good,sha)
        payload["rows"]=payload["rows"][:-1]
        payload["probability_hash"]=c.forecast_commitment(payload["rows"])
        missing=self.file("incomplete")
        expected=c.freeze(missing,payload)
        args=cli.parser().parse_args(["score","--execute-nonfinal","--bundle",str(path),"--artifact",str(missing),
                                      "--expected",expected,"--out",str(self.file("result"))])
        with self.assertRaisesRegex(ValueError,"roster"):
            cli.execute(args,lambda *_:self.fail("constructed evaluation adapter on invalid manifest"))
