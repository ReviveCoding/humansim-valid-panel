"""Counterexamples for the outcome-free independent survey contract."""
import copy
from datetime import datetime, timezone
import unittest
from preexperiment import contracts as c, protocol, survey_frame as sf

TEXT="In the past twelve months, have you contacted a federal elected official, such as a member of Congress or the President, or someone on the staff of such an official? Please don’t count any contact you made as a regular part of your job."


def stamp(day,hour=0):
    return datetime.fromtimestamp((day+hour/24)*86400,tz=timezone.utc).isoformat()


def inputs(selection=None):
    ns="toy"
    old=c.digest([ns,"old"])
    selection=selection or dict(stage="selected",release="dev",item="contact",identity_namespace=ns,development_person_tokens=[old])
    exclusion=dict(identity_namespace=ns,development_release=selection["release"],coverage="all_ANES_participants",
                   source="synthetic complete development identity registry",person_tokens=selection["development_person_tokens"])
    metadata=protocol.anes_metadata("contact",dict(item_id="V242036",item_wording=TEXT,recall_period="preceding 12 months",
                                   verified=True,source="synthetic item form",version="1"))
    metadata["questionnaire"].update(codes={"1":"yes","2":"no"},exclude_regular_job_contact=True,wording_sha256=sf.WORDING_HASH)
    metadata.update(study_id="toy-independent")
    metadata["operations"]["clock"]="receipt"
    metadata["recruitment"].update(population="synthetic adults",recruitment="synthetic dual-frame",
                                   calibration_role="randomized calibration",evaluation_role="held out")
    metadata["weights"]["rule"]="inverse_sampling_times_role"
    metadata["weights"]["evaluation_weight"]="inverse(original inclusion x evaluation assignment)"
    rows=[dict(id=f"case-{i:02}",person=f"person-{i}",recruitment=["mail","web"][i//10],
               mode=1+i//10,age_band=i%5,risk=[.03,.12,.3][i%3],sampling_probability=.5 if i%3 else .25,
               stratum=f"s{i//10}",psu=f"p{i%3}",profile_at=stamp(4)) for i in range(20)]
    alloc=[dict(recruitment="mail",mode=1,n=4),dict(recruitment="web",mode=2,n=3),dict(recruitment="empty",mode=0,n=0)]
    m=dict(study_id="toy-independent",identity_namespace=ns,evidence_class="synthetic",metadata=metadata,
           seed=20261130,allocation=alloc,selection_hash=c.digest(selection),exclusion_hash=c.digest(exclusion),
           frame_hash=c.digest(rows),outcome_state="unopened_before_fieldwork",period_anchor_day=6,
           fieldwork_opens_at=stamp(6),authority=dict(study_id="toy-independent",reference="synthetic permission",
           scopes=["frame_processing","shadow_issuance","calibration_receipt","candidate_registration","score"]))
    return m,selection,rows,exclusion


class SurveyFrameTests(unittest.TestCase):
    def setUp(self):
        self.m,self.s,self.r,self.x=inputs()

    def prepare(self):
        self.m["frame_hash"]=c.digest(sorted(self.r,key=lambda r:r["id"]))
        return sf.prepare(self.m,self.s,self.r,self.x)

    def test_draw_reorder_empty_and_probabilities(self):
        a=sf.draw(self.prepare())
        self.r.reverse()
        self.assertEqual(a,sf.draw(self.prepare()))
        self.assertEqual([(x["N"],x["n"]) for x in a["strata"]],[(0,0),(10,4),(10,3)])
        sf.check_draw(a)
        for key,value in (("p_cal",.6),("p_eval",.99),("role","panel_cal")):
            bad=copy.deepcopy(a)
            bad["rows"][0][key]=value
            with self.assertRaises(ValueError):sf.check_draw(bad)

    def test_identity_and_roles(self):
        self.r[0]["person"]="old"
        with self.assertRaisesRegex(ValueError,"overlap"):self.prepare()
        self.r[0]["person"]=self.r[1]["person"]
        with self.assertRaisesRegex(ValueError,"duplicate"):self.prepare()
        self.r[0]["person"]="unique"
        self.r[0]["role"]="fresh_eval"
        with self.assertRaisesRegex(ValueError,"schema"):self.prepare()

    def test_item_and_source(self):
        q=self.m["metadata"]["questionnaire"]
        for key,value in (("codes",{"1":"no","2":"yes"}),("item_wording","wrong"),
                         ("exclude_regular_job_contact",False),("wording_sha256","bad"),("recall_period","one day")):
            old=q[key]
            q[key]=value
            with self.assertRaisesRegex(ValueError,"wording"):self.prepare()
            q[key]=old
        self.m["outcome_state"]="observed"
        with self.assertRaises(ValueError):self.prepare()

    def test_allocation_and_weight_errors(self):
        self.m["allocation"][2]["n"]=1
        with self.assertRaisesRegex(ValueError,"impossible"):self.prepare()
        self.m["allocation"][2]["n"]=0
        self.r[0]["sampling_probability"]=0
        with self.assertRaisesRegex(ValueError,"sampling probability"):self.prepare()

    def test_representation_without_forecasts(self):
        a=sf.draw(self.prepare())
        x=next(r for r in a["rows"] if r["role"]=="fresh_cal")
        e=dict(study_id=self.m["study_id"],assignment_hash=c.digest(a),source="synthetic field",events=[
            dict(id=x["id"],kind="valid",completed_at=stamp(7),at=stamp(9)),dict(id=x["id"],kind="withdrawn",at=stamp(11))])
        r=sf.survey_report(a,e,[stamp(t) for t in (8,9,10,11)])
        self.assertEqual(list(r["all"]["by_cutoff"].values()),[0,0,1,0])
        self.assertEqual([r["all"]["groups"][k]["n"] for k in ("frame","assigned","respondents","evaluation")],[20,7,0,13])
        self.assertIsNone(r["strata"][0]["response_rate"])
        self.assertEqual(sum(r["all"]["last_status"].values()),20)

    def test_preissue_time_and_closed_outcome_gate(self):
        from preexperiment.survey_cli import clock
        from types import SimpleNamespace
        with self.assertRaisesRegex(ValueError,"precede fieldwork"):
            sf.draw(self.prepare(),stamp(7))
        with self.assertRaisesRegex(ValueError,"simulated clock"):
            clock(SimpleNamespace(synthetic_at=stamp(8)),dict(self.m,evidence_class="independent"))
        with self.assertRaisesRegex(ValueError,"follow available"):
            sf.draw(self.prepare(),stamp(3))

    def test_aggregate_only_exclusion_and_denominator(self):
        self.x.pop("person_tokens")
        self.x.update(checked_frame_hash=self.m["frame_hash"],overlap_count=0,authority_reference="custodian")
        self.m["exclusion_hash"]=c.digest(self.x)
        a=sf.draw(self.prepare(),stamp(5))
        self.assertEqual(len(a["rows"]),20)
        self.x["overlap_count"]=1
        self.m["exclusion_hash"]=c.digest(self.x)
        with self.assertRaisesRegex(ValueError,"overlap"):self.prepare()

    def test_baseline_only_and_field_eligibility(self):
        from preexperiment import survey_operations as ops
        from preexperiment.prospective import ShadowStudy
        import tempfile
        from pathlib import Path
        self.s.update(candidate="F0",decision="retain_E4")
        self.m["selection_hash"]=c.digest(self.s)
        a=sf.draw(self.prepare(),stamp(5))
        profiles={r["id"]:dict(A=r["risk"],B=r["risk"],by_fold_A=[r["risk"]]*5,
                  model_version="toy",training_until=1) for r in self.r}
        b=sf.bind(a,dict(assignment_hash=c.digest(a),study_id=self.m["study_id"],profiles=profiles,
                         version="1",reference_models={}),self.x)
        reg=ops.enrollment(b,self.s,None)
        self.assertIsNone(reg["candidate"])
        with tempfile.TemporaryDirectory() as tmp:
            db=ShadowStudy(Path(tmp)/"events",b,reg)
            i=next(r["id"] for r in a["rows"] if r["role"]=="fresh_eval")
            db.issue(i,lambda:stamp(8))
            lock=Path(tmp)/"lock"
            h=db.close(lock)
            ledger=c.thaw(lock,h)
            with db.connect() as conn:events=db._events(conn)
            ops.verify_seal(b,ledger,h,events)
            with self.assertRaisesRegex(ValueError,"closure"):
                ops.verify_seal(b,ledger,"f"*64,events)
            with self.assertRaisesRegex(ValueError,"registered comparison"):
                ops.assessment_reader(b,ledger,{},Path(tmp))

    def test_dated_assessment_and_registration_equivalence(self):
        from preexperiment import survey_operations as ops
        import tempfile
        from pathlib import Path
        b=dict(release="toy-independent",survey_manifest=self.m,survey_assignment="abc",study_metadata=self.m["metadata"])
        fields=protocol.study_fields(b["study_metadata"],b["release"])
        required=dict(fields,recruitment="historical recruitment")
        ref=dict(required=required,source_metadata={"verified_equivalent":True})
        doc=dict(study_id=b["release"],source="toy comparison",version="1",justification="equivalent frame",
                 approved_by_role="sample custodian",independent=fields["recruitment"],development=required["recruitment"])
        decl=dict(reference_hash=c.digest(ref),observed=fields,equivalence={"recruitment":doc})
        protocol.check_independent(ref,c.digest(ref),b,decl)
        with self.assertRaises(ValueError):protocol.check_independent(ref,c.digest(ref),b,dict(decl,equivalence={"clock":doc}))
        ledger=dict(registration={"candidate":"F2"},actual_clocks={"i":dict(issued_at=stamp(9),inactive_at=None)},
                    rows=[dict(id="i",pred={"F0":.1,"F2":.2})])
        rec=dict(id="i",role="fresh_eval",item="contact",release=b["release"],code=1,completed_at=stamp(8),received_at=stamp(10))
        release=dict(study_id=b["release"],lock_hash=c.digest(ledger),authority_reference="toy",role="evaluation_custodian",
                     cases={"i":dict(status="responded",record_hash=c.digest(rec))})
        with tempfile.TemporaryDirectory() as tmp:
            c.publish(Path(tmp)/(c.digest(["contact","i"])+".json"),rec)
            reader=ops.assessment_reader(b,ledger,release,Path(tmp))
            with self.assertRaisesRegex(ValueError,"known before"):reader(rec,"evaluation")

    def test_extended_candidates_exclude_withdrawal_at_cutoff(self):
        from preexperiment.contact_policy import PolicyLayout
        units=[]
        events=[]
        for i,day in enumerate((7,9,10)):
            who=str(i)
            u=dict(id=who,role="fresh_cal" if i==0 else "fresh_eval",fold=0,A=.1,B=.1,age_band=1,
                   issued_at=stamp(day),completed_at=stamp(8),received_at=stamp(8,1))
            units.append(u)
            events.append(dict(id=who,mode=1,issue=day,pred={"F1":.1},pair_issues={"0":dict(A=.1,F0=.1,F1=.1)}))
        units[0]["inactive_at"]=stamp(10)
        plan=PolicyLayout(dict(members=units,roster=[]),c.Clock("receipt"),events,{"0":1})
        self.assertEqual([(t,len(refs)) for t,_,_,_,refs,_,_ in plan.plans],[(7,0),(9,1),(10,0)])
