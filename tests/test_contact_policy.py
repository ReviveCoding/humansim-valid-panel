"""Contact candidates through the production issue, clock, sealed-score and inference pipeline."""
import json
from unittest import TestCase
import numpy as np
from scipy.optimize import brentq
from scipy.stats import t
import e6_primary
from test_future import Fixture
from preexperiment import contracts as c, residual, contact_policy as p


class NumericContactTests(TestCase):
    def test_projection_on_weighted_bounds_and_common_range(self):
        f=np.array([0.,.2,.7,1.]); w=np.array([1.,5.,3.,2.])
        lo=np.array([0.,.05,.4,.8]); hi=np.array([.3,.9,.9,1.])
        for target in (0.,.25,.4,.56,.8,1.):
            plan=p.allocation(f,lo,hi,w,[target,target])
            mean=plan["target"]
            for method,c0 in plan["parameters"].items():
                issued=p.apply_move(f,lo,hi,c0,method)
                self.assertLessEqual(abs(np.average(issued,weights=w)-mean),1e-10)
            if plan["lower"]<mean<plan["upper"]:
                root=brentq(lambda x:np.average(np.clip(f+x,lo,hi),weights=w)-mean,-1,1)
                np.testing.assert_allclose(p.apply_move(f,lo,hi,plan["parameters"]["clip"],"clip"),np.clip(f+root,lo,hi),atol=1e-10)
            self.assertAlmostEqual(plan["gap"],target-mean)
        same=p.allocation(f,f,f,w,[1,1])
        self.assertEqual(same["parameters"],{"clip":0.,"linear":0.})
        hold=p.allocation(f,lo,hi,w,[0,1])
        self.assertEqual(hold["parameters"],{"clip":0.,"linear":0.})

    def test_two_weeks_and_independent_individual_balancing(self):
        arrivals=np.repeat(np.array([4.,11.,18.]),8)
        cats=np.tile(np.array([0,1,0,1,3,4,3,4]),3)
        w=np.arange(1,25,dtype=float)/25;d=np.linspace(-.21,.48,24)
        goal=p.CATEGORY_FEATURES[[0,1,3,4]].mean(axis=0)
        result=p.group_rates(d,w,cats,arrivals,goal)
        groups=np.floor((arrivals+3)/7);blocks=np.unique(groups)
        for kind,stat in result.items():
            fits=[]
            for drop in [None,*blocks]:
                keep=groups!=drop if drop is not None else np.ones(len(w),bool)
                ww=w[keep]
                if kind=="balanced":ww=e6_primary.balance(p.CATEGORY_FEATURES[cats[keep]],ww,goal)[0]
                fits.append(np.average(d[keep],weights=ww))
            self.assertEqual(stat["df"],2)
            self.assertAlmostEqual(stat["residual"],fits[0],places=7)
            se=np.sqrt(2/3*np.sum((fits[1:]-np.mean(fits[1:]))**2))
            self.assertAlmostEqual(stat["half_width"],t.ppf(.975,2)*se,places=7)
        miss=p.group_rates(d,w,cats,arrivals,p.CATEGORY_FEATURES[14])
        self.assertEqual(miss["balanced"]["reason"],"unsupported_margins")
        one=p.group_rates(d,w,cats,np.ones(len(d)),goal)
        self.assertEqual(one["decay"]["reason"],"insufficient_arrival_blocks")

    def test_strength_gate_exact_archive_and_brier_delete_reversal(self):
        q=np.full(12,.35);d=np.full(12,.25);y=np.tile([0,1],6);w=np.arange(1,13)
        days=np.arange(12);now=12
        old,new,reason,_=p.strength(q,d,y,w,days,now)
        hist=[dict(q=a,delta=b,mass=wt,y=v,issue=day,arrival=day) for a,b,wt,v,day in zip(q,d,w,y,days)]
        self.assertEqual((old,new),residual.choose_strength(hist,now,"common"))
        old,new,reason,_=p.strength(q[:6],d[:6],y[:6],w[:6],days[:6],now)
        self.assertEqual((old,new,reason),(1.,0.,"insufficient_strength"))
        m,reason=p.brier_mix(np.array([.5,.5,.5]),np.array([.9,.9,.4]),np.ones(3),np.ones(3),np.arange(3),4)
        self.assertEqual(m,1.)
        m,reason=p.brier_mix(np.array([.5,.5]),np.array([.95,.45]),np.ones(2),np.ones(2),np.arange(2),3)
        self.assertEqual((m,reason),(0.,"delete_block_reversal"))
        self.assertEqual(p.brier_mix(q,q,y,w,days,now)[0],0.)


class ContactPathTests(Fixture):
    def setUp(self):
        super().setUp()
        b=self.bundle;b["contact_policy"]=p.rules()
        members={r["id"]:r for r in b["members"]}
        for r in b["roster"]:r.update(B=r["A"],risk_fold=members[r["id"]]["fold"])

    def test_issue_hash_ignores_evaluation_and_order_and_uses_strict_receipt(self):
        b=self.bundle
        for clock in (c.Clock(),c.Clock("receipt")):
            original=self.issue(clock=clock)
            for path in self.file("evaluation").glob("*.json"):
                data=c.read(path);data.update(weight=123.,code=2 if data["code"]==1 else 1)
                path.write_text(json.dumps(data))
            self.assertEqual(c.forecast_commitment(original),c.forecast_commitment(self.issue(clock=clock)))
            cal=next(r for r in b["members"] if r["role"]=="fresh_cal" and r["mode"]==2)
            layout=p.PolicyLayout(b,clock,original,{cal["id"]:1})
            for now,f,m,ix,refs,roster,past in layout.plans:
                self.assertTrue((layout.arrival[refs]<now).all() and (layout.pub[past]<now).all())
                self.assertTrue((layout.rf[roster]==f).all())
            b["members"].reverse()
            current=self.issue(clock=clock)
            for prev,after in zip(sorted(original,key=lambda r:r["id"]),sorted(current,key=lambda r:r["id"])):
                np.testing.assert_allclose([prev["pred"][a] for a in p.extra_counts()],[after["pred"][a] for a in p.extra_counts()],atol=1e-12)
            b["members"].reverse()

    def test_unissued_and_empty_history_default(self):
        b=self.bundle
        e=next(u for u in b["members"] if u["role"]=="fresh_eval")
        e["pre_day"]=e["day"]+1
        out=self.issue()
        z=next(x for x in out if x["id"]==e["id"])
        self.assertTrue(all(z["pred"][a] is None for a in p.extra_counts()))
        self.assertEqual(z["contact_policy_trace"]["common_disposition"],"unissued")
        first=min((r for r in out if r["pred"]["F1"] is not None),key=lambda r:r["issue"])
        self.assertTrue(all(first["pred"][a]==first["pred"]["F1"] for a in p.extra_counts()))

    def test_locked_score_attest_and_joint_inference(self):
        b=self.bundle
        src=self.file("bundle");c.freeze(src,b)
        def run(stage,name,*args):
            return self.call([stage,"--execute-nonfinal","--bundle",str(src),"--out",str(self.file(name)),*map(str,args)])
        ih=run("issue","issued")
        locked=("--artifact",self.file("issued"),"--expected",ih)
        ah=run("attest","attested",*locked)
        sh=run("score","scored",*locked)
        arm=p.arm_name("balanced","BF13","clip")
        self.assertTrue(c.thaw(self.file("attested"),ah)["checks"][arm]["asof_verified"])
        th=run("infer","joint","--arm",arm,"--reference","F1","--scope","joint","--artifact",self.file("scored"),"--expected",sh)
        self.assertEqual(c.thaw(self.file("joint"),th)["intervals"]["df"],2)


class ContactFrameTests(TestCase):
    def test_same_date_fold_maturity_proxy_and_roster_mean(self):
        from datetime import datetime,timezone
        stamp=lambda day:datetime.fromtimestamp(day*86400,timezone.utc).isoformat()
        units=[];events=[];values=[];labels={}
        raw=float(np.log(.8/.2)-np.log(.4/.6))
        for i,d in enumerate([5,6,12,13,19,20,50,51,50,50]):
            role="fresh_cal" if i<8 else "fresh_eval"
            f=0 if i<9 else 1
            key=str(i);time=d+.25
            units.append(dict(id=key,role=role,day=d,end_day=d,fold=f,mode=1,B=.4,A=.2,age_band=0,
                              pre_day=0,issued_at=stamp(time),completed_at=stamp(d+.5),received_at=stamp(d+.6)))
            pair={str(t):dict(F0=.4,F1=.4,A=.2) for t in (0,1)}
            events.append(dict(id=key,role=role,mode=1,issue=d,pred=dict(F0=.4,F1=.4,F3=.8),pair_issues=pair))
            values.append([.4,.4,.8,0.,0.,raw])
            if role=="fresh_cal":labels[key]=1.
        roster=[dict(id="r"+str(f),mode=1,risk_fold=f,age_band=0,pre_day=0,profile_at=stamp(.1),A=.2,B=.4) for f in (0,1)]
        b=dict(members=units,roster=roster)
        def make(events,labels,clock=c.Clock(),frame=b):
            layout=p.PolicyLayout(frame,clock,events,labels)
            return layout.evaluate(np.array(values),np.full((8,5),.4),details=True)
        op,tr=make(events,labels)
        arm=p.arm_name("decay","F13","clip")
        self.assertEqual(tr["8"]["basis"],"roster");self.assertEqual(tr["8"]["rates"]["decay"]["blocks"],3)
        self.assertEqual(tr["8"]["eligible"],6);self.assertAlmostEqual(op[arm][8],.8,places=10)
        self.assertEqual(op[arm][8],make(events,dict(labels,**{"6":0.,"7":0.}))[0][arm][8])
        changed=[dict(r,pair_issues={k:v for k,v in r["pair_issues"].items() if k!="1"}) for r in events]
        other,_=make(changed,labels)
        self.assertEqual(other[arm][8],op[arm][8]);self.assertEqual(other[arm][9],.4)
        _,proxy=make(events,labels,frame=dict(b,roster=[]))
        self.assertEqual(proxy["8"]["basis"],"prior_issues");self.assertEqual(proxy["0"]["basis"],"none")
        rc=c.Clock("receipt")
        timed=[dict(r,issue=rc.at(u,"issue")) for r,u in zip(events,units)]
        units[5]["received_at"]=units[8]["issued_at"]
        _,check=make(timed,labels,rc)
        self.assertEqual(check["8"]["eligible"],5)
