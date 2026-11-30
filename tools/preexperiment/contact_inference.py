"""Joint delete-PSU inference for the locked family using verified shared components."""
from pathlib import Path
import multiprocessing as mp
import os
import time
import numpy as np

from . import contact_policy as policy, inference
from .contracts import AnswerBank,Clock,binary,digest,file_hash,freeze,read,require,scientific_version,thaw
from .scoring import PERIOD_RULE

_CONTEXT=None
ARMS=policy.inference_arms()
DOMAINS=("full","selection_four")
FIELDS=("brier","predicted_pct","early_predicted_pct","late_predicted_pct")
BASE=("observed_pct","early_observed_pct","late_observed_pct","early_mass")


class Family:
    def __init__(self,bundle,scored,issued,att,adapter,directory):
        from .anes import inference_design
        self.path=Path(directory)
        self.bundle=bundle; self.issued=issued; self.scored=scored
        self.bank=AnswerBank(bundle,adapter)
        self.bank.verify_calibration(scored["calibration_commitment"])
        self.clock=Clock(**issued["clock"])
        require(self.clock==Clock() and bundle["scope"]=="retrospective" and bundle["contact_policy"]==policy.rules(),"unexpected contact policy or clock")
        require(scored["software"]==issued["software"]==scientific_version() and digest(issued)==att["issue_hash"]==scored["issue_hash"]
                and att["source"]==scored["source"]==issued["source"]==digest(bundle),"issuance or software mismatch")
        require(att["plans_hash"]==digest(scored["selection_plans"]) and all(att["checks"][a]==dict(reproduced=True,asof_verified=True)
                for a in [*policy.extra_counts(),"F0","F1","F3","F3_common"]),"unattested candidate")
        spec=thaw(self.path/"component-spec.json")
        self.component_config=digest(spec)
        parent=bundle["policy_parent"]
        require(spec["inputs"]=={k:parent[n] for k,n in (("bundle","bundle_hash"),("issued","issue_hash"),
                 ("checks","attestation_hash"),("scored","score_hash"))} and spec["source"]==parent["historical_software"] and
                 spec["component_code"]==[file_hash(self.path/f) for f in ("components.py","component_replay.py")] and
                 spec["columns"]==["F0","F1","F3","panel_offset","mode_offset","raw_fresh_offset"] and spec["scope"]=="joint",
                 "incompatible historical component checkpoint specification")
        self.frame=inference_design(bundle)
        require(digest(self.frame)==spec["frame"]==digest(thaw(self.path/"design.json")),"design differs")
        members=[r for r in bundle["members"] if r["role"] in ("fresh_eval","fresh_cal")]
        index={r["id"]:r for r in issued["rows"]}
        rows=[index[u["id"]] for u in members]
        answers={}
        for u in members:
            if u["role"]=="fresh_cal" and u["id"] in self.bank.committed_calibrators:
                y=binary(self.bank.get(u,"calibration"))
                if y is not None:answers[u["id"]]=y
        self.layout=policy.PolicyLayout(bundle,self.clock,rows,answers)
        require(digest(self.layout.ids)==spec["target_order"] and digest(self.layout.cal_ids)==spec["cal_order"],"component row order differs")
        self.scores=scored["score_rows"]
        self.ids=[r["id"] for r in self.scores]
        positions={i:k for k,i in enumerate(self.layout.ids)}
        self.indices=np.array([positions[i] for i in self.ids])
        self.y=np.array([r["y"] for r in self.scores],float)
        self.w=np.array([r["w"] for r in self.scores],float)
        self.early=np.array([r["day"]<bundle["cutoff"] for r in self.scores])
        blocks=scored["selection_plans"][PERIOD_RULE]["blocks"]
        dates=set(d for block in blocks for d in block)
        self.domains=[np.ones(len(self.y),bool),np.array([r["day"] in dates for r in self.scores])]
        self.config=digest(dict(components=self.component_config,software=scientific_version(),source=digest(bundle),
             issue=digest(issued),checks=digest(att),scored=digest(scored),rule=policy.rules(),columns=[ARMS,FIELDS,BASE,DOMAINS],
             blocks=blocks,comparisons=policy.comparisons(),frame=spec["frame"]))
        self.dest=self.path/("family-"+self.config[:16])
        self.dest.mkdir(mode=0o700,exist_ok=True)
        groups=inference.replicate_design(self.frame)
        self.jobs=[]; self.batches=[]
        for units in groups.values():
            m=len(units); start=len(self.jobs)
            self.jobs.extend({i:0. if u==deleted else m/(m-1) for u,ids in units.items() for i in ids} for deleted in units)
            for a in range(start,len(self.jobs),24):self.batches.append(list(range(a,min(a+24,len(self.jobs)))))
        require(len(self.jobs)==2210,"unexpected reference design")

    def load(self,i,factors):
        label="point" if i<0 else f"{i:04d}"
        dest=self.path/"components"/(label+".npz"); receipt=dest.with_suffix(".json")
        require(receipt.is_file(),"missing required component "+label)
        rec=thaw(receipt)
        require(rec["index"]==i and rec["config"]==self.component_config and rec["factor"]==digest(factors)
                and rec["file"]==file_hash(dest),"incompatible replicate checkpoint")
        with np.load(dest,allow_pickle=False) as archive:
            return archive["values"],archive["q"]

    def predictions(self,values,pairs,fac):
        p,_=self.layout.evaluate(values,pairs,fac)
        p.update(B=self.layout.B,F0=values[:,0],F1=values[:,1],F3=values[:,2])
        return np.column_stack([p[a] for a in ARMS])

    def moments(self,prob,fac):
        p=prob[self.indices]
        w=self.w*np.fromiter((fac.get(i,1.) for i in self.ids),float)
        result=[]
        for domain in self.domains:
            masks=[domain,domain&self.early,domain&~self.early]
            means=[]; responses=[]; sizes=[]
            for mask in masks:
                used=mask&np.isin(self.y,(0,1))&np.isfinite(w)&(w>0)
                require(used.any() and np.isfinite(p[used]).all(),"missing common development contribution")
                mass=w[used];sizes.append(mass.sum());mass=mass/mass.sum()
                means.append(100*(mass@p[used]))
                responses.append(100*float(mass@self.y[used]))
                if len(means)==1:
                    brier=mass@((p[used]-self.y[used,None])**2)
            result.extend([*responses,sizes[1]/sizes[0],*np.stack([brier,*means],axis=1).ravel()])
        return np.array(result)

    def checkpoint(self,i):
        fac=self.jobs[i]; target=self.dest/f"{i:04d}.json"
        if target.exists():
            r=thaw(target)
            require(r["index"]==i and r["config"]==self.config and r["factor"]==digest(fac),"incompatible family checkpoint")
            return
        v,q=self.load(i,fac)
        stats=self.moments(self.predictions(v,q,fac),fac)
        freeze(target,dict(index=i,factor=digest(fac),config=self.config,statistics=stats.tolist()))

    def verify_native(self,i):
        from .workflow import predictions
        fac={} if i<0 else self.jobs[i]
        v,q=self.load(i,fac); fast=self.predictions(v,q,fac)
        native=self.issued["rows"] if i<0 else predictions(self.bundle,self.bank,self.clock,fac)
        rows={r["id"]:r for r in native}
        canonical=np.array([[rows[k]["pred"][a] for a in ARMS] for k in self.layout.ids],float)
        require(np.isfinite(canonical).all(),"undefined reference checks on native release")
        errors=np.max(abs(fast-canonical),axis=0)
        pair=np.array([[rows[k]["pair_issues"][str(f)]["F1"] for f in range(5)] for k in self.layout.cal_ids])
        require(np.max(abs(q-pair))<=1e-12 and max(errors)<=1e-10,"native joint reissue differs at replicate "+str(i))
        return dict(index=i,rows=len(rows),max_abs_by_arm=dict(zip(ARMS,errors.tolist())),
                    pair_max=float(np.max(abs(q-pair))),factor=digest(fac))

    def summarise(self):
        seq=iter(range(len(self.jobs)))
        point_probs=np.array([[r["pred"][a] for a in ARMS] for r in self.scores])
        padded=np.full((len(self.layout.ids),len(ARMS)),np.nan);padded[self.indices]=point_probs
        def lookup(fac):
            if not fac:return self.moments(padded,{})
            i=next(seq);record=thaw(self.dest/f"{i:04d}.json")
            require(record["config"]==self.config and record["factor"]==digest(fac) and record["index"]==i,"checkpoint order differs")
            return record["statistics"]
        point,cov,df,counts=inference.jackknife(self.frame,lookup)
        require(next(seq,None) is None and df==2079 and np.isfinite(cov).all(),"incomplete family covariance")
        contrasts={}
        for di,domain in enumerate(DOMAINS):
            base=di*(len(BASE)+len(FIELDS)*len(ARMS))
            def column(i):
                row=np.zeros(len(point));row[base+i]=1
                return row
            O,E,L,M=(column(k) for k in range(4))
            table={}
            for arm,ref in policy.comparisons():
                def fields(a):return [column(len(BASE)+len(FIELDS)*ARMS.index(a)+k) for k in range(4)]
                b,p,e,l=fields(arm);rb,rp,re,rl=fields(ref)
                trans=np.array([b-rb,rp-O,p-rp,re-E,e-re,rl-L,l-rl,M,O,p,rp,p-O])
                pts=trans@point
                ci=inference.intervals(pts,trans@cov@trans.T,df)
                az=lambda h,k:abs(h+k)-abs(h)
                early=az(pts[3],pts[4]);late=az(pts[5],pts[6])
                table[arm+"-"+ref]=dict(delta_brier=pts[0],delta_abs_pp=az(pts[1],pts[2]),
                    delta_T=pts[7]*early+(1-pts[7])*late,delta_late_abs_pp=late,**ci)
            contrasts[domain]=table
        return dict(df=df,psu_repeats=counts,coordinates=dict(domains=DOMAINS,arms=ARMS,fields=FIELDS,base=BASE),
                    point=point.tolist(),covariance=cov.tolist(),contrasts=contrasts)

def _batch(indices):
    for i in indices:_CONTEXT.checkpoint(i)
    return len(indices)


def family(bundle,scored,issued,att,adapter,directory):
    global _CONTEXT
    ctx=Family(bundle,scored,issued,att,adapter,directory)
    _CONTEXT=ctx
    checks=[ctx.verify_native(-1)]
    roles={r["id"]:r["role"] for r in bundle["members"]}
    picked={}
    for i,fac in enumerate(ctx.jobs):
        tags={roles.get(k) for k,v in fac.items() if v==0}
        if "panel_cal" in tags:picked.setdefault("panel",i)
        if {"fresh_cal","fresh_eval"}<=tags:picked.setdefault("shared_fresh",i)
    require(len(picked)==2,"no shared fresh and panel validation clusters")
    workers=int(os.environ.get("G8_POLICY_JOBS","12"))
    require(1<=workers<=len(os.sched_getaffinity(0)),"worker count outside allowed CPUs")
    with mp.get_context("fork").Pool(workers) as pool:
        done=0
        for n in pool.imap_unordered(_batch,ctx.batches):
            done+=n
            print(f"joint family {done}/{len(ctx.jobs)}",file=__import__("sys").stderr,flush=True)
    for i in picked.values():checks.append(ctx.verify_native(i))
    result=ctx.summarise()
    result.update(stage="contact_family_inference",scope="joint",software=scientific_version(),config=ctx.config,
        source=digest(bundle),issued=digest(issued),score=digest(scored),attest=digest(att),rules=digest(policy.rules()),
        native_replay_checks=checks,component_config=ctx.component_config,workers=workers,seed=None)
    return result
