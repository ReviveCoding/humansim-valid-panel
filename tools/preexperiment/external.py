"""Portable E4 on the two archived external cohorts. Evaluation codes are read by key only."""
from datetime import date
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .contracts import Clock, file_hash, read, require, validate
from .residual import offset, shift

FILES = {"anes_gss_2020.zip": ("anes_timeseries_2020_gss_stata_20220408.dta","anes_timeseries_2020_gss_stata_20220408.dta"),
         "gss_panel20.zip": ("gss2020panel_r1a.dta","gss_panel20.dta"),
         "gss2014.zip": ("GSS2014.dta","gss2014.dta"), "gss2024.zip": ("2024/GSS2024.dta","gss2024.dta")}
TARGET = {"joint2020": ("anes_gss_2020.zip","V200001","V200017b"),"gss2024": ("gss2024.zip","id","wtssps")}
CODES = {"joint2020":{"contact":"V202034","protest":"V202025","petition":"V202026"},
         "gss2024":{"contact":"modelobby","protest":"modeprot","petition":"modepet"}}


def checked(directory, archive):
    root=Path(__file__).resolve().parents[2]
    source=directory/archive
    ref=read(root/"release/G8_HumanSim/sources.json")[archive]["sha256"]
    require(file_hash(source)==ref,"external archive commitment differs")
    name,local=FILES[archive]
    with ZipFile(source) as z, z.open(name) as stream:
        sha=hashlib.file_digest(stream,"sha256").hexdigest()
    target=directory/local
    require(file_hash(target)==sha,"external Stata data differ from release")
    return target


def split(dataset,i):
    return int.from_bytes(hashlib.sha256(f"g8-e4-ext-cal-v1|{dataset}|{int(i)}".encode()).digest(),"big")%5==0


def prepare(work,directory,dataset,item):
    import sys
    from analysis_workspace import analysis_workspace
    directory=directory.resolve()
    files=["gss2014.zip",TARGET[dataset][0]]
    if dataset=="joint2020":files.append("gss_panel20.zip")
    for name in files:checked(directory,name)
    with analysis_workspace(work) as (run,provenance):
        sys.path.insert(0,str(run/"e4/code"))
        import external as archive
        archive.WORK=directory
        expected=read(archive.OUT/"external_results.json")[dataset]["items"][item]
        reference={rule:{"B":expected["base"],"E3":v["scores"]["E3"],"E4":v["scores"]["odds"]}
                   for rule,v in expected["timing"].items() if rule in archive.RULES}
        enc,models,_=archive.train()
        _,_,_,x,frame,ids,cal,start,end,_,outside,missing=archive.views(dataset)
        model,prior=models[item]
        q=model.predict_proba(enc.transform(x))[:,1]
        version=provenance["module_sha256"]["e4/code/external.py"]
        members=[]
        for i,p,c,t,last in zip(ids,q,cal,start,end):
            require(bool(c)==split(dataset,i),"external role mismatch")
            person=f"{dataset}/{int(i)}"
            members.append(dict(id=person,person=person,fold=0,role="fresh_cal" if c else "fresh_eval",
                model_version=version,training_until=(date(2014,12,31)-date(1970,1,1)).days,
                day=int(t),end_day=int(last),mode=0,pre_day=None,age_band=0,A=float(p),B=float(p)))
        design=[dict(id=f"{dataset}/{int(i)}",sample=dataset,psu=str(psu),stratum=str(h))
                for i,psu,h in frame.itertuples(index=False,name=None)]
        bundle=dict(schema=1,scope="retrospective",population="external",item=item,version=version,release=dataset,
                    external_directory=str(directory),external_dataset=dataset,external_prior=float(prior),
                    archived_summary=reference,cutoff=int(min(end[cal])+14),members=members,roster=[],design=design,history=[],
                    outside_clock_or_weight=outside,missing_start=missing,
                    profile_timing="earlier_wave" if dataset=="joint2020" else "contemporaneous",
                    portability="structural comparison with item-specific GSS2014 fit")
        validate(bundle)
        return bundle


class ExternalAnswers:
    def __init__(self,bundle,purposes):
        self.dataset=bundle["external_dataset"]
        self.purposes=purposes
        archive,ident,self.weight=TARGET[self.dataset]
        path=checked(Path(bundle["external_directory"]),archive)
        ids=pd.read_stata(path,columns=[ident],convert_categoricals=False)[ident]
        require(ids.is_unique,"duplicate external identity")
        self.offsets={int(i):k for k,i in enumerate(ids)}
        with pd.io.stata.StataReader(path,convert_categoricals=False) as reader:
            reader.variable_labels()
            self.fields=dict(zip(reader._varlist,reader._dtype.names))
            self.records=np.memmap(path,dtype=reader._dtype,mode="r",offset=reader._data_location,shape=(reader._nobs,))
        self.code=CODES[self.dataset][bundle["item"]]

    def __call__(self,row,purpose):
        ds,i=row["id"].split("/")
        cal=split(self.dataset,i)
        require(ds==self.dataset and purpose in self.purposes and cal==(purpose=="calibration") and
                row["role"]==("fresh_cal" if cal else "fresh_eval"),"external role mismatch")
        ix=self.offsets[int(i)]
        raw=self.records[self.fields[self.code]][ix].item()
        codes={1:1,2:2} if ds=="joint2020" else {1:1,2:1,3:1,4:2}
        rec=dict(code=codes.get(raw))
        if not cal:rec["weight"]=float(self.records[self.fields[self.weight]][ix])
        return rec


def issue(bundle,bank,clock=Clock(),factors=None):
    from .forecast import mature
    require(clock.kind=="day","external release supports a date proxy only")
    masses=factors or {}
    cal=[r for r in bundle["members"] if r["role"]=="fresh_cal"]
    output=[]
    for r in bundle["members"]:
        if r["role"]!="fresh_eval":continue
        now=clock.at(r,"issue")
        group=mature(cal,now,clock,bank,masses)
        ys=[j["y"] for j in group]; w=[j["mass"] for j in group]
        d,reason,n=offset([j["B"] for j in group],ys,w)
        additive=n/(20+n)*(np.average(ys,weights=w)-bundle["external_prior"]) if ys else 0.
        b=r["B"]
        pred=dict(B=b,E3=float(np.clip(b+additive,0,1)),E4=shift(b,d),F0=shift(b,d))
        output.append(dict(id=r["id"],person=r["person"],day=r["day"],fold=0,mode=0,role=r["role"],
                           item=bundle["item"],pred=pred,ref_n=len(group),issue=now,original_controls={},
                           last_panel=None,adjustment={"E4":{"reason":reason}},training_until=r["training_until"]))
    return output


def verify_scores(bundle, clock, table):
    """Compare the independent score to published external controls at their recorded precision."""
    from .verification import compare
    label={0:"day",1:"lag1",7:"lag7"}.get(clock.lag)
    reference=bundle.get("archived_summary",{}).get(label)
    if clock.kind!="day" or not reference:
        return {"status":"no_registered_reference"}
    columns={"n_used":"n","yes":"yes","observed_pct":"obs_pct","predicted_pct":"pred_pct",
             "signed_pp":"signed_pp","abs_pp":"abs_pp","brier":"brier","boundary_wrong":"certain_wrong"}
    for arm in ("B","E3","E4"):
        score=table[arm]
        compare([score[k] for k in columns],[reference[arm][k] for k in columns.values()],
                [0,0,2e-7,2e-7,2e-7,2e-7,2e-9,0])
        recorded=reference[arm]["raw_logloss"]
        if recorded is None:
            require(score["boundary_wrong"]>0 and score["logloss"]=="Infinity","external boundary log loss mismatch")
        else:
            compare([score["logloss"]],[recorded],[2e-8])
    return {"status":"matched","arms":["B","E3","E4"],"timing":label}
