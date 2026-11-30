"""Explicit future-only adapter for the pinned ANES/E5 workspace."""
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np
import pandas as pd

from .contracts import (CHANGE_ITEMS, CUTOFF, E6_LEDGER, ITEMS, canonical_fold, digest,
                        file_hash, read, require, validate)
from .panel import harmonize
from .storage import cached_risks

ROOT=Path(__file__).resolve().parents[2]
SNAPSHOT_SHA="2eed39bef06a98c442acd9488c13c3b9dd9511e84f8830d3c9244abc355a6114"


def role(component, identifier):
    text=f"humansim_valid/v1.1|split|20261121|{int(component)}|{int(identifier)}"
    u=int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],"big")/2**64
    return "train" if u<.5 else "dev" if u<.7 else "cal" if u<.85 else "final"


def native_id(x):
    return str(int(x))


def block(snapshot,item,name):
    # Access selected columns only. In particular the calibration answer arrays stay unopened.
    with np.load(BytesIO(snapshot.read(item+"_"+name+".npz")),allow_pickle=False) as a:
        permitted={"panel":{"ids","role","fold","h","A","B","T","C","full","transition","transition_half","limited"},
                   "pc":{"id","w","valid","A","B","T"}, "ft":{"ids","is_cal","fold","B"},
                   "fc":{"id","A"},"common":{"ids","E4","E3","fresh","masked_odds","masked_add","panel_uniform",
                   "match_day_panel","match_day_fresh","match_day_age_panel","match_day_age_fresh"}}
        require(permitted[name]<=set(a.files),"missing archived predictor columns")
        return {k:a[k] for k in permitted[name]}


def stamp(seconds):
    if not np.isfinite(seconds) or seconds<0:
        return None
    return datetime.fromtimestamp(float(seconds),timezone.utc).isoformat()


def checked_stata(work):
    path,=(work/"run/upstream/g8_diagnostics/private/inputs").glob("*.dta")
    archive=ROOT/"inputs/official_2024_stata.zip"
    catalog=read(ROOT/"release/G8_HumanSim/sources.json")
    require(file_hash(archive)==catalog["official_2024_stata.zip"]["sha256"],"wrong public survey release")
    with ZipFile(archive) as z:
        name,=[n for n in z.namelist() if n.endswith(".dta")]
        with z.open(name) as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==file_hash(path),"wrong Stata member")
    return path


class NativeAnswers:
    """Only individual nonfinal row offsets are used for outcome reads."""
    def __init__(self,bundle,purposes):
        self.path=checked_stata(Path(bundle["native_work"]))
        self.item=bundle["item"]
        self.purposes=purposes
        admin=pd.read_stata(self.path,columns=["V240001","V240003","V240002c","V240002b","V240108b"],
                            convert_categoricals=False)
        eligible=admin.V240002c.eq(2)&admin.V240003.isin([1,2,3])&admin.V240002b.isin([1,2,4,5])&admin.V240108b.gt(0)
        self.allowed={}
        for ix,r in admin.loc[eligible].iterrows():
            component=int(r.V240003); i=native_id(r.V240001)
            original=role(component,i)
            if original=="final": continue
            population="panel" if component==1 else "fresh"
            name=original if population=="panel" or original=="cal" else "eval"
            self.allowed[i]=(population+"_"+name,int(ix))
        require(admin.V240001.is_unique,"duplicate physical case key")
        with pd.io.stata.StataReader(self.path,convert_categoricals=False) as reader:
            reader.variable_labels()
            self.columns=dict(zip(reader._varlist,reader._dtype.names))
            self.records=np.memmap(self.path,dtype=reader._dtype,mode="r",offset=reader._data_location,
                                   shape=(reader._nobs,))
    def __call__(self,r,purpose):
        require(purpose in self.purposes,"disabled label store")
        name,idx=self.allowed[r["id"]]
        require(name==r["role"] and (name.endswith("_cal")== (purpose=="calibration")),"nonfinal partition mismatch")
        field=ITEMS[self.item][2]
        code=self.records[self.columns[field]][idx].item()
        result={"code":int(code) if code in (1,2) else None}
        if purpose=="evaluation":
            column="V240103b" if name=="fresh_eval" else "V240106b"
            w=float(self.records[self.columns[column]][idx])
            result["weight"]=w if 0<w<1e30 else None
        return result


def prepare(work,e6_ledger,item,population,cache_dir=None,codebook=None):
    from analysis_workspace import analysis_workspace
    from check import validate_work
    work=Path(work).resolve()
    validate_work(ROOT,work)
    snapshot=ROOT/"inputs/G8_E5_frozen_forecasts.zip"
    require(file_hash(snapshot)==SNAPSHOT_SHA,"wrong frozen forecast archive")
    if item=="contact" and population=="fresh":
        require(e6_ledger is not None,"provide the recorded E6 issuance file")
        require(file_hash(e6_ledger)==E6_LEDGER,"wrong E6 issuance commitment")
    path=checked_stata(work)
    with analysis_workspace(work) as (run,prov), ZipFile(snapshot) as z:
        import freeze as old
        assets=old.config()
        try:
            bundle=assemble(assets,old,z,work,path,prov,e6_ledger,item,population,cache_dir,codebook)
            require(bundle["partition_counts"]=={"parent_final":661,"nested_final":298},
                    "released final partition counts differ")
            return bundle
        finally:
            assets.bank.close()


def assemble(a,old,z,work,path,prov,e6_ledger,item,population,cache_dir,codebook):
    from e6_primary import training_cutoffs
    pre=a.df.set_index("V240001",drop=False)
    columns=["V240001","V240003","V240002a","V243008","V243060","V243061","V243062","V243063",
             "V240103c","V240103d","V240106c","V240106d"]
    if population=="panel":columns.extend(cols[2] for cols in CHANGE_ITEMS.values())
    adm=pd.read_stata(path,columns=columns,convert_categoricals=False).set_index("V240001",drop=False)
    # Only historical rows are selected for fitting. A 2024 return is never required.
    frame=a.panel.frame
    historical=frame.loc[frame.V200004.eq(3) & frame.V200011b.gt(0)]
    earlier,later,_=ITEMS[item]
    needed=["V200001","V160001_orig",earlier,later,*a.old.INPUTS.values()]
    rows=a.panel.read(list(dict.fromkeys(needed)),rows=historical.index).set_index("V200001",verify_integrity=True).loc[historical.V200001]
    require(np.array_equal(rows.V160001_orig,historical.V160001_orig),"historical identity mismatch")
    source=dict(person=rows.V160001_orig.to_numpy(int),codes=rows[later].to_numpy(),
                history=old.ep.run.yes(rows[earlier]),weight=historical.V200011b.to_numpy(),
                x=a.old.features(rows,2020).to_numpy())
    sub=a.panel.frame.set_index("V160001_orig").loc[source["person"]]
    sf=old.ep.models.folds(source["person"],1)
    cuts=training_cutoffs(sf,old.ep.run.day_numbers(sub.V203080),source["codes"])
    require(min(cuts)>=0,"unknown historical label cutoff")
    panel=block(z,item,"panel")
    pc=block(z,item,"pc")
    fresh=block(z,item,"ft")
    fc=block(z,item,"fc")
    day_index=pd.Series(old.ep.run.day_numbers(pre.V243052),index=pre.index)
    mode=adm.V240002a
    ids=pre.index[(pre.V240003.isin([2,3]) if population=="fresh" else pre.V240003.eq(1)) & day_index.ge(0)].to_numpy(int)
    rows=pre.loc[ids]
    if population=="fresh":
        persons=-ids
    else:
        persons=a.panel.f24.loc[ids,"V160001_orig"].to_numpy(int)
    rt=dict(person=persons,history=np.full(len(ids),np.nan),x=a.old.features(rows,2024).to_numpy())
    version=prov["e5_evidence_sha256"]
    cutoff=old.json_at(old.OUT/"lock.json")["calibration"][item]["first14_end_exclusive"]
    require(item!="contact" or cutoff==CUTOFF,"changed contact cutoff")
    historic_rates=[]
    for fold in range(5):
        use=(sf!=fold)&np.isin(source["codes"],[1,2])&(source["weight"]>0)
        historic_rates.append(float(np.average(source["codes"][use]==1,weights=source["weight"][use])))
    risks=cached_risks(cache_dir,inputs=[version,SNAPSHOT_SHA,item],encoding=prov["module_sha256"],
        model="boost_7_10",fold=[1,digest(old.ep.models.folds(persons,1).tolist())],ids=ids.tolist(),roster=digest(pd.DataFrame(rt["x"]).astype("string").fillna("<missing>").values.tolist()),
        compute=lambda:old.ep.models.forward_predictions(a,source,rt,"boost_7_10",1)[0]["A"].tolist())
    def common(i):
        m=mode.loc[i]
        pdays=int(day_index.loc[i])
        zone=adm.at[i,"V243008"]
        shifted=stamp((pdays+1)*86400-1+(zone-1)*3600) if pdays>=0 and zone in (1,2,3,4,5,6) else None
        return dict(id=native_id(i),state_profile_at=shifted,mode=int(m) if m in (1,2,3,4,5) else 0,pre_day=pdays,
                    profile_at=stamp((pdays+1)*86400-1) if pdays>=0 else None,
                    age_band=int(old.age_band([pre.at[i,"V241458x"]])[0]))
    roster=[dict(common(i),A=risk,population=population) for i,risk in zip(ids,risks)]
    members=[]
    def entry(i,person,role_name,fold,A,B):
        cal=old.calendar([int(i)],adm)
        t={k:v[0] for k,v in cal.items()}
        def original(field):
            v=adm.at[i,field]
            return None if pd.isna(v) else str(v)
        raw={f:original(f) for f in ("V243060","V243061","V243062","V243063","V243008")}
        raw["basis"]="survey wall-time proxy; state-shift sensitivity, no observed receipt"
        return dict(common(i),survey_clock=raw,person=str(person),role=role_name,fold=int(fold),A=float(A),B=float(B),
                    recruitment=int(pre.at[i,"V240003"]),model_version=version,training_until=int(cuts[fold]),
                    day=int(t["day"]),end_day=int(t["endday"]),issued_at=stamp(t["start"]),completed_at=stamp(t["end"]),
                    state_issued_at=stamp(t["start"]+t["shift"]),state_completed_at=stamp(t["end"]+t["shift"]),
                    state_profile_at=stamp((int(day_index.loc[i])+1)*86400-1+t["shift"]) if day_index.loc[i]>=0 else None)
    pidx={int(i):j for j,i in enumerate(pc["id"])}
    controls=("A","B","T","C","full","transition","transition_half","limited")
    if codebook:
        validate_codebook(codebook)
    def levels(row,wave,comparison=True):
        if codebook is None: return [None,None]
        out=[]
        for key,cols in CHANGE_ITEMS.items():
            field=cols[wave]
            rule=codebook.get(key,{})
            mapping=rule.get("waves",{}).get(field,{}) if (not comparison or rule.get("verified_equivalent")) else {}
            out.append(harmonize(int(row[field]),mapping) if mapping and field in row and pd.notna(row[field]) else None)
        return out
    hist=[]
    if population=="panel":
        fields=[v for q in CHANGE_ITEMS.values() for v in q[:2]]
        historical=a.panel.read(["V160001_orig",*fields],rows=a.panel.frame.index[a.panel.frame.V160001_orig.isin(source["person"])]).set_index("V160001_orig")
        for j,person in enumerate(source["person"]):
            rr=historical.loc[person]
            h=source["history"][j]; y=source["codes"][j]
            hist.append(dict(person=native_id(person),fold=int(sf[j]),from_wave=2016,to_wave=2020,
                             prior_weight=float(source["weight"][j]),h=int(h) if np.isfinite(h) else None,
                             y={1:1,2:0}.get(y),levels=levels(rr,1,False),previous_levels=levels(rr,0)))
    e1={}
    if item=="contact" and population=="panel":
        ix=list(a.bank["qids"]).index(ITEMS[item][-1])
        for part in ("cal","dev","train"):
            e1.update(zip(a.df.loc[a.bank[part+"_ids"],"V240001"],a.bank[part+"_p"][:,ix,0]))
    for j,i in enumerate(panel["ids"]):
        i=int(i)
        if i not in pidx and population!="panel": continue
        p=int(a.panel.f24.at[i,"V160001_orig"]); fold=int(panel["fold"][j])
        name="panel_"+str(panel["role"][j])
        require(name=="panel_"+role(1,i),"panel role differs from parent")
        r=entry(i,p,name,fold,panel["A"][j],panel["B"][j])
        h=panel["h"][j]
        r.update(h=int(h) if np.isfinite(h) else None,panel_controls={k:float(panel[k][j]) for k in controls},
                 from_wave=2020,to_wave=2024)
        if i in e1:r["e1_profile"]=float(e1[i])
        if population=="panel":
            r.update(levels=levels(adm.loc[i],2,False),previous_levels=levels(historical.loc[p],1) if p in historical.index else [None,None])
        if i in pidx:
            k=pidx[i]; r.update(prior_weight=float(pc["w"][k]),valid=bool(pc["valid"][k]))
            for key in ("A","B","T"): r["by_fold_"+key]=pc[key][:,k].tolist()
        members.append(r)
    if population=="fresh":
        fixed={}
        if item=="contact":
            frozen=block(z,item,"common")
            eval_ids=fresh["ids"][~fresh["is_cal"]]
            require(len(set(eval_ids))==len(eval_ids) and np.array_equal(eval_ids,frozen["ids"]),
                    "frozen controls do not cover the assessment roster")
            with np.load(e6_ledger,allow_pickle=False) as e:
                require(np.array_equal(e["ids"],frozen["ids"]) and np.array_equal(e["E4"],frozen["E4"]),"E6 and E5 differ")
                for j,i in enumerate(e["ids"]):
                    fixed[int(i)]={k:float(frozen[k][j]) for k in ("E4","E3","fresh","masked_odds","masked_add","panel_uniform",
                        "match_day_panel","match_day_fresh","match_day_age_panel","match_day_age_fresh")}
                    fixed[int(i)]["E6"]=float(e["balanced"][j])
        cidx={int(i):j for j,i in enumerate(fc["id"])}
        for j,i in enumerate(fresh["ids"]):
            i=int(i); is_cal=bool(fresh["is_cal"][j])
            original=role(pre.at[i,"V240003"],i)
            require(original!="final" and (original=="cal")==is_cal,"fresh role differs from parent")
            r=entry(i,-i,"fresh_cal" if is_cal else "fresh_eval",fresh["fold"][j],fresh["B"][j],fresh["B"][j])
            if i in cidx: r["by_fold_A"]=fc["A"][:,cidx[i]].tolist()
            if i in fixed: r["original_controls"]=fixed[i]
            members.append(r)
    complete=pre.loc[pre.V240108b.gt(0)&pre.V240002c.eq(2)&pre.V240003.isin([1,2,3])&pre.V240002b.isin([1,2,4,5])]
    final=complete.loc[[role(c,i)=="final" for i,c in complete.V240003.items()]]
    known=set().union(*(set(a.df.loc[a.bank[k+"_ids"],"V240001"]) for k in ("train","dev","cal")))
    require(set(complete.index)-known==set(final.index),
            "parent and nested final partition differs from released bank")
    require(set(map(int,(r["id"] for r in members))).isdisjoint(final.index),"parent final overlap")
    if population=="panel":
        book=codebook or {}
        for r in hist+members:
            r["level_dimensions"]=[i for i,k in enumerate(CHANGE_ITEMS) if book.get(k,{}).get("waves")]
            r["change_dimensions"]=[i for i,k in enumerate(CHANGE_ITEMS) if book.get(k,{}).get("verified_equivalent")]
    design=[]
    for i,row in adm.iterrows():
        comp=row.V240003
        if comp not in (1,2,3): continue
        sample="panel" if comp==1 else "fresh"
        tag="V240106" if comp==1 else "V240103"
        psu,stratum=row[tag+"c"],row[tag+"d"]
        if pd.notna(psu) and pd.notna(stratum) and min(psu,stratum)>0:
            design.append(dict(id=native_id(i),sample=sample,psu=native_id(psu),stratum=native_id(stratum)))
    bundle=dict(schema=1,scope="retrospective",release="ANES-20260519",version=version,population=population,
                item=item,cutoff=int(cutoff),roster=roster,members=members,design=design,history=hist,
                partition_counts=dict(parent_final=len(final),nested_final=int(final.V240003.eq(1).sum())),
                historical_rates=historic_rates,
                change_inputs="crosswalk supplied" if codebook else "waiting for harmonized codebook",
                codebook=codebook,native_work=str(work),identity_namespace="G8-person-v1")
    if population=="fresh":
        from .references import attach_native
        attach_native(bundle,source,sf,old.ep.run.day_numbers(sub.V203080),pre,a,old.ep.models,
                      digest(["boost_7_10",prov["module_sha256"]]))
        from .protocol import anes_metadata
        bundle["study_metadata"]=anes_metadata(item,(codebook or {}).get("outcome"))
    validate(bundle)
    return bundle


def validate_codebook(book):
    for family,fields in CHANGE_ITEMS.items():
        if family not in book:continue
        rule=book[family]
        require(set(rule["waves"])==set(fields),"cross-wave identifiers differ")
        categories=[]
        for f in fields:
            spec=rule["waves"][f]
            require(rule.get("wording",{}).get(f) and rule.get("source",{}).get(f),"codebook wording or source missing")
            ranks=[rank for code,rank in sorted(spec.items(),key=lambda kv:int(kv[0]))]
            require(ranks and all(int(code)>0 for code in spec) and
                    all(type(rank) is int for rank in ranks) and len(set(ranks))==len(ranks) and
                    (ranks==sorted(ranks) or ranks==sorted(ranks,reverse=True)),"invalid ordered scale")
            categories.append(set(ranks))
        if rule.get("verified_equivalent"):
            require(all(s==categories[0] for s in categories),"incompatible cross-wave level scales")

def inference_design(bundle):
    """Read survey-weight eligibility after the issuance commitment, including domain outsiders."""
    path=checked_stata(Path(bundle["native_work"]))
    cols=["V240001","V240003",*[p+s for p in ("V240103","V240106") for s in "bcd"]]
    frame=pd.read_stata(path,columns=cols,convert_categoricals=False)
    roster={r["id"] for r in bundle["roster"]}
    design=[]
    for values in frame.itertuples(index=False,name=None):
        i,component,*fields=values
        if component not in (1,2,3):continue
        sample="panel" if component==1 else "fresh"
        if bundle["population"]=="panel" and sample!="panel":continue
        w,psu,h=fields[3:] if sample=="panel" else fields[:3]
        identifier=native_id(i)
        positive=pd.notna(w) and 0<w<1e30
        if positive:
            require(pd.notna(psu) and pd.notna(h) and min(psu,h)>0,
                    "positive-weight survey unit has no PSU or stratum")
        in_domain=positive or identifier in roster
        if in_domain and pd.notna(psu) and pd.notna(h) and min(psu,h)>0:
            design.append(dict(id=identifier,sample=sample,stratum=native_id(h),psu=native_id(psu)))
    return design
