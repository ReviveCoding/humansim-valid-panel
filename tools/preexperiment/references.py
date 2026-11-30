"""Cross-fitted historical risk inputs and as-of E4/E6 issuance for fresh references."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import math

import numpy as np
import pandas as pd
import e6_primary
from .contracts import digest, probability
from .residual import offset, shift

VERSION="historical-exclude-calibrator-and-evaluator-v1"


def fold_key(*folds):
    return ",".join(map(str,sorted(set(folds))))


def has_pair_source(bundle):
    models=bundle.get("reference_models",{})
    for row in bundle["members"]:
        if row["role"]!="fresh_cal":
            continue
        for fold in range(5):
            excluded=sorted({row["fold"],fold})
            key=fold_key(*excluded)
            spec=models.get(key,{})
            if (len(excluded)==2 and key in row.get("pair_inputs",{}) and spec.get("excluded")==excluded
                    and all(spec.get(k) for k in ("training_hash","data_version","model_version"))
                    and type(spec.get("training_until")) is int):
                return True
    return False


def fit_inputs(source, source_folds, days, targets, old, models, data_version, model_version):
    """Use the archived learner and calibration functions on explicitly reduced training sets.

    Targets are (row, own fold, features, previous answer, requested exclusion sets).
    Panel probabilities and roster risks also omit their own historical fold.
    """
    x,codes,h,w=(source[k] for k in ("x","codes","history","weight"))
    y=np.where(codes==1,1.,np.where(codes==2,0.,np.nan))
    groups=defaultdict(list)
    for row,own,features,history,requests in targets:
        for exc in sorted({tuple(sorted({*folds,own})) for folds in requests}):
            groups[exc].append((row,features,history))
    @lru_cache(None)
    def model(exc):
        keep=~np.isin(source_folds,exc)
        return old.fit_one(x[keep],codes[keep],w[keep],"boost_7_10",2)
    data=pd.DataFrame(x).assign(person=source["person"],code=codes,history=h,weight=w,day=days)
    row_hash=pd.util.hash_pandas_object(data,index=False).to_numpy()
    registry={}
    for exc,group in sorted(groups.items()):
        keep=~np.isin(source_folds,exc)
        valid=keep & np.isfinite(y) & (w>0)
        key=fold_key(*exc)
        if len(set(source_folds[valid]))<2 or (days[valid]<0).any():
            registry[key]={"unavailable":"insufficient_dated_training_folds","excluded":list(exc)}
            continue
        try:
            inner_raw=np.full(len(x),np.nan)
            for fold in np.unique(source_folds[keep]):
                inner=source_folds==fold
                inner_raw[inner]=old.predict(model(tuple(sorted((*exc,int(fold))))),x[inner])[:,0]
            pars=models.fit_adjustments(inner_raw[keep],h[keep],y[keep],w[keep])
            raw=old.predict(model(exc),np.array([v for _,v,_ in group]))[:,0]
            fitted=models.predict_adjustments(raw,np.array([v for _,_,v in group]),pars)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc_info:
            registry[key]=dict(unavailable="historical_fit_failed",excluded=list(exc),
                               error_type=type(exc_info).__name__)
            continue
        registry[key]=dict(excluded=list(exc),training_until=int(days[valid].max()),data_version=data_version,
                           model_version=model_version,training_hash=digest(row_hash[keep].tolist()))
        for (row,_,_),a,b in zip(group,fitted["A"],fitted["B"]):
            if probability(float(a)) and probability(float(b)):
                row.setdefault("pair_inputs",{})[key]=[float(a),float(b)]
            else:
                row.setdefault("pair_failures",{})[key]="invalid_pair_probability"
    return registry


def attach_native(bundle,source,folds,days,pre,assets,models,model_version):
    targets=[]
    pairs=list(combinations(range(5),2))+[(i,) for i in range(5)]
    for rows in (bundle["members"],bundle["roster"]):
        group=[r for r in rows if r.get("role") in (None,"fresh_cal","panel_cal")]
        if not group:
            continue
        features=assets.old.features(pre.loc[[int(r["id"]) for r in group]],2024).to_numpy()
        for r,x in zip(group,features):
            own=r["fold"] if "fold" in r else int(models.folds(np.array([-int(r["id"])]),1)[0])
            r["risk_fold"]=own
            requests=[(own,i) for i in range(5)] if r.get("role")=="fresh_cal" else pairs
            targets.append((r,own,x,r["h"] if r.get("h") is not None else np.nan,requests))
    bundle["reference_models"]=fit_inputs(source,folds,days,targets,assets.old,models,
                                           bundle["version"],model_version)


def reconstruct(bundle,target,fold,now,mode,panel,roster):
    """roster contains only profiles known at the calibrator's issue, with replicate mass."""
    j=target["fold"]
    models=bundle.get("reference_models",{})
    lineage={}
    def risk(row):
        key=fold_key(j,fold,row["fold"] if "fold" in row else row.get("risk_fold",-1))
        spec=models.get(key)
        values=row.get("pair_inputs",{}).get(key)
        if spec and spec.get("unavailable"):
            raise LookupError(spec["unavailable"])
        if not spec or values is None:
            raise LookupError(row.get("pair_failures",{}).get(key,"missing_pair_input"))
        if (spec.get("excluded")!=[int(f) for f in key.split(",")] or
                type(spec.get("training_until")) is not int or
                not all(spec.get(k) for k in ("training_hash","model_version","data_version"))):
            raise LookupError("unverified_pair_model")
        if not 0<=spec["training_until"]<math.floor(now):
            raise LookupError("pair_training_cutoff")
        if len(values)!=2 or not all(probability(p) for p in values):
            raise LookupError("invalid_pair_probability")
        lineage[key]=spec
        return values
    try:
        a,base=risk(target)
        inputs=[risk(r) for r in panel]
        panel_mass=[r["mass"]*r["prior_weight"] for r in panel]
        labels=[r["y"] for r in panel]
        pred=[b for _,b in inputs]
        q0=shift(base,offset(pred,labels,panel_mass)[0])
        q1=q0
        balance_inputs=[]
        if mode==2 and roster and panel:
            risks=[risk(r)[0] for r,w in roster]
            rx=e6_primary.profile([r["age_band"] for r,w in roster],[r["mode"] for r,w in roster],risks)
            goal=np.average(rx,axis=0,weights=[w for r,w in roster])
            px=e6_primary.profile([r["age_band"] for r in panel],[r["mode"] for r in panel],[v[0] for v in inputs])
            balanced=e6_primary.balance(px,np.asarray(panel_mass),goal)[0]
            q1=shift(base,offset(pred,labels,balanced)[0])
            balance_inputs=[(r["id"],r["age_band"],r["mode"],q,w) for (r,w),q in zip(roster,risks)]
    except LookupError as exc:
        return {"unavailable":str(exc.args[0])}
    return dict(id=target["id"],calibrator_fold=j,target_fold=fold,as_of=now,method=VERSION,
                training_until=max(m["training_until"] for m in lineage.values()),A=a,F0=q0,F1=q1,
                model_hash=digest(lineage),models=sorted(lineage),data_version=bundle["version"],
                calibration_hash=digest([mode,[base,a],[(r["id"],r["arrival"],r["age_band"],r["mode"],v,y,w)
                    for r,v,y,w in zip(panel,inputs,labels,panel_mass)],balance_inputs]))
