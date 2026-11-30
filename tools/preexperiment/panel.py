"""Historical transition fits. Fold membership follows the original person over waves."""
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .contracts import canonical_fold, require, Clock, validate_training_clock
from .residual import offset, shift
from .forecast import mature, features, member_mass
from e6_primary import balance


def harmonize(code, mapping):
    # The study-specific codebook maps higher scores to higher interest/attention.
    return mapping.get(str(code)) if mapping else None


def predictors(row, family):
    h=row.get("h")
    if h not in (0,1):
        return None
    v=[1.-h,float(h)]
    levels=row.get("levels",[None,None])
    dims=row.get("level_dimensions",[0,1])
    if not dims or any(levels[i] is None for i in dims):
        return None
    v.extend(levels[i] for i in dims)
    if family!="level":
        past=row.get("previous_levels",[None,None])
        changes=row.get("change_dimensions",dims)
        if not changes or any(past[i] is None for i in changes):
            return None
        signs=[np.sign(levels[i]-past[i]) for i in changes]
        change=[float(s==k) for s in signs for k in (-1,1)]
        v.extend(change)
        if family=="interaction":
            v.extend(h*x for x in change)
    return v


def ridge_fit(rows, family, ridge):
    x=[]; y=[]; w=[]
    for r in rows:
        vec=predictors(r,family)
        if vec is not None and r["y"] in (0,1) and r["prior_weight"]>0:
            x.append(vec); y.append(r["y"]); w.append(r["prior_weight"])
    if len(set(y))<2 or not any(row[0] for row in x) or not any(row[1] for row in x):
        return None
    x,y,w=map(np.asarray,(x,y,w))
    w=w/w.sum()
    penalty=np.full(x.shape[1],ridge)
    penalty[:2]=1e-8
    def objective(beta):
        eta=x@beta
        return (w@(np.logaddexp(0,eta)-y*eta)+.5*(penalty*beta)@beta,
                x.T@(w*(expit(eta)-y))+penalty*beta)
    fit=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    return fit.x if fit.success else None


def nested_model(rows, family):
    folds=sorted({r["fold"] for r in rows})
    candidates=[]
    for ridge in (.001,.01,.1):
        errors=[]; weights=[]
        for inner in folds:
            beta=ridge_fit([r for r in rows if r["fold"]!=inner],family,ridge)
            if beta is None:
                continue
            for r in rows:
                vec=predictors(r,family)
                if r["fold"]==inner and vec is not None and r["y"] in (0,1) and r["prior_weight"]>0:
                    eta=vec@beta
                    errors.append(np.logaddexp(0,eta)-r["y"]*eta)
                    weights.append(r["prior_weight"])
        if errors:
            candidates.append((np.average(errors,weights=weights),-ridge))
    if not candidates:
        return None
    return ridge_fit(rows,family,-min(candidates)[1])


def panel_issue(bundle,bank,clock=Clock(),multipliers=None,fixed_roster=False):
    require(bundle["population"]=="panel","use a separate panel population and roster")
    masses=multipliers or {}
    history=bundle["history"]
    require(len({r["person"] for r in history})==len(history), "duplicate training person")
    for r in history:
        require(r["from_wave"]==2016 and r["to_wave"]==2020 and r["fold"]==canonical_fold(r["person"]),
                "historical wave or person fold differs")
    members=bundle["members"]
    validate_training_clock(members,clock)
    for r in members:
        require(r["fold"]==canonical_fold(r["person"]) and r["from_wave"]==2020 and r["to_wave"]==2024,
                "target wave or person fold differs")
    @lru_cache(None)
    def fit(excluded):
        train=[r for r in history if r["fold"] not in excluded and r["h"] in (0,1)
               and r["y"] in (0,1) and r["prior_weight"]>0]
        return {f:nested_model(train,f) for f in ("level","change","interaction")}
    def predict(r,excluded):
        old=r["panel_controls"]
        h=r.get("h")
        names=("A","B","T","C","full","transition","transition_half","limited")
        require(all(k in old for k in names),"missing frozen panel controls")
        preds={k:old[k] if h in (0,1) else old["A"] for k in names}
        e1=r.get("e1_profile")
        if e1 is not None:
            preds["E1_A"]=e1
            preds["E1_B"]=e1+.28210687083664526*(h-e1) if h in (0,1) else e1
            preds["E2_A_intercept"]=shift(e1,.06403979)
            preds["E2_B_intercept"]=shift(preds["E1_B"],-.0000528136)
        models=fit(tuple(sorted(excluded)))
        for family in ("level","change","interaction"):
            x=predictors(r,family)
            fallback="B" if family=="level" else "level"
            preds[family]=float(expit(x@models[family])) if x is not None and models[family] is not None else preds[fallback]
        return preds
    def available(row):
        return clock.known(row,clock.at(row,"issue")) and (clock.kind!="intersection" or
            Clock("state_time").known(row,Clock("state_time").at(row,"issue")))
    cal=[r for r in members if r["role"]=="panel_cal" and r.get("prior_weight",0)>0 and available(r)]
    roster=bundle["roster"]
    result=[]
    for r in members:
        if r["role"] not in ("panel_dev","panel_train","panel_cal"):
            continue
        fold=r["fold"]
        now=clock.at(r,"issue")
        pred=predict(r,{fold})
        refs=mature(cal,now,clock,bank,masses,r)
        w=[j["prior_weight"]*j["mass"] for j in refs]
        y=[j["y"] for j in refs]
        roster_rows=[j for j in roster if clock.known(j,now) and
                     (clock.kind!="intersection" or Clock("state_time").known(j,Clock("state_time").at(r,"issue"))) and
                     (fixed_roster or member_mass(j,masses)>0)]
        balanced=w
        if roster_rows and refs:
            target=np.average(features(roster_rows),axis=0,weights=None if fixed_roster else
                              [member_mass(j,masses) for j in roster_rows])
            balanced=balance(features(refs,fold),np.asarray(w),target)[0]
        for name in ("B","interaction"):
            base=[]
            for j in refs:
                if name=="B":
                    base.append(j["by_fold_B"][fold])
                else:
                    reference = dict(j, panel_controls={**j["panel_controls"], "B":j["by_fold_B"][fold],
                                                       "A":j["by_fold_A"][fold]})
                    base.append(predict(reference,{fold,j["fold"]})[name])
            d=offset(base,y,w)[0]
            pred[name+"_residual"]=shift(pred[name],d)
            pred[name+"_residual_roster"]=shift(pred[name],offset(base,y,balanced)[0])
        known=available(r)
        if not known:
            pred=dict.fromkeys(pred)
        result.append(dict(id=r["id"],person=r["person"],role=r["role"],fold=fold,
                           day=r["day"],issue=now,mode=r["mode"] if known else 0,h=r.get("h"),item=bundle["item"],
                           model_version=r["model_version"],training_until=r["training_until"],pred=pred,
                           archival_comparators=[k for k in pred if k.startswith(("E1_","E2_"))],
                           reason=None if known else "missing_issue_or_profile",h_fallback=r["h"] not in (0,1),level_fallback=predictors(r,"change") is None,
                           roster_n=len(roster_rows),ref_n=len(refs),last_panel=max((j["arrival"] for j in refs),default=None)))
    return result
