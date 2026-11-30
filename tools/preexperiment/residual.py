"""Strictly past residuals, progress kernels and prequential movement selection."""
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from .contracts import probability


def kish(w):
    w = np.asarray(w, float)
    return float(w.sum()**2 / (w @ w)) if len(w) and w @ w > 0 else 0.


def shift(q, delta):
    if delta == 0 or q in (0, 1):
        return float(q)
    return float(expit(logit(q) + delta))


def offset(ref, labels, weights):
    if not len(ref):
        return 0., "empty", 0.
    q, y, w = map(lambda a: np.asarray(a, float), (ref, labels, weights))
    if not all(np.isfinite(a).all() for a in (q,y,w)) or (w < 0).any() or not w.sum():
        return 0., "nonfinite_or_weight", 0.
    n = kish(w)
    if ((q <= 0) | (q >= 1)).any():
        return 0., "reference_boundary", n
    w = w / w.sum()
    target = (20 * (w @ q) + n * (w @ y)) / (20+n)
    logits = logit(q)
    def equation(d):
        return float(w @ expit(logits+d) - target)
    try:
        bound = max(60., float(np.max(np.abs(logits)))+50.)
        d = brentq(equation,-bound,bound,xtol=1e-13)
        if abs(equation(d)) <= 1e-10:
            return float(d), "ok", n
    except (ArithmeticError, ValueError, RuntimeError):
        pass
    return 0., "solve_failed", n


def progress(refs, now, target_risks):
    if not refs or not len(target_risks):
        return None
    w = [j["mass"] for j in refs]
    src = np.average(np.eye(3)[[j["band"] for j in refs]],axis=0,weights=w)
    return (math.log2(1+kish(w)), now-max(j["arrival"] for j in refs),
            float(np.abs(src-target_risks).sum()/2))


def kernel_weights(refs, now, state, kernel):
    ages = np.array([now-j["arrival"] for j in refs])
    base = np.array([j["mass"] for j in refs])
    calendar = np.exp2(-np.minimum(ages/14, 1000))
    if kernel == "cumulative":
        return base
    if kernel in ("recent","blend"):
        recent = ages <= 14
        return base * recent if recent.any() else base
    if kernel == "calendar":
        return base*calendar
    if kernel not in ("progress","matched_ess"):
        raise ValueError("unknown kernel")
    factors = []
    for old, cal in zip(refs, calendar):
        s = old["state"]
        if state is None or s is None:
            factors.append(cal)
        else:
            d = abs(s[0]-state[0]) + abs(s[1]-state[1])/14 + abs(s[2]-state[2])/.10
            factors.append(2**-min(d,20))
    target = base*np.asarray(factors)
    if kernel == "progress" or not len(base):
        return target
    goal = kish(target)
    def weights(log_half):
        return base*np.exp2(-np.minimum((ages-ages.min())/np.exp(log_half),1000))
    lo, hi = -16., 20.
    residual = lambda x: kish(weights(x))-goal
    if residual(lo)*residual(hi) < 0:
        return weights(brentq(residual,lo,hi))
    return weights(min((lo,hi),key=lambda v:abs(residual(v))))


def adjustment(refs, now, state, base_key, kernel, diagnose=False):
    w = kernel_weights(refs, now, state, kernel)
    selected = [(j,float(v)) for j,v in zip(refs,w) if v>0]
    q = np.array([j[base_key] for j,v in selected])
    y = np.array([j["y"] for j,v in selected])
    weight = np.array([v for j,v in selected])
    delta, reason, n = offset(q,y,weight)
    if kernel == "blend" and len(weight):
        cumulative, _, _ = offset([j[base_key] for j in refs], [j["y"] for j in refs], [j["mass"] for j in refs])
        r = np.average(y,weights=weight)
        info = n*r*(1-r)
        delta = (info*delta+10*cumulative)/(info+10)
    result = dict(delta=float(delta), reason=reason, n=len(q), events=int(y.sum()), ess=n,
                  last_arrival=max((j["arrival"] for j,v in selected),default=None),
                  state_fallbacks=sum(state is None or j["state"] is None for j,v in selected)
                  if kernel in ("progress","matched_ess") else 0)
    if len(weight) and reason=="ok":
        m=float(np.average(q,weights=weight)); r=float(np.average(y,weights=weight))
        result.update(reference_mean=m,response_mean=r,target_mean=(20*m+n*r)/(20+n))
    if kernel=="matched_ess":
        result["ess_gap"]=n-kish(kernel_weights(refs,now,state,"progress"))
    if diagnose:
        # Single deletion at the most influential record and at the latest arrival.
        checks = []
        if len(weight)>1:
            for ix in sorted({int(np.argmax(weight)), int(np.argmax([j["arrival"] for j,v in selected]))}):
                d, _, _ = offset(np.delete(q,ix), np.delete(y,ix),np.delete(weight,ix))
                checks.append(int(np.sign(d) != np.sign(delta)))
        result["direction_flips"], result["deletions"] = sum(checks), len(checks)
    return result


def loss(p, y):
    if not probability(p):
        raise ValueError("invalid probability")
    return -math.log(p) if y and p else (-math.log1p(-p) if not y and p < 1 else math.inf)


def choose_strength(history, now, variant):
    """All losses are from previously issued, now mature calibration rows."""
    if variant == "direct":
        return (1.,1.)
    rows = [r for r in history if r["arrival"] < now and
            math.floor(r["issue"]) < math.floor(now) and r["delta"] != 0]
    def enough(data):
        return len({math.floor(r["issue"]) for r in data}) >= 2 and min(
            sum(r["y"] == y for r in data) for y in (0,1)) >= 5
    if not enough(rows):
        return (1.,1.)
    grid = (0.,.5,1.)
    candidates = [(v,v) for v in grid]
    if variant == "signed" and all(enough([r for r in rows if (r["delta"]>0)==direction])
                                   for direction in (True,False)):
        candidates += [(p,n) for p in grid for n in grid if p!=n]
    results = []
    days = sorted({math.floor(r["issue"]) for r in rows})
    for p,n in candidates:
        block=[]
        for day in days:
            past=[r for r in rows if math.floor(r["issue"])==day]
            block.append(np.average([loss(shift(r["q"],r["delta"]*(p if r["delta"]>0 else n)),r["y"])
                                     for r in past],weights=[r.get("mass",1.) for r in past]))
        if not np.isfinite(block).all():
            continue
        results.append((float(np.mean(block)),float(np.std(block,ddof=1)/math.sqrt(len(days))),p,n))
    if not results:
        return (1.,1.)
    best = min(results)
    eligible = [(p,n) for avg,_,p,n in results if avg <= best[0]+best[1]]
    return min(eligible,key=lambda pair:(pair[0]!=pair[1],sum(pair),pair))
