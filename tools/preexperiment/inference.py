"""Paired delete-one-cluster inference over the full sample design."""
from collections import defaultdict
from itertools import product
import numpy as np
from scipy.stats import t

from .contracts import require
from .scoring import metrics, rank_pairs


def replicate_design(frame):
    groups = defaultdict(lambda:defaultdict(list))
    ids = set()
    for r in frame:
        require(r["id"] not in ids and None not in (r["sample"],r["stratum"],r["psu"]),
                "duplicate or incomplete design unit")
        ids.add(r["id"])
        groups[r["sample"],r["stratum"]][r["psu"]].append(r["id"])
    require(groups and all(len(psus)>=2 for psus in groups.values()),"unresolved singleton stratum")
    return groups


def projected_abs(e, d):
    xlo,xhi=e
    ylo,yhi=d
    vertices=list(product(e,d))
    if xlo<=0<=xhi:
        vertices.extend((0,y) for y in d)
    vertices.extend((x,-x) for x in e if ylo<=-x<=yhi)
    vertices.extend((-y,y) for y in d if xlo<=-y<=xhi)
    if xlo<=0<=xhi and ylo<=0<=yhi:
        vertices.append((0,0))
    values=[abs(x+y)-abs(x) for x,y in vertices]
    return [float(min(values)),float(max(values))]


def moments(rows, arm, reference, partial=False):
    rows=[r for r in rows if all(r["pred"].get(a) is not None for a in (arm,reference)) and
          r["y"] in (0,1) and r["w"] is not None and np.isfinite(r["w"]) and r["w"]>0]
    require(all(r["period"] in ("early","late") for r in rows),"paired time domain unavailable")
    if not rows and partial:return np.full(13,np.nan)
    require(rows,"paired time domain unavailable")
    def cells(part):
        if not part and partial:return [np.nan,np.nan]
        a,b=metrics(part,arm),metrics(part,reference)
        require(a["brier"] is not None,"unestimable replicate domain")
        return [b["signed_pp"],a["predicted_pct"]-b["predicted_pct"]]
    early=[r for r in rows if r["period"]=="early"]
    late=[r for r in rows if r["period"]=="late"]
    candidate,baseline=metrics(rows,arm),metrics(rows,reference)
    # Rank dispersion is optional in uninformative domains. Preserve other estimands.
    aucs=[rank_pairs(rows,k)["weighted_auc"] if partial else None for k in (arm,reference)]
    return np.array([candidate["brier"]-baseline["brier"],
                     *cells(rows),*cells(early),*cells(late),
                     sum(r["w"] for r in early)/sum(r["w"] for r in rows),candidate["observed_pct"],
                     candidate["predicted_pct"],baseline["predicted_pct"],candidate["signed_pp"],
                     aucs[0]-aucs[1] if None not in aucs else np.nan])


def intervals(point,cov,df):
    se=np.sqrt(np.maximum(0,np.diag(cov)))
    def box(i,n):
        w=t.ppf(1-.05/(2*n),df)*se[i]
        return [float(point[i]-w),float(point[i]+w)]
    e,d=box(1,2),box(2,2)
    early=projected_abs(box(3,5),box(4,5))
    late=projected_abs(box(5,5),box(6,5))
    mass=np.clip(box(7,5),0,1)
    values=[p*a+(1-p)*b for p,a,b in product(mass,early,late)]
    fixed=[point[7]*a+(1-point[7])*b for a,b in product(early,late)]
    result=dict(brier95=box(0,1),abs95_pp=projected_abs(e,d),reference95_pp=e,shift95_pp=box(2,1),reference_signed95_pp=box(1,1),
                period95_pp=[float(min(values)),float(max(values))],late95_pp=late,
                fixed_mass_period95_pp=[float(min(fixed)),float(max(fixed))],early_mass95=mass.tolist())
    for i,name in enumerate(("observed95_pct","predicted95_pct","reference_predicted95_pct","candidate_signed95_pp","delta_auc95"),8):
        if i<len(point):result[name]=box(i,1)
    return {k:v if np.isfinite(v).all() else None for k,v in result.items()}


def jackknife(frame, statistic):
    design=replicate_design(frame)
    point=np.asarray(statistic({}),float)
    cov=np.zeros((len(point),len(point)))
    counts={}
    df=0
    for (sample,stratum),psus in design.items():
        m=len(psus)
        vectors=[]
        for deleted in psus:
            factor={i:0. if psu==deleted else m/(m-1) for psu,ids in psus.items() for i in ids}
            vectors.append(statistic(factor))
        dif=np.array(vectors)-np.mean(vectors,axis=0)
        cov+=(m-1)/m*(dif.T@dif)
        df+=m-1
        counts[sample]=counts.get(sample,0)+m
    return point,cov,df,counts


def joint(bundle, joined, reissue, arm, reference="F0", scope="joint", domain=None):
    require(scope in ("joint","fixed_roster","fixed_ledger"),"unknown inferential scope")
    frame=bundle["design"]
    ids={r["id"] for r in frame}
    members={r["id"] for r in bundle["members"]}
    require(members<=ids,"design misses a calibration or assessment unit")
    if scope=="joint":
        require({r["id"] for r in bundle["roster"]}<=ids,"roster design missing; request fixed_roster")
    observed={r["id"]:r for r in joined}
    def statistic(factors):
        forecast=(reissue(factors,scope=="fixed_roster") if factors and scope!="fixed_ledger"
                  else joined)
        take=[]
        for r in forecast:
            if r["id"] not in observed:
                continue
            o=observed[r["id"]]
            if domain and any(o.get(k)!=v for k,v in domain.items()):
                continue
            take.append(dict(o,pred=r["pred"],w=None if o["w"] is None else o["w"]*factors.get(r["id"],1)))
        return moments(take,arm,reference,partial=True)
    p,c,df,n=jackknife(frame,statistic)
    nullable=lambda arr:np.where(np.isfinite(arr),arr,None).tolist()
    return dict(scope=scope,arm=arm,reference=reference,df=df,psu_repeats=n,point=nullable(p),
                coordinates=["delta_brier","e","d","early_e","early_d","late_e","late_d","early_mass",
                             "observed_pct","candidate_pct","reference_pct","candidate_signed_pp","delta_auc"],
                covariance=nullable(c),**intervals(p,c,df))


def decide(ci, independent, ledger_ok):
    if not independent or not ledger_ok:
        return dict(adopt=False,period_stability=False,individual_superior=False,
                    reason="independent_cohort_or_valid_commit_required")
    if ci["brier95"] is None or ci["abs95_pp"] is None:
        return dict(adopt=False,period_stability=False,individual_superior=False,reason="unestimable_primary_interval")
    joint_pass=ci["brier95"][1]<.005 and ci["abs95_pp"][1]<0
    return dict(adopt=joint_pass,individual_superior=ci["brier95"][1]<0,
                period_stability=ci["period95_pp"] is not None and ci["late95_pp"] is not None and ci["period95_pp"][1]<0 and ci["late95_pp"][1]<=0,
                reason="joint_pass" if joint_pass else "retain_E4_and_B")


def holm(pvalues):
    ordered=sorted(pvalues,key=pvalues.get)
    result={}
    previous=0.
    for rank,k in enumerate(ordered):
        p=pvalues[k]
        require(0<=p<=1,"invalid p-value")
        previous=max(previous,min(1.,(len(ordered)-rank)*p))
        result[k]=previous
    return result


def power_plan():
    return dict(vary=["panel calibration PSUs","fresh calibration PSUs","assessment PSUs"],
                preserve=["stratum","shared PSU","date","observed event rate"],
                scenarios=["near_zero","observed","opposing_periods"],
                outputs=["joint pass probability","interval widths","gain per calibration response"])
