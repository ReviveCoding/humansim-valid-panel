"""Paired synthetic timing entry, invoked only after explicit resource clearance."""
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

from .storage import benchmark_plan, compare_timings


def worker(enabled,warm):
    import numpy as np
    from .contracts import digest
    from .forecast import panel_updates, features
    plan=benchmark_plan()
    rng=np.random.default_rng(plan["seed"])
    def people(n):
        return [dict(A=float(risk),age_band=int(age),mode=int(mode))
                for risk,age,mode in zip(rng.uniform(.01,.4,n),rng.integers(0,5,n),rng.choice([1,2,4],n))]
    roster=people(plan["roster"]); x=features(roster)
    pre=rng.integers(-10,26,len(roster)); pre[::40]=-1
    cal=people(plan["panel_cal"]); end=rng.integers(0,36,len(cal))
    for r in cal:
        r.update(B=r["A"],T=r["A"],prior_weight=float(rng.uniform(.1,2)),mass=1.,y=int(rng.random()<.12))
    days=rng.integers(0,40,plan["targets"]); folds=rng.integers(0,5,len(days))
    base=rng.uniform(.01,.4,len(days))
    from .residual import shift
    weights=rng.uniform(.3,2,len(days)); labels=rng.binomial(1,.12,len(days))
    cache={}
    def issue():
        values=base.copy()
        diagnostics=[]
        for day,fold in np.unique(np.c_[days,folds],axis=0):
            if not enabled or day not in cache:
                known=(pre>=0)&(pre<day)
                goal=x[known].mean(0) if known.any() else None
                if enabled:cache[day]=goal
            if enabled:goal=cache[day]
            shifts,_,diagnostic=panel_updates([r for r,d in zip(cal,end) if d<day],goal,int(fold))
            idx=np.flatnonzero((days==day)&(folds==fold))
            values[idx]=[shift(base[i],shifts["all"]) for i in idx]
            diagnostics.append(diagnostic)
        scores={"denominator":len(values),"events":int(sum(labels)),
                "brier":float(np.average((values-labels)**2,weights=weights)),
                "signed_pp":float(100*np.average(values-labels,weights=weights))}
        return digest([values.tolist(),diagnostics,scores])
    if warm:issue()
    start=time.perf_counter()
    identity=issue()
    return dict(seconds=time.perf_counter()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,digest=identity)


def benchmark():
    def run_pair(cache,warm):
        # Fresh interpreter for each half of each pair; warm-up occurs inside that process.
        code="from preexperiment.benchmark import worker; import json,sys; print(json.dumps(worker(sys.argv[1]=='1',sys.argv[2]=='1')))"
        output=subprocess.check_output([sys.executable,"-B","-c",code,str(int(cache)),str(int(warm))],
                                      cwd=Path(__file__).resolve().parents[1],text=True)
        return json.loads(output)
    return compare_timings(run_pair)
