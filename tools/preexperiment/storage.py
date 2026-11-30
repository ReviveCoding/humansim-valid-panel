"""Local mock reservation, reproducible risk cache and optional paired measurement."""
import json
from pathlib import Path
import sqlite3
import statistics

from .contracts import digest, encoded, freeze, publish, require, thaw


class Reservation:
    """Shared, explicitly injected SQLite store. No production final source is configured."""
    def __init__(self, database):
        self.database=database
        with self.connection() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS access (
                       release TEXT, parent TEXT, item TEXT, commitment TEXT NOT NULL, state TEXT NOT NULL,
                       result TEXT, PRIMARY KEY(release,parent,item))""")

    def connection(self):
        return sqlite3.connect(self.database,timeout=15)

    @staticmethod
    def identity(request):
        require(request["cohort"] in ("parent661","g8panel298"),"unknown sealed cohort alias")
        attrs={k:request[k] for k in ("owner","purpose","membership_hash","forecast_hash")}
        require(all(attrs.values()),"incomplete reservation commitment")
        return (request["release"],"parent661",request["item"]),digest(attrs)

    def reserve(self,request):
        key,commit=self.identity(request)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO access VALUES(?,?,?,?,?,NULL)",(*key,commit,"reserved"))
            row=db.execute("SELECT commitment,state FROM access WHERE release=? AND parent=? AND item=?",key).fetchone()
            require(row[0]==commit,"conflicting sealed reservation")
            return row[1]

    def access(self,request,source):
        key,commit=self.identity(request)
        self.reserve(request)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT commitment,state,result FROM access WHERE release=? AND parent=? AND item=?",key).fetchone()
            require(row[0]==commit,"reservation changed")
            if row[1]=="complete":return json.loads(row[2])
            require(row[1]=="reserved","read already initiated; reconcile a durable result")
            db.execute("UPDATE access SET state='reading' WHERE release=? AND parent=? AND item=?",key)
        value=source()
        self.recover(request,value,digest(value))
        return value

    def recover(self, request, saved_result, expected_digest):
        """Custodian reconciles durable results, without invoking the source again."""
        key,commit=self.identity(request)
        require(digest(saved_result)==expected_digest,"recovery result hash mismatch")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            result=db.execute("""UPDATE access SET state='complete', result=? WHERE release=?
                              AND parent=? AND item=? AND commitment=? AND state='reading'""",
                              (encoded(saved_result).decode(),*key,commit))
            require(result.rowcount==1,"cannot recover this reservation")


def cached_risks(directory, *, inputs, encoding, model, fold, ids, roster, compute, cuts=(.05,.15)):
    if directory is None:
        return list(compute())
    key=digest([inputs,encoding,model,fold,ids,roster,cuts])
    path=Path(directory)/(key+".json")
    if path.exists():
        payload=thaw(path)
        require(payload["key"]==key and payload["ids"]==ids,"risk cache metadata mismatch")
        return payload["probability"]
    values=list(compute())
    require(len(values)==len(ids) and all(0<=v<=1 for v in values),"invalid risk cache values")
    try:
        freeze(path,dict(key=key,ids=ids,probability=values))
    except FileExistsError:
        require(thaw(path)["probability"]==values,"concurrent risk cache differs")
    return values


def benchmark_plan():
    return dict(roster=3065,panel_cal=298,targets=1931,folds=5,seed=20261121,
                cold_pairs=5,warm_pairs=10,min_warm_saving=.10,max_cold_growth=.05,max_rss_growth=.05)


def compare_timings(run_pair):
    plan=benchmark_plan()
    samples={}
    for warm,n in ((False,plan["cold_pairs"]),(True,plan["warm_pairs"])):
        for i in range(n):
            pair={}
            for cache in ((False,True) if i%2==0 else (True,False)):
                pair[cache]=run_pair(cache,warm)
                samples.setdefault((cache,warm),[]).append(pair[cache])
            require(pair[True]["digest"]==pair[False]["digest"],"cache changed scientific output")
    ratios={}
    for name,warm,key in (("warm",True,"seconds"),("cold",False,"seconds"),("peak_rss",True,"peak_rss")):
        summary=max if key=="peak_rss" else statistics.median
        ranges=(False,True) if key=="peak_rss" else (warm,)
        a,b=[summary(x[key] for w in ranges for x in samples[c,w]) for c in (False,True)]
        ratios[name]=b/a
    return dict(ratios=ratios,meets_proposed_criteria=ratios["warm"]<=.90 and ratios["cold"]<=1.05
                and ratios["peak_rss"]<=1.05)
