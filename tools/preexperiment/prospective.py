"""Serialized receipt, shadow-issue and close events for an independent nonfinal study."""
from .scoring import candidate_counts
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from .contracts import AnswerBank, CAL, Clock, digest, encoded, freeze, instant, require, validate_appointments, scientific_version, forecast_commitment, calibration_commitment
from .forecast import fresh_issue
from .references import has_pair_source
from .protocol import check_independent
from .scoring import REFERENCE_COUNTS


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ShadowStudy:
    def __init__(self,database,bundle,registration):
        require(registration["stage"]=="registered" and registration["source"]==digest(bundle) and
                registration["software"]==scientific_version(),"registered protocol or software changed")
        require(bundle["scope"]=="prospective" and bundle["population"]=="fresh" and
                registration["independent_release"]==bundle["release"] and
                registration["membership_hash"]==digest(sorted((r["id"],r["role"]) for r in bundle["members"])) and
                registration["design_hash"]==digest(bundle["design"]) and
                registration["item"]==bundle["item"] and registration["cutoff"]==bundle["cutoff"],
                "independent registration differs")
        if registration.get("mode")=="baseline_observation":
            require(bundle.get("survey_assignment") and registration["candidate"] is None
                    and registration["reference"]=="F0","invalid baseline observation protocol")
        else:
            require(registration["candidate"] in candidate_counts(bundle) and registration["candidate"]!="F0","unknown candidate")
            check_independent(registration.get("development_reference"),registration.get("reference_hash"),
                              bundle,registration["compatibility"])
        self.path=database; self.bundle=bundle; self.registration=registration
        self.members=validate_appointments(bundle)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK(id=1),fingerprint TEXT)")
            key=digest([bundle,registration])
            db.execute("INSERT OR IGNORE INTO config VALUES (1,?)",(key,))
            require(db.execute("SELECT fingerprint FROM config").fetchone()[0]==key,"shadow study changed")
            db.execute("""CREATE TABLE IF NOT EXISTS events (person TEXT, event TEXT, data TEXT,
                       checksum TEXT NOT NULL, PRIMARY KEY(person,event))""")

    def connect(self):
        return sqlite3.connect(self.path,timeout=60)

    def _events(self,db):
        out={}
        for person,event,raw,checksum in db.execute("SELECT person,event,data,checksum FROM events ORDER BY rowid"):
            payload=json.loads(raw)
            require(digest([person,event,payload])==checksum,"shadow event integrity failure")
            out[person,event]=payload
        return out

    def append(self,db,person,event,data):
        db.execute("INSERT INTO events VALUES(?,?,?,?)",
                   (person,event,encoded(data).decode(),digest([person,event,data])))

    @staticmethod
    def check_time(events,stamp):
        prior=[instant(v["received_at"] if k=="received" else v["at"] if k.startswith("field:") else v["issued_at"])
               for (_,k),v in events.items() if k in ("issued","received") or k.startswith("field:")]
        require(not prior or instant(stamp)>=max(prior),"system clock moved backwards")

    @staticmethod
    def inactive(events,person):
        from .survey_frame import FINAL
        return next((e["at"] for (i,k),e in events.items()
                     if i==person and k.startswith("field:") and e["kind"] in FINAL),None)

    def field_event(self,person,kind,event_id,now=utc_now):
        from .survey_frame import STATES
        require(person in self.members and kind in STATES and event_id,"invalid field disposition")
        key="field:"+event_id
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            events=self._events(db)
            if (person,key) in events:
                prior=events[person,key]
                require(prior["kind"]==kind,"conflicting field event retry")
                return prior
            require(("study","closed") not in events and not self.inactive(events,person)
                    and ((person,"received") not in events or kind=="withdrawn"),"terminal field disposition")
            stamp=now()
            self.check_time(events,stamp)
            data=dict(kind=kind,at=stamp)
            self.append(db,person,key,data)
            return data

    def receive(self,person,code,completed_at,now=utc_now):
        require(person in self.members and self.members[person]["role"] in CAL,"receive only calibration answers")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            events=self._events(db)
            require(("study","closed") not in events and (person,"issued") in events,"unissued or closed")
            previous=events.get((person,"received"))
            if previous:
                require(previous["code"]==code and previous["completed_at"]==completed_at,"conflicting receipt retry")
                return {k:previous[k] for k in ("completed_at","received_at")}
            require(not self.inactive(events,person),"ineligible calibration receipt")
            event=dict(code=code,completed_at=completed_at,received_at=now())
            published=instant(events[person,"issued"]["issued_at"])
            require(instant(completed_at) is not None and published<=instant(completed_at)<=instant(event["received_at"])
                    and published<instant(event["received_at"]),
                    "completion or receipt time inversion")
            self.check_time(events,event["received_at"])
            self.append(db,person,"received",event)
            return {k:event[k] for k in ("completed_at","received_at")}

    def issue(self,person,now=utc_now):
        require(person in self.members,"unknown appointment")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            events=self._events(db)
            require(("study","closed") not in events,"study already closed")
            if (person,"issued") in events:
                return events[person,"issued"]
            require(not self.inactive(events,person),"ineligible issuer target")
            at=now()
            decision=instant(at)
            self.check_time(events,at)
            require(self.members[person]["training_until"]<int(decision),"model cutoff follows actual issue")
            rows=[]
            for r in self.bundle["members"]:
                i=r["id"]; old=events.get((i,"issued"))
                if i!=person and old is None:continue
                stamp=at if i==person else old["issued_at"]
                received=events.get((i,"received"),{})
                rows.append(dict(r,day=int(instant(stamp)),as_of_at=at if i==person else old["as_of_at"],issued_at=stamp,received_at=received.get("received_at"),
                                 completed_at=received.get("completed_at"),inactive_at=self.inactive(events,i)))
            view=dict(self.bundle,members=rows)
            consulted=set()
            def get(row,purpose):
                require(purpose=="calibration","evaluation access at issue")
                consulted.add(row["id"])
                return events[row["id"],"received"]
            if self.members[person]["role"]=="panel_cal":
                result={"issued_at":at,"role":"panel_cal","reference_version":self.members[person]["model_version"]}
            else:
                ledger=fresh_issue(view,AnswerBank(view,get),Clock("receipt"))
                row=next(r for r in ledger if r["id"]==person)
                for ref in ledger:
                    previous=events.get((ref["id"],"issued"))
                    if previous and ref["role"]=="fresh_cal":
                        require(all(previous["row"]["pred"][k]==ref["pred"][k] for k in ("F0","F1")),
                                "previously issued calibrator forecast changed")
                        require(ref["pair_issues"]==previous["row"]["pair_issues"],"calibrator pair issue changed")
                arms={"F0","E3"} | ({self.registration["candidate"]} if self.registration["candidate"] else set())
                require(arms<=row["pred"].keys(),"unknown registered candidate")
                if row["role"]=="fresh_eval":
                    row["pred"]={k:row["pred"][k] for k in sorted(arms)}
                    row["adjustment"]={k:v for k,v in row["adjustment"].items() if k in arms}
                result=dict(issued_at=at,row=row)
            published_at=now()
            published=instant(published_at)
            require(published>=decision,"system clock moved backwards during issuance")
            result.update(as_of_at=at,issued_at=published_at,committed_at=published_at,calibration_ids=sorted(consulted))
            if "row" in result:
                row=result["row"]
                row.update(as_of_at=at,issue=published,day=int(published))
                row["raw_clock"]["issued_at"]=published_at
                for pair in row["pair_issues"].values():
                    pair["issued_at"]=published
            self.append(db,person,"issued",result)
            return json.loads(encoded(result))

    def close(self,path):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            events=self._events(db)
            arms=["F0","E3"]+([self.registration["candidate"]] if self.registration["candidate"] else [])
            ledger=[]
            for r in self.bundle["members"]:
                if r["role"]!="fresh_eval":continue
                event=events.get((r["id"],"issued"))
                if event:
                    ledger.append(event["row"])
                else:
                    ledger.append(dict(id=r["id"],person=r["person"],fold=r["fold"],role=r["role"],
                        item=self.bundle["item"],day=None,mode=r["mode"],pred=dict.fromkeys(arms),
                        reason="unissued_at_close"))
            consulted={i for (_,k),v in events.items() if k=="issued" for i in v["calibration_ids"]}
            payload=dict(stage="issued",source=digest(self.bundle),scope="prospective",release=self.bundle["release"],
                         item=self.bundle["item"],cutoff=self.bundle["cutoff"],strict_reference_source=has_pair_source(self.bundle),clock={"kind":"receipt","lag":0},
                         rows=ledger,probability_hash=forecast_commitment(ledger),original={},software=self.registration["software"],registration=self.registration,answer_reads={"evaluation":0},
                         actual_clocks={i:dict(as_of_at=events.get((i,"issued"),{}).get("as_of_at"),
                             issued_at=events.get((i,"issued"),{}).get("issued_at"),
                             received_at=events.get((i,"received"),{}).get("received_at"),
                             completed_at=events.get((i,"received"),{}).get("completed_at"),
                             inactive_at=self.inactive(events,i)) for i in self.members},
                         calibration_commitment=calibration_commitment({i:v["code"] for (i,k),v in events.items() if k=="received" and i in consulted}),
                         event_hash=digest([v for k,v in events.items() if k!=("study","closed")]))
            if self.bundle.get("survey_assignment"):
                from .survey_operations import attest_closure
                payload["timing_attestation"]=attest_closure(self.bundle,payload,events)
            # A retry after publication can recover the identical commitment.
            if path.exists():
                from .contracts import thaw
                require(thaw(path)==payload,"conflicting frozen output")
                sha=digest(payload)
            else:
                sha=freeze(path,payload)
            if ("study","closed") not in events:self.append(db,"study","closed",{"sha256":sha})
            return sha
