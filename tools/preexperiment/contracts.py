"""Nonfinal file contract, clocks, immutable JSON receipts and lazy answer access."""
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import json
import math
import os

ITEMS = {"contact": ("V162198", "V202034", "V242036"),
         "protest": ("V162018a", "V202025", "V242029"),
         "petition": ("V162018b", "V202026", "V242030")}
CHANGE_ITEMS = {"attention": ("V161003", "V201005", "V241004"),
                "interest": ("V161004", "V201006", "V241005")}
DESIGNS = {"fresh": "V240103", "panel": "V240106", "parent": "V240108"}
CAL = {"fresh_cal", "panel_cal"}
EVAL = {"fresh_eval", "panel_dev", "panel_train"}
HISTORICAL = dict(panel_cal=298, nested_final=298, parent_final=661, fresh_cal=400,
                  issued=1931, scored=1930, yes=201, early=904, late=1026, unknown_pre=15,
                  days=105, cells=401, no_panel=81, fitted=1850, e5_repeats=1934, e5_df=1803)
E6_LEDGER = "78c776044e4eafe07d5b4ed7c97663c10334ccee9ad15f8a2a0988ad46bc8293"
CUTOFF = (date(2024, 11, 27) - date(1970, 1, 1)).days


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def forecast_commitment(rows):
    keys=[(r["item"],r["role"],r["id"],r["fold"]) for r in rows]
    require(len(keys)==len(set(keys)),"duplicate issue key")
    return digest(sorted((key,r.get("issue"),r.get("day"),r["pred"]) for key,r in zip(keys,rows)))


def scientific_version():
    """Bind the selection, shadow issuance and refit to the same implementation."""
    from importlib.metadata import version
    import sys
    directory=Path(__file__).resolve().parent
    paths=[p for p in sorted(directory.glob("*.py")) if p.stem not in ("synthetic","benchmark")]
    paths.extend(directory.parent/name for name in ("e6_primary.py","g8_future.py","analysis_workspace.py","check.py"))
    return digest({"code":{p.name:file_hash(p) for p in paths},"python":list(sys.version_info[:3]),
                   "dependencies":{k:version(k) for k in ("numpy","scipy","pandas","scikit-learn")}})


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def publish(path, value):
    """Create once. Link only a completely written file into the destination."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(encoded(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.link(tmp, path)
        if hasattr(os,"O_DIRECTORY"):
            directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)


def freeze(path, payload):
    sha = digest(payload)
    publish(path, {"sha256": sha, "payload": payload})
    return sha


def thaw(path, expected=None):
    envelope = read(path)
    sha = digest(envelope["payload"])
    require(sha == envelope["sha256"] and (expected is None or sha == expected),
            "frozen payload commitment differs")
    return envelope["payload"]


def instant(value):
    if value is None:
        return None
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(stamp.utcoffset() is not None, "timezone required")
    return stamp.astimezone(timezone.utc).timestamp() / 86400


@dataclass(frozen=True)
class Clock:
    kind: str = "day"
    lag: float = 0

    def __post_init__(self):
        require(self.kind in {"day", "receipt", "interview", "state_time","intersection"}
                and math.isfinite(self.lag) and self.lag >= 0, "invalid clock or delay")

    def at(self, row, event):
        if self.kind == "day":
            key = {"issue":"day", "profile":"pre_day", "arrival":"end_day"}[event]
            d = row.get(key)
            return float(d) if isinstance(d, (float, int)) and d >= 0 else None
        key = {"issue":"issued_at", "profile":"profile_at",
               "arrival":"received_at" if self.kind == "receipt" else "completed_at"}[event]
        if self.kind == "state_time":
            key = "state_" + key
        if self.kind=="receipt" and event=="issue":
            return instant(row.get("as_of_at",row.get(key)))
        return instant(row.get(key))

    def arrival(self, row):
        value = self.at(row, "arrival")
        issue = self.at(row, "issue")
        if value is None or issue is None or value < issue:
            return None
        if self.kind == "receipt":
            completed = instant(row.get("completed_at"))
            published=instant(row.get("issued_at"))
            if completed is None or published is None or not issue<=published<=completed<=value or value<=published:
                return None
        return value + self.lag

    def groups(self, rows):
        if self.kind != "intersection":
            return [(None, rows)]
        groups = {}
        for row in rows:
            utc = instant(row.get("state_issued_at"))
            groups.setdefault(utc, []).append(row)
        return [(group[0],group) for group in groups.values()]

    def precedes(self, source, target):
        if target is None:
            return False
        second = Clock("state_time", self.lag)
        arrival, issued = second.arrival(source), second.at(target,"issue")
        return arrival is not None and issued is not None and arrival < issued

    def known(self, row, t):
        pre = self.at(row, "profile")
        return pre is not None and t is not None and pre < t


def probability(p):
    return isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1


def validate(bundle):
    require(bundle["schema"] == 1 and bundle["item"] in ITEMS and
            bundle["scope"] in {"retrospective", "prospective", "synthetic"}, "unknown study")
    require(all(bundle.get(k) for k in ("release", "version", "population")), "missing study identity")
    require(isinstance(bundle["cutoff"], int), "register a period cutoff")
    require(bundle["population"] in {"fresh","panel","external"}, "unsupported population")
    people, identifiers = {}, set()
    for row in bundle["members"]:
        i, p, role = row["id"], row["person"], row["role"]
        require(isinstance(i, str) and i and isinstance(p, str) and p and i not in identifiers
                and role in CAL | EVAL, "duplicate identifier, final, or invalid role")
        require(p not in people, "respondent appears in multiple roles or duplicate wave")
        require(not ({"answer", "y", "weight", "eval_weight", "code", "outcome"} & row.keys()), "outcome or evaluation weight at issue")
        require(isinstance(row["fold"], int) and 0 <= row["fold"] < 5 and
                (probability(row["B"]) and probability(row["A"]) or
                 (role=="fresh_cal" or bundle.get("survey_assignment") and role=="fresh_eval") and row.get("original_available") is False and
                 all(v is None or probability(v) for v in (row["A"],row["B"]))), "invalid historical forecast")
        require((bundle["population"]=="fresh" and role in {"fresh_eval","fresh_cal","panel_cal"}) or
                (bundle["population"]=="panel" and role.startswith("panel_")) or
                (bundle["population"]=="external" and role in {"fresh_eval","fresh_cal"}),"wrong population role")
        if bundle["population"]!="external":
            require(row["fold"]==canonical_fold(p),"person fold differs from historical assignment")
        require(row.get("model_version") and isinstance(row.get("training_until"),int) and
                row["training_until"]>=0, "model provenance missing")
        if row.get("day") is not None and row["day"] >= 0:
            require(row["training_until"] < row["day"], "training extends to forecast date")
        if role=="panel_cal":
            require(all("by_fold_"+k in row for k in ("A","B","T")),"missing outer/reference-fold panel forecasts")
        if bundle["population"]=="fresh" and role=="fresh_cal" and row.get("original_available",True):
            require("by_fold_A" in row,"missing fold-specific fresh control")
        for key in ("by_fold_B", "by_fold_A", "by_fold_T"):
            if key in row:
                require(len(row[key]) == 5 and all(probability(q) for q in row[key]), "fold reference")
        identifiers.add(i)
        people[p] = role
    roster = bundle["roster"]
    require(len({r["id"] for r in roster}) == len(roster), "duplicate roster person")
    for r in roster:
        require(not ({"answer","y","weight","eval_weight","code","outcome"} & r.keys()), "post-interview roster field")
        require(probability(r["A"]), "invalid roster risk")
        require(r.get("population",bundle["population"])==bundle["population"],"wrong target roster population")
    return {r["id"]: r for r in bundle["members"]}


def validate_training_clock(members,clock):
    for row in members:
        at=clock.at(row,"issue")
        require(at is None or row["training_until"]<math.floor(at),"training extends to selected issue clock")


def validate_appointments(bundle):
    require(bundle["scope"]=="prospective" and bundle["population"]=="fresh" and bundle.get("identity_namespace")
            and bundle.get("period_anchor_day") is not None and bundle["cutoff"]==bundle["period_anchor_day"]+14,
            "independent identity namespace and a fixed 14-day period anchor required")
    require(not {"native_work","external_directory"}.intersection(bundle) and not bundle.get("history"),
            "independent roster cannot contain historical outcomes or archive loaders")
    members=validate(bundle)
    post={"received_at","completed_at","end_day","state_completed_at","survey_clock","original_controls","as_of_at"}
    for row in [*members.values(),*bundle["roster"]]:
        require(not post.intersection(row),"independent roster contains post-issue data")
    roles={r["role"] for r in members.values()}
    require((bool(roles) if bundle.get("survey_assignment") else roles=={"panel_cal","fresh_cal","fresh_eval"}),
            "independent study needs separate calibration sources and evaluation respondents")
    return members


def canonical_fold(person):
    key = hashlib.sha256(f"g8-forward-2016-id-v1|{person}".encode()).digest()
    return int.from_bytes(key[:8], "big") % 5


def calibration_commitment(codes):
    pairs=sorted(codes.items())
    return {"ids":[i for i,_ in pairs],"sha256":digest(pairs)}


class AnswerBank:
    """Resolve only selected keys. The two physical stores have independent roles."""
    def __init__(self, bundle, reader):
        self.members = validate(bundle)
        self.reader = reader
        self.cache = {}
        self.committed_calibrators = None
        self.reads = {"calibration": 0, "evaluation": 0}

    def calibration_commitment(self):
        return calibration_commitment({i:rec["code"] for (purpose,i),rec in self.cache.items()
                                       if purpose=="calibration"})

    def verify_calibration(self,commitment):
        require(commitment and "ids" in commitment,"missing calibration commitment")
        for i in commitment["ids"]:
            self.get(self.members[i],"calibration")
        require(self.calibration_commitment()==commitment,"calibration answers differ from original issuance")
        self.committed_calibrators=set(commitment["ids"])

    def get(self, row, purpose):
        allowed = CAL if purpose == "calibration" else EVAL
        require(purpose in self.reads and self.members.get(row["id"]) == row and
                row["role"] in allowed, "answer role mismatch")
        if purpose=="calibration" and self.committed_calibrators is not None:
            require(row["id"] in self.committed_calibrators,"replay requests an originally unused calibration answer")
        key = purpose, row["id"]
        if key not in self.cache:
            self.cache[key] = self.reader(row, purpose)
            self.reads[purpose] += 1
        return self.cache[key]


class FileAdapter:
    """One JSON document per answer; unopened documents can include unselected cases."""
    def __init__(self, root, bundle, calibration_allowed=True, evaluation_allowed=False):
        self.root = Path(root)
        self.allowed = {"calibration": calibration_allowed, "evaluation": evaluation_allowed}
        self.release, self.item = bundle["release"], bundle["item"]

    def __call__(self, row, purpose):
        require(self.allowed[purpose], "label store disabled for this command")
        record = read(self.root / purpose / (digest([self.item, row["id"]]) + ".json"))
        require((record["id"], record["role"], record["item"], record["release"]) ==
                (row["id"], row["role"], self.item, self.release), "answer identity mismatch")
        return record


def binary(record):
    code = record["code"]
    return {1:1, 2:0}.get(code)
