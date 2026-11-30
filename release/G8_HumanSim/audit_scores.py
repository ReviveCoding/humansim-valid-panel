"""Audit all 157 E5 score rows against original survey weights and nonfinal outcomes."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ITEMS = {"contact": "V242036", "protest": "V242029", "petition": "V242030"}
FRESH = {"contact": (2330, 232), "protest": (2328, 92), "petition": (2327, 422)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def role(component, case):
    key = f"humansim_valid/v1.1|split|20261121|{int(component)}|{int(case)}"
    u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
    for upper, name in ((.5, "train"), (.7, "dev"), (.85, "cal")):
        if u < upper:
            return name
    return "final"


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def audited_frame(path):
    cols = ["V240001", "V240003", "V240002b", "V240002c", "V240108b", "V240103b", "V240106b", "V243060"]
    admin = pd.read_stata(path, columns=cols, convert_categoricals=False)
    eligible = admin.V240002c.eq(2) & admin.V240003.isin([1,2,3]) & admin.V240002b.isin([1,2,4,5]) & admin.V240108b.gt(0)
    frame = admin.loc[eligible].set_index("V240001", verify_integrity=True).copy()
    frame["role"] = [role(c, i) for i, c in frame.V240003.items()]
    counts = Counter(frame.role)
    require(counts == {"dev": 968, "train": 2437, "cal": 698, "final": 661}, "Parent split mismatch")
    require(len(admin) == 5521 and admin.V240002c.eq(2).sum() == 4964, "ANES release frame mismatch")
    return admin, frame


def response_columns(path, admin, ids, fields):
    pos = pd.Index(admin.V240001).get_indexer(ids)
    require(np.all(pos >= 0) and len(set(pos)) == len(ids), "Nonfinal ID mismatch")
    with pd.io.stata.StataReader(path, convert_categoricals=False) as rd:
        rd.variable_labels()
        data = np.memmap(path, dtype=rd._dtype, mode="r", offset=rd._data_location, shape=(rd._nobs,))
        values = {}
        for field in ["V240001", *fields]:
            col = rd._dtype.names[rd._varlist.index(field)]
            values[field] = np.asarray(data[col][pos], dtype=float)
    require(np.array_equal(values.pop("V240001"), ids), "Selected Stata row mismatch")
    return {k:np.where(v == 1, 1., np.where(v == 2, 0., np.nan)) for k,v in values.items()}


def metrics(predicted, y, weights, selected):
    take = selected & np.isfinite(y) & (weights > 0)
    p, y, w = predicted[take], y[take], weights[take]
    require(np.all(np.isfinite(p) & (p >= 0) & (p <= 1)), "Invalid probability")
    rate = 100 * np.average(y, weights=w)
    pred = 100 * np.average(p, weights=w)
    wrong = ((p == 0) & (y == 1)) | ((p == 1) & (y == 0))
    loss = None
    if not wrong.any():
        logp = np.empty_like(p)
        yes = y == 1
        logp[yes] = np.log(p[yes])
        logp[~yes] = np.log1p(-p[~yes])
        loss = -np.average(logp, weights=w)
    return {"n":len(y), "yes":int(y.sum()), "obs_pct":rate, "pred_pct":pred,
            "signed_pp":pred-rate, "abs_pp":abs(pred-rate), "brier":np.average((p-y)**2, weights=w),
            "raw_logloss":loss, "certain_wrong":int(wrong.sum()), "n0":int((p == 0).sum())}


def main(work):
    run = work / "run"
    data = run / "upstream/g8_diagnostics/private/inputs/anes_timeseries_2024_stata_20260519.dta"
    kit = Path(__file__).resolve().parent
    with ZipFile(kit / "parent/HumanSim_Valid_Experiment_Package.zip") as z:
        source_hash = json.loads(z.read(next(n for n in z.namelist() if n.endswith('/E00_data.json'))))["dta_sha256"]
    with data.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == source_hash, "Stata release hash mismatch")
    admin, frame = audited_frame(data)
    fresh = frame.V240003.isin([2,3]) & frame.role.ne("final")
    panel = frame.V240003.eq(1) & frame.role.isin(["dev","train"])
    pdir = run / "private"
    cases = {}
    fresh_ids = frame.index[fresh].to_numpy(int)
    panel_ids = frame.index[panel].to_numpy(int)
    fresh_y = response_columns(data, admin, fresh_ids, ITEMS.values())
    panel_y = response_columns(data, admin, panel_ids, [ITEMS['contact']])[ITEMS['contact']]

    def align(ledger, requested):
        order = pd.Index(ledger["ids"]).get_indexer(requested)
        require(len(set(ledger["ids"])) == len(ledger["ids"]) and np.all(order >= 0), "Missing or duplicate forecast IDs")
        return {k:v[order] for k,v in ledger.items()}

    for item, field in ITEMS.items():
        issued = load_npz(pdir / (item + "_issued.npz"))
        require(set(issued["ids"]) == set(fresh_ids), "Fresh issuance roster mismatch")
        q = align(issued, fresh_ids)
        y = fresh_y[field]
        w = frame.loc[fresh_ids, "V240103b"].to_numpy(float)
        all_rows = np.ones(len(y), bool)
        cases[item,"fresh_all"] = q,y,w,all_rows
        require((np.isfinite(y).sum(), int(np.nansum(y))) == FRESH[item], "Item denominator or events differ: " + item)
        if item == "contact":
            common = frame.loc[fresh_ids, "role"].isin(["dev", "train"]).to_numpy()
            common_ledger = load_npz(pdir / "contact_common.npz")
            require(set(common_ledger["ids"]) == set(fresh_ids[common]), "Fresh common issuance roster mismatch")
            cases[item,"fresh_common"] = align(common_ledger, fresh_ids[common]),y[common],w[common],all_rows[common]
            masks = {"none": q["nref"] == 0, "day_only": (q["nref"] > 0) & (q["nref7"] == 0),
                     "to_7": (q["nref7"] > 0) & (q["nref30"] == 0), "to_30": q["nref30"] > 0}
            require(np.all(sum(v.astype(int) for v in masks.values()) == 1), "Delay groups do not partition fresh sample")
            for label, mask in masks.items():
                cases[item,"delay_"+label] = q,y,w,mask
            cases[item,"delay_equal_count"] = q,y,w,masks["to_30"]
        if item == "petition":
            days = frame.loc[fresh_ids,"V243060"].to_numpy(float)
            cases[item,"fresh_early"] = q,y,w,(days > 0) & (days < 20241127)
            cases[item,"fresh_late"] = q,y,w,days >= 20241127

    q = align(load_npz(pdir / "contact_pt.npz"), panel_ids)
    w = frame.loc[panel_ids, "V240106b"].to_numpy(float)
    roles = frame.loc[panel_ids,"role"].to_numpy()
    require(np.array_equal(q["role"], roles), "Panel role mismatch")
    h = q["h"]
    for r in ("dev", "train"):
        for label, part in {"all":np.ones(len(h),bool),"h0":h == 0,"h1":h == 1,
                            "changed":np.isfinite(h) & (h != panel_y),"stable":h == panel_y}.items():
            cases["contact",f"panel_{r}_{label}"] = q,panel_y,w,(roles == r) & part
    rows_file = run / "aggregate/scores.csv"
    seen = set()
    maximum = 0.
    with rows_file.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["item"],row["cohort"],row["arm"]
            require(key not in seen, "Duplicate score key: " + str(key))
            seen.add(key)
            q,y,w,mask = cases[key[:2]]
            score = metrics(q[key[2]],y,w,mask)
            for name, value in score.items():
                if value is None:
                    require(row[name] == "", "Certain error must have undefined raw loss")
                    continue
                diff = abs(float(row[name]) - value)
                require(diff <= 1e-9, f"Score differs at {key}, {name}")
                maximum = max(maximum, diff)
    expected_file = work / "reference/aggregate/scores.csv"
    with expected_file.open(newline="") as stream:
        expected = {(r["item"],r["cohort"],r["arm"]) for r in csv.DictReader(stream)}
    require(seen == expected and len(seen) == 157, "Score inventory mismatch")
    return {"score_rows_verified":len(seen), "fields_per_row":len(score),
            "max_absolute_finite_difference":float(maximum), "fresh_issued_people":len(fresh_ids),
            "panel_development_and_training_role_people":len(panel_ids), "final_outcome_rows_read":0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    print(json.dumps(main(parser.parse_args().work), indent=2))
