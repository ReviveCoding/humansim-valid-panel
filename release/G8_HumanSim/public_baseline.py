"""Rebuild the classical, nonfinal inputs consumed by G8 from ANES public microdata."""
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import pandas as pd
from scipy.special import softmax


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def array_digest(values):
    stream = io.BytesIO()
    np.save(stream, values, allow_pickle=False)
    return sha_bytes(stream.getvalue())


REFERENCE_ENCODER_SHA256 = "dac26c25bc235ff8c450271783450dff15e09a7db56db9b48cc060c8beb78baf"


def reference_provenance(reference_kit):
    """Read the exact manifest label that participates in the historical ZIP digest."""
    with ZipFile(reference_kit) as archive:
        source = archive.read("G8_HumanSim/public_baseline.py")
    if sha_bytes(source) != REFERENCE_ENCODER_SHA256:
        raise ValueError("The reference projection encoder differs from the published version")
    labels = re.findall(rb'^\s*"provenance": ("[^"\n]+")\}', source, re.MULTILINE)
    if len(labels) != 1:
        raise ValueError("The reference projection label is missing or ambiguous")
    return json.loads(labels[0])


def bank_archive(arrays):
    """A deterministic, uncompressed archive of just the G8 input projection."""
    def make(entries):
        stream = io.BytesIO()
        with ZipFile(stream, "w", ZIP_STORED) as archive:
            for name, value in sorted(entries.items()):
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o600 << 16
                archive.writestr(info, value)
        return stream.getvalue()

    payload = {}
    for key, value in arrays.items():
        stream = io.BytesIO()
        np.save(stream, value, allow_pickle=False)
        payload[key + ".npy"] = stream.getvalue()
    bank = make(payload)
    meta = {"baseline": {"config": "boost_7_10"}, "output_hashes": {"nonfinal_router.npz": sha_bytes(bank)},
            "provenance": reference_provenance(Path(__file__).resolve().parents[1] / "G8_HumanSim_Reproduction_Kit.zip")}
    base = "humansim_methods_v1/data/"
    return make({base + "nonfinal_router.npz": bank,
                 base + "manifest.json": json.dumps(meta, sort_keys=True).encode()})


def read_nonfinal_targets(path, ids, questions):
    # Resolve row offsets from a pre-election identifier before reading outcome fields.
    id_field = "V240001"
    all_ids = pd.read_stata(path, columns=[id_field], convert_categoricals=False)[id_field]
    index = pd.Index(all_ids).get_indexer(ids)
    if min(index) < 0 or len(np.unique(index)) != len(ids):
        raise ValueError("Nonfinal case identifiers must each match exactly one record")
    with pd.io.stata.StataReader(path, convert_categoricals=False) as rd:
        rd.variable_labels()
        records = np.memmap(path, mode="r", dtype=rd._dtype, offset=rd._data_location, shape=(rd._nobs,))
        def take(name):
            return np.asarray(records[rd._dtype.names[rd._varlist.index(name)]][index], dtype=float)
        if not np.array_equal(take(id_field), ids):
            raise ValueError("Selected rows differ")
        return pd.DataFrame({q: take(q) for q in questions})


def calibrate(raw, outcomes, weights, priors, target, classical, anchor):
    t = classical.temperature(raw, outcomes, weights)
    result = {}
    for q in raw:
        p = classical.tempered(raw[q], t)
        b, _ = anchor(p, weights, priors[q])
        result[q] = softmax(np.log(classical.tempered(target[q], t)) + b, axis=1)
    return result


def train_priors(y, w, classes):
    values = {}
    for q, k in classes.items():
        ok = y[q].between(1, k).to_numpy()
        a = np.asarray(w)[ok]
        a = a / a.mean()
        counts = np.bincount(y[q].to_numpy(dtype=int)[ok] - 1, weights=a, minlength=k) + .5
        values[q] = counts / counts.sum()
    return values


def rebuild(official, cpu_archive, destination, work, spec):
    work.mkdir(parents=True, exist_ok=True)
    root = work / "parent"
    with ZipFile(cpu_archive) as archive:
        for name in ("src/classical.py","src/common.py","src/cpu_controls.py","followups/v1_2/cpu_baselines.py",
                     "configs/HumanSim_Valid_Experiment_Spec_v1.1.json"):
            archive.extract(name, root)
    with ZipFile(official) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dta"))
        path = Path(archive.extract(name, work))
    sys.path[:0] = [str(root / "src"), str(root / "followups/v1_2")]
    import classical
    from cpu_baselines import anchor_offsets

    full, k, qs = classical.FULL, classical.K, classical.QIDS
    admin = ["V240001","V240003","V240002c","V240002b","V240108b"]
    df = pd.read_stata(path, columns=admin+full, convert_categoricals=False)
    df = df.loc[df.V240002c.eq(2) & df.V240003.isin([1,2,3]) & df.V240002b.isin([1,2,4,5]) &
                df.V240108b.gt(0)].sort_values("V240001").reset_index(drop=True)
    keys = [f"humansim_valid/v1.1|split|20261121|{int(c)}|{int(i)}" for c,i in zip(df.V240003,df.V240001)]
    u = np.array([classical.number_hash(key)/2**64 for key in keys])
    groups = np.asarray(classical.ROLES)[np.searchsorted([.5,.7,.85,1.],u,side="right")]
    if sum(groups=="final")!=661:
        raise ValueError("Final mask differs")
    df = df.loc[groups!="final"].copy()
    df["role"] = groups[groups!="final"]
    df["case"] = df.V240001.astype(int).astype(str)
    with pd.io.stata.StataReader(path, convert_categoricals=False) as rd:
        labels = rd.value_labels()
    def formatted(q, raw):
        if pd.isna(raw):
            return "System missing"
        value = int(raw)
        if q == "V241458x" and value >= 18:
            return "18-34" if value < 35 else "35-54" if value < 55 else "55-64" if value < 65 else "65+"
        if value not in labels.get(q, {}):
            return str(value) if value >= 0 else "Missing: unspecified " + str(value)
        label = re.sub(r"^\s*[-+]?\d+\.?\s+", "", str(labels[q][value])).strip()
        return label if value >= 0 else "Missing: " + label
    x, y, weights, ids = {}, {}, {}, {}
    arrays = {"qids": np.asarray(qs), "K": np.array([k[q] for q in qs])}
    for role, tag in (("train","train"),("calibration","cal"),("dev","dev")):
        rows = df[df.role==role].reset_index(drop=True)
        x[tag] = pd.DataFrame({q:[formatted(q,v) for v in rows[q]] for q in full}).to_numpy()
        y[tag] = read_nonfinal_targets(path, rows.V240001.to_numpy(int), qs)
        weights[tag] = rows.V240108b.to_numpy()
        ids[tag] = rows.case.to_numpy()
        arrays[tag+"_ids"] = np.array([sha_bytes(("hsv-methods-v1|"+c).encode())[:24] for c in ids[tag]])
        arrays[tag+"_group"] = rows.V240003.to_numpy()
        arrays[tag+"_w"] = weights[tag]
        target = y[tag].to_numpy(int)
        arrays[tag+"_y"] = np.ascontiguousarray(np.where((target>=1) & (target<=arrays["K"]), target-1, -1))
    for field in list(arrays):
        if array_digest(arrays[field]) != spec["arrays_sha256_npy"][field]:
            raise ValueError("Non-model input differs: "+field)
    full_train = np.arange(len(ids["train"]))

    def predict(indices, batches):
        answer = [dict() for _ in batches]
        for q in qs:
            model = classical.fit_one(x["train"][indices], y["train"][q].to_numpy()[indices], weights["train"][indices], "boost_7_10", k[q])
            for out, data in zip(answer, batches):
                out[q] = classical.predict(model, data)
        return answer
    cal_raw, dev_raw = predict(full_train, [x["cal"],x["dev"]])
    def calibrated(raw, label, weight, priors, output):
        return calibrate(raw,label,weight,priors,output,classical,anchor_offsets)
    priors = train_priors(y["train"],weights["train"],k)
    def pack(probs):
        bank = np.zeros((len(probs[qs[0]]),len(qs),max(k.values())))
        for j,q in enumerate(qs):
            bank[:,j,:k[q]] = probs[q]
        return bank
    for tag,target in (("cal",cal_raw),("dev",dev_raw)):
        arrays[tag+"_p"] = pack(calibrated(cal_raw,y["cal"],weights["cal"],priors,target))
        if array_digest(arrays[tag+"_p"])!=spec["arrays_sha256_npy"][tag+"_p"]:
            raise ValueError("Deployment baseline differs at "+tag)
    print("Public baseline: full train model matches original calibration and development probabilities.",flush=True)
    outer = classical.folds(ids["train"],5,"outer")
    arrays["train_fold"] = outer
    shape = (len(outer),len(qs),max(k.values()))
    oof = np.zeros(shape)
    contexts = np.zeros((5,)+shape)
    for f in range(5):
        tr,held = np.flatnonzero(outer!=f),np.flatnonzero(outer==f)
        inner = classical.folds(ids["train"][tr],4,"inner"+str(f))
        raw = {q:np.empty((len(tr),k[q])) for q in qs}
        for j in range(4):
            ok = inner==j
            pred, = predict(tr[~ok],[x["train"][tr[ok]]])
            for q in qs:
                raw[q][ok] = pred[q]
        hold, = predict(tr,[x["train"][held]])
        priors = train_priors(y["train"].iloc[tr],weights["train"][tr],k)
        result = calibrated(raw,y["train"].iloc[tr],weights["train"][tr],priors,hold)
        oof[held] = pack(result)
        contexts[f,held] = oof[held]
        for j in range(4):
            ix = np.flatnonzero(inner==j)
            inside = tr[inner!=j]
            priors = train_priors(y["train"].iloc[inside],weights["train"][inside],k)
            half = classical.folds(ids["train"][tr[ix]],2,f"hsv-v12-inner-cal|{f}|{j}")
            for h in (0,1):
                c,e = ix[half!=h],ix[half==h]
                result = calibrated({q:raw[q][c] for q in qs},y["train"].iloc[tr[c]],weights["train"][tr[c]],
                                    priors,{q:raw[q][e] for q in qs})
                contexts[f,tr[e]] = pack(result)
        print("Public baseline: completed held-person fold",f+1,"of 5.",flush=True)
    arrays["train_p"],arrays["train_context_p"] = oof,contexts
    for key,val in arrays.items():
        if array_digest(val)!=spec["arrays_sha256_npy"][key]:
            raise ValueError("Rebuilt classical array differs: "+key)
    if set(arrays)!=set(spec["arrays_sha256_npy"]):
        raise ValueError("Classical input inventory differs")
    file_bytes = bank_archive(arrays)
    if sha_bytes(file_bytes)!=spec["projected_zip_sha256"]:
        raise ValueError("Public-only compressed input identity differs")
    with destination.open("xb") as stream:
        stream.write(file_bytes)
    print("Public baseline projection matches all",len(arrays),"original numerical fields.",flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("official", "cpu_archive", "destination", "work"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    lock = json.loads(Path(__file__).with_name("public_baseline_lock.json").read_text())
    rebuild(args.official, args.cpu_archive, args.destination, args.work, lock)
