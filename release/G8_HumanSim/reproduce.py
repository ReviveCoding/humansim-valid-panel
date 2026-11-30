"""Replay the published nonfinal G8 HumanSim experiments in a new directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

KIT = Path(__file__).resolve().parent
ARCHIVE = KIT / "evidence/G8_HumanSim_E5_Evidence.zip"
ARCHIVE_SHA = "ed6a14b449fc3bd9ff4b3905cccc2d59ace6705d4f84950a834284d95c989689"
DIAG = Path("upstream/g8_diagnostics")
CONFIG = json.loads((KIT / "sources.json").read_text())
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def equal(left, right, label):
    if left != right:
        raise ValueError("Reference mismatch: " + str(label))


def unpack(archive, target):
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP CRC failed: " + archive.name)
        for member in z.namelist():
            if Path(member).is_absolute() or ".." in Path(member).parts:
                raise ValueError("Invalid archive member: " + member)
        z.extractall(target)
        declared = {}
        for row in (target / "SHA256SUMS.txt").read_text().splitlines():
            digest, name = row.split(maxsplit=1)
            equal(sha(target / name), digest, name)
            declared[name] = digest
        members = {name for name in z.namelist() if not name.endswith("/")}
        equal(set(declared), members - {"SHA256SUMS.txt"}, archive.name + " inventory")


def reference(work):
    equal(sha(ARCHIVE), ARCHIVE_SHA, ARCHIVE)
    ref = work / "reference"
    unpack(ARCHIVE, ref)
    sums = ref / "SHA256SUMS.txt"
    e5_sums = sums.read_bytes()
    unpack(ref / "baseline/G8_HumanSim_E4_Evidence.zip", ref)
    sums.rename(ref / "SHA256SUMS_E4.txt")
    sums.write_bytes(e5_sums)
    unpack(ref / "upstream.zip", ref / "upstream")
    return ref


LEGACY = "HumanSim_Valid_Methods_Implementation_and_Results.zip"
PUBLIC_LOCK = read(KIT / "public_baseline_lock.json")


def acquire(inputs, needed, baseline):
    available = {}
    for name, entry in CONFIG.items():
        if entry["group"] not in needed:
            continue
        if name == LEGACY and baseline == "public":
            continue
        bundled = KIT / "parent" / name
        if bundled.is_file():
            equal(sha(bundled), entry["sha256"], name)
            available[name] = bundled
            continue
        dest = inputs / name
        if not dest.exists():
            if entry["group"] == "owner":
                raise FileNotFoundError(f"Save the original {name} in {inputs} from {entry['url']}")
            with tempfile.TemporaryDirectory(dir=inputs) as temp:
                pending = Path(temp) / "download.zip"
                subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "180",
                                "-o", str(pending), entry["url"]], check=True)
                equal(sha(pending), entry["sha256"], name + " (release)")
                os.replace(pending, dest)
        equal(sha(dest), entry["sha256"], name)
        available[name] = dest
    return available


def public_projection(files, inputs, work):
    projected = inputs / "g8_public_classical_projection.zip"
    if not projected.exists():
        with tempfile.TemporaryDirectory(dir=inputs) as temp:
            output = Path(temp) / projected.name
            # Exit the fitting process before launching the independent stage workers.
            run(KIT / "public_baseline.py", files["official_2024_stata.zip"],
                files["HumanSim_Valid_v1_2_CPU_First_Evidence.zip"], output, work / "parent-refit")
            os.replace(output, projected)
    equal(sha(projected), PUBLIC_LOCK["projected_zip_sha256"], projected.name)
    return projected


def adapt_input_identity(tree, reference_dir):
    # Only the local input container and its provenance differ. Forecasts, scores and all
    # numerical commitments in the archived reference remain the independent acceptance targets.
    path = DIAG / "g8_e2"
    changes = ((path / "e1/inputs.py", PUBLIC_LOCK["source_zip_sha256"], PUBLIC_LOCK["projected_zip_sha256"]),
               (path / "experiment.py", '"source_archives":expected["source_archives"]', '"source_archives":e1.SOURCE_HASH'))
    receipts = {}
    for name, old, new in changes:
        source = (reference_dir / name).read_bytes()
        equal(source.count(old.encode()), 1, name)
        equal((tree / name).read_bytes(), source, name)
        (tree / name).write_bytes(source.replace(old.encode(), new.encode()))
        receipts[str(name)] = {"original": sha(reference_dir / name), "public": sha(tree / name)}
    # Keep both upstream inventories auditable. Validate every immutable input before deriving
    # the work-copy manifest. No forecast hash, fitted coefficient or result is recalculated here.
    for manifest in (path / "e1/SHA256SUMS.txt", path / "SHA256SUMS.txt"):
        rows = []
        for row in (reference_dir / manifest).read_text().splitlines():
            digest, name = row.split(maxsplit=1)
            equal(sha(reference_dir / manifest.parent / name), digest, name)
            rows.append(sha(tree / manifest.parent / name) + "  " + name)
        (tree / manifest).write_text("\n".join(rows) + "\n")
        receipts[str(manifest)] = {"original":sha(reference_dir / manifest), "public":sha(tree / manifest)}
    (tree / "public-input-adapter.json").write_text(json.dumps(receipts, indent=2) + "\n")


def run(script, *args):
    call = [sys.executable, str(script), *map(str, args)]
    print("RUN", script.parent.name + "/" + script.name, *map(str, args), flush=True)
    subprocess.run(call, check=True)


def validate_fields(actual, expected, keys):
    left, right = read(actual), read(expected)
    for key in keys:
        equal(left[key], right[key], str(actual) + "/" + key)


def early(tree, ref, inputs):
    e2 = tree / DIAG / "g8_e2"
    e1, e3 = e2 / "e1", tree / DIAG / "g8_e3"
    jobs = tree / "early"
    ed1, ed2 = jobs / "e1-results", jobs / "e2-results"

    def e1pass(mode, tag):
        run(e1 / "run.py", mode, "--sources", inputs, "--work", jobs / tag / "e1", "--results", ed1)

    def e2pass(mode, tag, output):
        run(e2 / "experiment.py", mode, "--sources", inputs, "--e1-work", jobs / tag / "e1",
            "--private", jobs / tag / "e2", "--evidence", output)

    e1pass("freeze", "first")
    e1pass("score", "first")
    e1pass("freeze", "second")
    run(e1 / "verify.py", "--sources", inputs, "--work", jobs / "first/e1", "--results", ed1,
        "--replay", jobs / "second/e1")
    original = ref / DIAG / "g8_e2"
    validate_fields(ed1 / "results.json", original / "e1/evidence/results.json",
                    ["dev_2024", "external_2020", "source_split_people", "panel_flow"])
    validate_fields(ed1 / "prediction_lock.json", original / "e1/evidence/prediction_lock.json",
                    ["protocol_sha256", "prediction_content_sha256"])
    for tag, out in (("first", ed2), ("second", jobs / "e2-second-results")):
        e2pass("freeze", tag, out)
        if tag == "first":
            e2pass("score", tag, out)
    param = ["--sources", inputs, "--e1-work", jobs / "first/e1", "--private", jobs / "first/e2",
             "--evidence", ed2]
    run(e2 / "verify_e2.py", *param, "--replay", jobs / "second/e2")
    run(e2 / "secondary_analysis.py", *param)
    run(e2 / "export_tables.py", ed2)
    validate_fields(ed2 / "prediction_lock.json", original / "evidence/prediction_lock.json",
                    ["content_sha256"])
    for name in ("arm_scores.csv", "factorial_contrasts.csv", "age_groups.csv", "secondary_contrasts.csv"):
        equal(sha(ed2 / name), sha(original / "evidence" / name), name)
    for tag in ("first", "second"):
        for mode in ("freeze", "nonfinal"):
            run(e3 / "run_e3.py", mode, "--sources", inputs, "--work", jobs / tag / "e3")
    main, second = jobs / "first/e3", jobs / "second/e3"
    run(e3 / "verify_e3.py", "--first", main, "--second", second, "--output", main / "verification.json")
    run(e3 / "verify_final_join.py", "--output", main / "join-verification.json")
    expected = ref / DIAG / "g8_e3/evidence"
    equal(read(main / "nonfinal.json"), read(expected / "nonfinal.json"), "E3 nonfinal")
    validate_fields(main / "lock.json", expected / "lock.json",
                    ["prediction_content_sha256", "final_prediction_sha256", "calibration_content_sha256"])
    return {"E1": "both populations and prediction lock", "E2": "4 CSVs byte-identical",
            "E3": "all nonfinal metrics, full and final prediction lock"}


def prepare_items(tree):
    diagnostics = tree / DIAG
    for item in ("contact", "protest", "petition"):
        for file in ("explore_prepare.py", "explore_alternatives.py"):
            run(diagnostics / file, "--item", item)


def bridge(tree, ref):
    diagnostics = tree / DIAG
    run(diagnostics / "explore_alternatives.py", "--exact-fold")
    for file in ("joint_psu.py", "clock_check.py", "check_analysis.py"):
        run(diagnostics / file)
    actual, reference_dir = diagnostics / "private", ref / "upstream/evidence"
    pairs = {"contact.json": "exploration_summary.json",
             "protest.json": "protest/exploration_summary.json", "petition.json": "petition/exploration_summary.json",
             "contact_same_fold.json": "exact_fold_summary.json", "clock.json": "clockcheck_summary.json",
             "joint_psu.json": "joint_psu.json", "validation.json": "validation.json"}
    for name, local in pairs.items():
        equal(read(actual / local), read(reference_dir / name), name)
    return {"E3-E4": "7 diagnostic JSONs"}


def external_and_anes(tree, ref, files):
    stage = tree / "e4"
    store = stage / "private"
    store.mkdir(exist_ok=True)
    for name, path in files.items():
        if CONFIG[name]["group"] == "gss":
            shutil.copyfile(path, store / name)
    code = stage / "code"
    out, expected = stage / "evidence", ref / "e4/evidence"
    out.mkdir()
    for name in ("protocol_lock.json", "protocol_addendum.json"):
        shutil.copyfile(expected / name, out / name)
    # The archived downloader expects this filename. Supply only input hashes
    # and remove the temporary file before either forecast program starts.
    external_hashes = {n: entry["sha256"] for n, entry in CONFIG.items() if entry["group"] == "gss"}
    equal(external_hashes, read(expected / "external_prediction_lock.json")["source_files_sha256"],
          "E4 external data releases")
    download_spec = out / "external_prediction_lock.json"
    download_spec.write_text(json.dumps({"source_files_sha256": external_hashes}))
    run(code / "fetch_public.py")
    download_spec.unlink()
    for script, arg in (("anes.py","freeze"), ("external.py","freeze"), ("anes.py","score"), ("external.py","score")):
        run(code / script, arg)
    for name in ("receipts.py", "joint.py", "e4_verify.py", "long_delay.py", "export_table.py"):
        run(code / name)
    equal({p.name for p in out.iterdir()}, {p.name for p in expected.iterdir()}, "E4 output inventory")
    for name in ("anes_prediction_lock.json", "external_prediction_lock.json"):
        actual, original = read(out / name), read(expected / name)
        actual.pop("created")
        original.pop("created")
        equal(actual, original, name)
    equal(sha(out / "paired_results.csv"), sha(expected / "paired_results.csv"), "E4 paired table")
    for name in ("anes_results.json", "external_results.json", "joint_psu_e4.json", "pre_results.json",
                 "response_composition.json", "independent_audit.json", "long_delay.json"):
        equal(read(out / name), read(expected / name), name)
    def receipt_values(document):
        for item in document["items"].values():
            for key in ("local_publication_utc_range", "local_receipt_utc_range"):
                first, last = item.pop(key)
                if not first or not first <= last:
                    raise ValueError("Invalid local receipt clock: " + key)
            lo, hi = item.pop("local_pair_compute_min_ms"), item.pop("local_pair_compute_max_ms")
            if not 0 <= lo <= hi:
                raise ValueError("Invalid local processing duration")
        return document
    equal(receipt_values(read(out / "receipt_replay.json")), receipt_values(read(expected / "receipt_replay.json")),
          "E4 replay and event-order checks")
    return {"E4": "11 newly generated outputs, all deterministic content and event-order checks"}


def late_stage(tree, ref):
    out = tree / "aggregate"
    out.mkdir(exist_ok=True)
    (tree / "private").mkdir(exist_ok=True)
    shutil.copytree(ref / "method", tree / "method")
    for file in ("base.py", "freeze.py", "score_study.py", "joint_study.py", "audit.py"):
        run(tree / "method" / file)
    expected = ref / "aggregate"
    validate_fields(out / "lock.json", expected / "lock.json", ["hashes","protocol_sha256"])
    for name in ("scores.csv","joint_contrasts.csv","conditional_contrasts.csv","matching_sensitivity.csv","variance_scenarios.csv"):
        equal(sha(out / name), sha(expected / name), name)
    timing = {"at_utc", "audit_utc", "scored_after_lock_utc"}
    def stable(value):
        if isinstance(value, dict):
            return {k:stable(v) for k,v in value.items() if k not in timing}
        if isinstance(value, list):
            return [stable(v) for v in value]
        return value
    required = set(read(expected / "clean_reproduction.json")["jsons_identical_after_removing_run_timestamps"])
    equal({p.name for p in out.glob("*.json")}, required, "E5 JSON output inventory")
    for name in sorted(required):
        actual = out / name
        equal(stable(read(actual)), stable(read(expected / actual.name)), actual.name)
    return {"E5": "19 probability blocks, 5 byte-identical CSVs and all 8 required JSONs"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["all", "e1-e3", "bridge", "e4", "e5", "extract"], default="all")
    ap.add_argument("--baseline", choices=["public","archive"], default="public")
    ap.add_argument("--inputs", type=Path, default=Path("inputs"))
    ap.add_argument("--work", type=Path, required=True)
    opts = ap.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        ap.error("Run Python without optimization (-O/PYTHONOPTIMIZE) so experiment assertions remain active.")
    work, inputs = opts.work.resolve(), opts.inputs.resolve()
    if work == KIT or (work.exists() and (not work.is_dir() or any(work.iterdir()))):
        ap.error("Choose a new or empty working directory.")
    if inputs == work or inputs.is_relative_to(work):
        ap.error("--inputs must be outside --work.")
    os.umask(0o077)
    work.mkdir(parents=True, exist_ok=True)
    ref = reference(work)
    if opts.stage == "extract":
        print("Published source and reference tables:", ref)
        return
    inputs.mkdir(parents=True, exist_ok=True)
    os.environ.update(dict.fromkeys(THREADS, "1"))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    need = {"owner", "anes"}
    if opts.stage in ("bridge", "all"):
        need.add("clock")
    if opts.stage in ("e4", "all"):
        need.add("gss")
    files = acquire(inputs, need, opts.baseline)
    if opts.baseline == "public":
        files[LEGACY] = public_projection(files, inputs, work)
    tree = work / "run"
    shutil.copytree(ref / "upstream", tree / "upstream")
    rebuilding_e4 = opts.stage in ("all", "e4")
    shutil.copytree(ref / "e4", tree / "e4",
                    ignore=shutil.ignore_patterns("evidence") if rebuilding_e4 else None)
    if opts.baseline == "public":
        adapt_input_identity(tree, ref)
    local = tree / "upstream/g8_analysis_inputs"
    local.mkdir(exist_ok=True)
    for name, path in files.items():
        if CONFIG[name]["group"] != "gss":
            shutil.copyfile(path, local / name)
    results = {}
    if opts.stage in ("all", "e1-e3"):
        results.update(early(tree, ref, local))
    if opts.stage in ("all", "bridge", "e4"):
        prepare_items(tree)
    if opts.stage in ("all", "bridge"):
        results.update(bridge(tree, ref))
    if opts.stage in ("all", "e4"):
        results.update(external_and_anes(tree, ref, files))
    if opts.stage in ("all", "e5"):
        results.update(late_stage(tree, ref))
    log = {"stage":opts.stage, "baseline":opts.baseline, "checked":results, "inputs_sha256":
           {k:sha(v) for k,v in files.items()}, "final_outcomes_scored":0}
    (work / "verification.json").write_text(json.dumps(log, indent=2) + "\n")
    print("PASS", ", ".join(results), "Results:", work)


if __name__ == "__main__":
    main()
