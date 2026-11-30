#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
umask 077
usage() {
    cat <<'USAGE'
Usage: bash tools/g8.sh COMMAND

  verify       Check the pinned environment, synthetic forecasts and survey CLI
  future       Run fieldwork workflows (use future --help for subcommands)
  status       Check the local historical kit and the selected E5 run (default)
  restore      Rebuild an E5 work directory from the frozen forecasts
  baseline     Replay the historical E1 through E5 study
  e6           Run the E6 roster-balancing comparison on the selected E5 run
  mixtures     Evaluate the historical mixture comparison
  help         Show this command list
USAGE
}

case "${1:-status}" in
    help|-h|--help) usage; exit 0 ;;
    verify|future|status|restore|baseline|e6|mixtures) ;;
    *) usage >&2; exit 2 ;;
esac
runner="${G8_PYTHON:-}"
if [[ -z "$runner" ]]; then
    if [[ -x .venv/bin/python ]]; then runner=.venv/bin/python; else runner=$(command -v python3); fi
fi
if [[ ${1-} == verify ]]; then
    if [[ $# -ne 1 ]]; then usage >&2; exit 2; fi
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    "$runner" -B tools/g8_future.py preflight
    "$runner" -B tools/g8_future.py verify-synthetic
    "$runner" -B -m unittest discover -v -s tests -p test_verified_fixes.py
    "$runner" -B -m unittest discover -v -s tests -p test_release.py
    "$runner" -B tests/run_survey_cli.py "$scratch/fieldwork"
    "$runner" -B -c 'import pathlib, sys; print("Verified survey CLI calls:", sum(1 for _ in pathlib.Path(sys.argv[1]).open()))' "$scratch/fieldwork/commands.jsonl"
    exit 0
fi
if [[ ${1-} == future ]]; then
    shift
    exec "$runner" -B tools/g8_future.py "$@"
fi
mkdir -p runs logs
kit="$root/release/G8_HumanSim"
action=status
if [[ $# -gt 0 ]]; then action=$1; fi
case "$action" in
    status) "$runner" tools/check.py "$root" ;;
    baseline)
        exec 9>runs/.baseline.lock
        flock -n 9 || { printf 'A G8 baseline replay is already running.\n' >&2; exit 2; }
        "$runner" tools/check.py "$root" --inputs-only
        run=$(mktemp -d "$root/runs/baseline-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
        name=$(basename "$run")
        if ! "$runner" -u "$kit/reproduce.py" --stage all --baseline public --inputs "$root/inputs" --work "$run" 2>&1 | tee "logs/$name.log"; then
            printf 'Strict replay stopped. See logs/%s.log. Use bash tools/g8.sh restore to audit the published E5 forecasts on this machine.\n' "$name" >&2
            exit 1
        fi
        "$runner" "$kit/audit_scores.py" --work "$run" | tee "$run/independent_scores.json"
        "$runner" tools/check.py "$root" --validate-full "$run"
        printf '%s\n' "$name" > runs/.last-verified.tmp
        mv runs/.last-verified.tmp runs/last-baseline.txt
        ;;
    restore) "$runner" tools/restore_reference.py "$root" ;;
    e6|mixtures)
        work=$("$runner" tools/check.py "$root" --e5-path)
        if [[ "$action" == e6 ]]; then
            run=$(mktemp -d "$root/runs/e6-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
            "$runner" tools/e6_primary.py --work "$work" --out "$run" | tee "$run/run.log"
        else
            run=$(mktemp -d "$root/runs/mixtures-XXXXXX")
            "$runner" tools/replay_mixtures.py "$work" "$run/mixtures.json" > "$run/run.log"
            printf 'Mixture replay: %s\n' "$run/mixtures.json"
        fi
        ;;
esac
