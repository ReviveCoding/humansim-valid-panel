"""Check the workstation installation and the upstream evidence before issuing a new run."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
from zipfile import ZipFile

KIT_HASH = 'bbe06edd20d2433c864b11ce50cfd283932fae7c35adabbbe822226cb32118d5'
ALL_STAGES = {'E1', 'E2', 'E3', 'E3-E4', 'E4', 'E5'}
TABLES = ('scores.csv', 'conditional_contrasts.csv', 'joint_contrasts.csv', 'matching_sensitivity.csv', 'variance_scenarios.csv')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validate_inputs(root):
    kit = root / 'release/G8_HumanSim'
    release = root / 'release/G8_HumanSim_Reproduction_Kit.zip'
    require(sha(release) == KIT_HASH, 'Release ZIP differs from the published package.')
    with ZipFile(release) as package:
        sums = package.read('G8_HumanSim/SHA256SUMS.txt')
    require((kit/'SHA256SUMS.txt').read_bytes() == sums, 'Release inventory differs.')
    with ZipFile(release) as package:
        for row in sums.decode().splitlines():
            digest, name = row.split(maxsplit=1)
            if name in {'G8_HumanSim_Reproduction_Guide_EN.md', 'sources.json'}:
                archived = package.read('G8_HumanSim/' + name)
                require(hashlib.sha256(archived).hexdigest() == digest,
                        'Reference member differs: ' + name)
                if name == 'sources.json':
                    catalog = json.loads(archived)
                    for source in catalog.values():
                        if source['group'] == 'owner':
                            source['url'] = 'urn:sha256:' + source['sha256']
                    require(read(kit/name) == catalog, 'Source catalog differs.')
            elif name == 'public_baseline.py':
                require(sha(kit/name) == 'fdf3a563147d68b0b6fc5f2d9a9aa47e39c3cb3325853e84edec9305d3e3a192',
                        'Projection implementation differs.')
            else:
                require(sha(kit/name) == digest, 'Release file differs: ' + name)
    require(sys.version_info[:3] == (3, 12, 14), 'Expected CPython 3.12.14.')
    for line in (kit/'requirements.txt').read_text().splitlines():
        name, version = line.split('==')
        require(metadata.version(name) == version, name + ' version differs.')
    expected = {name: item['sha256'] for name, item in read(kit/'sources.json').items() if item['group'] != 'owner'}
    require(len(expected) == 8, 'The eight public archives are required.')
    for name, digest in expected.items():
        require(sha(root/'inputs'/name) == digest, 'Public input differs: ' + name)
    return kit


def validate_probability_lock(actual, expected):
    require(len(expected['hashes']) == 19 and actual['hashes'] == expected['hashes'],
            'E5 probability lock differs.')
    cutoff = expected['calibration']['contact']['first14_end_exclusive']
    saved = actual.get('calibration', {}).get('contact', {}).get('first14_end_exclusive')
    require(type(saved) is int and saved == cutoff, 'E5 contact period cutoff differs.')


def validate_work(root, work, full=False):
    receipt = read(work/'verification.json')
    require(receipt['final_outcomes_scored'] == 0 and 'E5' in receipt['checked'], 'Missing E5 completion or final-label exclusion.')
    if full:
        require(receipt['stage'] == 'all' and receipt['baseline'] == 'public'
                and set(receipt['checked']) == ALL_STAGES, 'Incomplete public E1-E5 replay.')
    audit = read(work/'independent_scores.json')
    require(audit['score_rows_verified'] == 157 and audit['fields_per_row'] == 10 and
            audit['final_outcome_rows_read'] == 0, 'Independent score verification differs.')
    frozen = root/'release/G8_HumanSim/evidence/G8_HumanSim_E5_Evidence.zip'
    with ZipFile(frozen) as evidence:
        expected = json.loads(evidence.read('aggregate/lock.json'))
        validate_probability_lock(read(work/'run/aggregate/lock.json'), expected)
        for name in TABLES:
            require((work/'run/aggregate'/name).read_bytes() == evidence.read('aggregate/'+name), name + ' differs.')
    return work


def selected(root):
    for filename in ('last-baseline.txt', 'last-e5.txt'):
        pointer = root/'runs'/filename
        if pointer.is_file():
            value = pointer.read_text().strip()
            require(value and Path(value).name == value, 'Invalid run identifier.')
            return validate_work(root, root/'runs'/value, full=(filename == 'last-baseline.txt'))
    raise ValueError('A verified E5 run is needed. See README.md.')


def report_work_checks():
    print('PASS current receipts, 19-entry probability lock and five score/comparison tables.')
    print('Historical receipts report an E5 probability-block audit, a 157-row score audit and zero final outcomes scored/read.')
    print('Current probability arrays were not rehashed; scores were not recomputed.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--validate-full', type=Path)
    modes.add_argument('--e5-path', action='store_true')
    modes.add_argument('--inputs-only', action='store_true')
    args = ap.parse_args()
    root = args.root.resolve()
    validate_inputs(root)
    if args.validate_full:
        validate_work(root, args.validate_full.resolve(), full=True)
        report_work_checks()
        print('Historical receipt reports public E1-E5 completion.')
    elif args.e5_path:
        print(selected(root))
    elif args.inputs_only:
        print('PASS release, environment and eight public inputs.')
    else:
        print('PASS release, environment and eight public inputs.')
        work = selected(root)
        receipt = read(work/'verification.json')
        print('Receipt run:', work.name, '| recorded stages:', ', '.join(receipt['checked']))
        report_work_checks()
        print('E6 is available through bash tools/g8.sh e6.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, metadata.PackageNotFoundError) as exc:
        sys.exit('G8 check failed: ' + str(exc))
