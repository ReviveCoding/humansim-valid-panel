"""Prepare verified E5 consumer code and writable derived inputs in a private temporary tree."""
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from check import read, require, sha, validate_probability_lock

KIT = Path(__file__).resolve().parents[1] / 'release/G8_HumanSim'
# Imported by the pinned E1 input builder from the verified parent archive.
PARENT_MODULES = {'public_2020_transfer', 'classical', 'common', 'cpu_controls',
                  'inference', 'cpu_baselines', 'survey_check'}


def release_runner():
    spec = spec_from_file_location('g8_release_reproduce', KIT/'reproduce.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def analysis_workspace(work):
    """Only the existing forecast blocks and verified source archives are shared inputs."""
    require(__debug__, 'Run without Python optimization so release assertions remain active.')
    saved_run = work.resolve()/'run'
    release = release_runner()
    with TemporaryDirectory(prefix='g8-analysis-') as folder:
        tmp = Path(folder)
        ref = release.reference(tmp)
        expected = read(ref/'aggregate/lock.json')
        validate_probability_lock(read(saved_run/'aggregate/lock.json'), expected)
        table = Path('aggregate/joint_contrasts.csv')
        require(sha(saved_run/table) == sha(ref/table), 'E5 joint_contrasts.csv differs.')
        run = tmp/'run'
        for name in ('method', 'e4', 'upstream'):
            shutil.copytree(ref/name, run/name)
        public = (saved_run/'public-input-adapter.json').is_file()
        if public:
            release.adapt_input_identity(run, ref)

        hashes = {}
        for program in sorted(run.rglob('*.py')):
            relative = program.relative_to(run)
            digest = sha(program)
            require(sha(saved_run/relative) == digest, 'Changed E5 program: ' + str(relative))
            hashes[str(relative)] = digest
        (run/'aggregate').symlink_to(ref/'aggregate', target_is_directory=True)
        (run/'private').symlink_to(saved_run/'private', target_is_directory=True)
        inputs = Path('upstream/g8_analysis_inputs')
        (run/inputs).symlink_to(saved_run/inputs, target_is_directory=True)
        provenance = dict(e5_evidence_sha256=release.ARCHIVE_SHA,
                          consumer_setup_sha256=sha(Path(__file__)),
                          public_input_adapter=public, module_sha256=hashes)

        original_path = sys.path.copy()
        names = PARENT_MODULES | {Path(path).stem for path in hashes}
        displaced = {name: sys.modules.pop(name) for name in names if name in sys.modules}
        sys.path.insert(0, str(run/'method'))
        try:
            yield run, provenance
        finally:
            sys.path[:] = original_path
            # The archived modules bind dataset paths at import time.
            for name, module in list(sys.modules.items()):
                origin = vars(module).get('__file__') if module is not None else None
                if isinstance(origin, str) and Path(origin).is_relative_to(tmp):
                    del sys.modules[name]
            sys.modules.update(displaced)
