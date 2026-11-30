"""Measure an exact-hash failure at the parent calibration prediction on this CPU."""
import argparse
import io
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_info
from check import read, require, sha


def main(root):
    kit=root/'release/G8_HumanSim'
    sys.path.insert(0,str(kit))
    import public_baseline as parent
    spec=read(kit/'public_baseline_lock.json')
    projected=root/'inputs/g8_public_classical_projection.zip'
    require(sha(projected)==spec['projected_zip_sha256'],'Reference parent projection differs.')
    with tempfile.TemporaryDirectory(dir=root/'logs',prefix='.diagnostic-') as tmp:
        work=Path(tmp)
        try:
            parent.rebuild(root/'inputs/official_2024_stata.zip',
                           kit/'parent/HumanSim_Valid_v1_2_CPU_First_Evidence.zip',
                           work/'projection.zip',work/'refit',spec)
        except ValueError as exc:
            require(str(exc).startswith('Deployment baseline differs at '),'Unexpected failure: '+str(exc))
            trace=exc.__traceback__
            while trace.tb_next:
                trace=trace.tb_next
            local=trace.tb_frame.f_locals
            key=local['tag']+'_p'
            got=local['arrays'][key]
            with ZipFile(projected) as z, np.load(io.BytesIO(z.read('humansim_methods_v1/data/nonfinal_router.npz')),allow_pickle=False) as a:
                reference=a[key]
            delta=np.abs(got-reference)
            result=dict(status='strict hash mismatch',field=key,shape=list(got.shape),
                        differing_values=int(np.count_nonzero(delta)),max_absolute_difference=float(delta.max()),
                        mean_absolute_difference=float(delta.mean()),reference_npy_sha256=spec['arrays_sha256_npy'][key],
                        local_npy_sha256=parent.array_digest(got),blas=[(e.get('architecture'),e.get('version'))
                        for e in threadpool_info() if e.get('internal_api')=='openblas'],final_outcomes_read=0)
        else:
            result=dict(status='full public parent refit passed',sha256=sha(work/'projection.zip'))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    main(ap.parse_args().root.resolve())
