"""Reconstruct an E6 workspace from the published E5 locks and audit its scores on this machine."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from check import require, read, sha, validate_inputs, validate_work


def array_digest(arrays):
    h=hashlib.sha256()
    for key in sorted(arrays):
        v=np.ascontiguousarray(arrays[key])
        h.update(key.encode()+b'\0'+v.dtype.str.encode()+str(v.shape).encode()+v.tobytes())
    return h.hexdigest()


def main(root):
    kit=validate_inputs(root)
    sys.path.insert(0,str(kit))
    import reproduce as upstream
    snapshot=root/'inputs/G8_E5_frozen_forecasts.zip'
    cache=root/'inputs/g8_public_classical_projection.zip'
    require(sha(cache)==read(kit/'public_baseline_lock.json')['projected_zip_sha256'],'Parent cache hash differs.')
    require(snapshot.is_file(),'Place the verified local E5 forecast snapshot in inputs.')
    work=Path(tempfile.mkdtemp(prefix='reference-e5-',dir=root/'runs'))
    ref=upstream.reference(work)
    tree=work/'run'
    for folder in ('upstream','e4','method','aggregate'):
        shutil.copytree(ref/folder,tree/folder)
    upstream.adapt_input_identity(tree,ref)
    source=tree/'upstream/g8_analysis_inputs'
    source.mkdir(exist_ok=True)
    catalog=read(kit/'sources.json')
    for name,spec in catalog.items():
        if spec['group']=='anes':
            shutil.copyfile(root/'inputs'/name,source/name)
        elif spec['group']=='owner':
            src=cache if name==upstream.LEGACY else kit/'parent'/name
            shutil.copyfile(src,source/name)
    private=tree/'private'
    private.mkdir()
    locks=read(ref/'aggregate/lock.json')['hashes']
    with ZipFile(snapshot) as z:
        require(set(z.namelist())=={key+'.npz' for key in locks}|{'source.json'},'Snapshot inventory differs.')
        provenance=json.loads(z.read('source.json'))
        require(provenance['probability_blocks']==locks and len(locks)==19,'Source locks differ.')
        for key,digest in locks.items():
            filename=(key[:-6]+'_pt' if key.endswith('_panel') else key)+'.npz'
            target=private/filename
            with z.open(key+'.npz') as src,target.open('xb') as dst:
                shutil.copyfileobj(src,dst)
            with np.load(target,allow_pickle=False) as arrays:
                require(array_digest(arrays)==digest,'Published probability hash differs: '+key)
    raw=tree/'upstream/g8_diagnostics/private/inputs'
    raw.mkdir(parents=True,exist_ok=True)
    with ZipFile(root/'inputs/official_2024_stata.zip') as z:
        name=next(n for n in z.namelist() if n.endswith('.dta'))
        with z.open(name) as src,(raw/Path(name).name).open('wb') as dst:
            shutil.copyfileobj(src,dst)
    audit=subprocess.run([sys.executable,str(kit/'audit_scores.py'),'--work',str(work)],check=True,capture_output=True,text=True)
    (work/'independent_scores.json').write_text(audit.stdout)
    receipt={'stage':'reference-e5','baseline':'frozen-forecast replay',
             'checked':{'E5':'19 frozen probability blocks and 157 independently rescored rows'},
             'fresh_model_refit_on_this_path':False,'source_run':provenance['source_verification'],
             'final_outcomes_scored':0,'snapshot_sha256':sha(snapshot)}
    (work/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    validate_work(root,work)
    pointer=root/'runs'/('.last-e5-'+work.name+'.tmp')
    pointer.write_text(work.name+'\n')
    os.replace(pointer,root/'runs/last-e5.txt')
    print('PASS local audit of 19 frozen probability blocks, five tables and 157 rows:',work.name)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    main(ap.parse_args().root.resolve())
