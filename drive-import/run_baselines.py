"""Execute the repository's baseline computations in fresh, paired output directories."""
import os, sys, json, argparse, pathlib, datetime, traceback, shutil
p=argparse.ArgumentParser()
p.add_argument('--model',choices=['scgpt','tf'],required=True)
p.add_argument('--run-root',required=True)
p.add_argument('--existing-scgpt',default='')
a=p.parse_args()
root=pathlib.Path(a.run_root);root.mkdir(parents=True,exist_ok=True)
os.environ['MPLBACKEND']='Agg'
os.environ['SCGPT_OUT_DIR']=str(root/'scgpt')
os.environ['TF_OUT_DIR']=str(root/'transcriptformer')
os.environ['SCGPT_RUN_DIR']=str(root/'scgpt/full')
os.environ['SCGPT_QUICK']='0';os.environ['TF_QUICK']='0'
status=root/(a.model+'_status.json')
def state(s,**kw):status.write_text(json.dumps({'status':s,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw},indent=2))
state('starting')
if a.model=='scgpt' and a.existing_scgpt:
    # Reuse immutable input data only, never previous embeddings or predictions.
    old=pathlib.Path(a.existing_scgpt)
    target=root/'scgpt/full'
    for sub,names in {'data':['counts_subset.h5ad','obs_meta.parquet'],'model':['scGPT_human']}.items():
        (target/sub).mkdir(parents=True,exist_ok=True)
        for name in names:
            src=old/sub/name;dst=target/sub/name
            if src.exists() and not dst.exists():
                # Symlinks avoid duplicating large caches; notebooks read these inputs only.
                dst.symlink_to(src.resolve(),target_is_directory=src.is_dir())
filename='01_scgpt_frozen_baseline.ipynb' if a.model=='scgpt' else '02_transcriptformer_frozen_baseline.ipynb'
nb=json.loads((pathlib.Path(__file__).parent/filename).read_text())
# Execute scientific computations and tables; omit ad hoc rerun/debug cells and plots.
indices=([2,4,5,6,8,10,13,16,20,22,24,26,28,30,33,38,44,46] if a.model=='scgpt' else
         [2,5,6,7,11,13,15,16,18,20,27,29,31,32,35,41,44,46,49])
ns={'__name__':'__main__'}
try:
    for i in indices:
        source=''.join(nb['cells'][i]['source'])
        if a.model=='scgpt' and i==4:
            source=source.split('if IN_COLAB and not')[0]  # environment prepared before launch; no kernel restarts
        if a.model=='tf' and i==2:
            source+='\nSCGPT_RUN_DIR = os.environ["SCGPT_RUN_DIR"]\nCKPT_ROOT = str(Path(__file__).parent) if False else os.environ.get("ML4FG_TF_CKPT", DRIVE_ROOT + "/transcriptformer_checkpoints")\nRUN_ASSAY_SWAP = False\n'
        if a.model=='tf' and i==6:
            # Avoid hidden model changes caused by later interactive cells.
            source+='\nTF_ALLOW_SLOW_ATTENTION = False\n'
        print(f'=== {a.model} source cell {i} ===',flush=True)
        state('running',source_cell=i)
        exec(compile(source,filename+f':cell{i}','exec'),ns)
        if a.model=='scgpt' and i==2:
            ns['RUN_MS_BENCHMARK']=False  # independent optional benchmark; focus on requested immune cohorts
        if a.model=='scgpt' and i==13:
            saved=root/'scgpt/full/data/splits.csv'
            if a.existing_scgpt:
                old=pathlib.Path(a.existing_scgpt)/'data/splits.csv'
                if old.exists() and old.read_bytes()!=saved.read_bytes():
                    raise ValueError('Regenerated splits differ from existing run. Inspect before reusing paired comparisons.')
        if a.model=='tf' and i==11:
            ns['cells'][ns['COLS']].to_csv(ns['DIRS']['data']/'splits.csv',index=False)
    state('completed',output=str(ns.get('OUT')))
except BaseException:
    state('failed',error=traceback.format_exc())
    raise
