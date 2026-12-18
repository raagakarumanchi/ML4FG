
import os, sys, pathlib, json
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
import numpy as np, pandas as pd, anndata as ad
from brisc import SingleCell
root=pathlib.Path(sys.argv[1]); out=root/"brisc_exploratory"; out.mkdir(exist_ok=True)
meta=pd.read_csv(root/"scgpt/full/data/splits.csv")
a=ad.read_h5ad(root/"scgpt/full/data/counts_subset.h5ad", backed="r")
if a.obs.soma_joinid.duplicated().any(): raise ValueError("Duplicate source IDs")
rows=pd.Index(a.obs.soma_joinid).get_indexer(meta.soma_joinid)
if (rows<0).any(): raise ValueError("Missing source IDs")
keep=np.sort(np.random.default_rng(0).choice(len(rows),min(20000,len(rows)),replace=False))
b=a[rows[keep]].to_memory(); a.file.close()
b.obs=meta.iloc[keep].set_index(meta.soma_joinid.iloc[keep].astype(str))
b.var_names=b.var.feature_name.astype(str)
b.obs.index.name=None; b.var.index.name=None
sc=SingleCell(b,num_threads=8).skip_qc().hvg().normalize(method="logCP10k").pca().neighbors().shared_neighbors().cluster(resolution=[0.5,1.0]).umap(seed=0)
if not np.array_equal(np.asarray(sc.obs_names).astype(str), b.obs_names.to_numpy().astype(str)): raise ValueError("Brisc row order changed")
sc.obs.to_pandas().to_csv(out/"cells.csv",index=False)
np.save(out/"pca_exploratory.npy",sc.obsm["pca"]); np.save(out/"umap.npy",sc.obsm["umap"])
for col in ["population","dataset","label","split"]: sc.plot_umap(col,str(out/("umap_"+col+".png")))
(out/"manifest.json").write_text(json.dumps({"status":"completed","cells":b.n_obs,"seed":0,"purpose":"exploratory only; fitted jointly on sampled cells; not the train-only PCA+LR benchmark"},indent=2))
print("Brisc exploration completed",out,flush=True)
