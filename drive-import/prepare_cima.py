"""Prepare a uniform donor-capped raw RNA cohort from the verified CIMA release."""
import argparse,json,pathlib,time
import numpy as np,pandas as pd,scipy.sparse as sp,h5py,anndata as ad
from anndata.io import read_elem
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--cap',type=int,default=300);p.add_argument('--seed',type=int,default=0);args=p.parse_args()
LABELS={'CD4_CTL':'CD4 CTL','CD4_Tcm':'CD4 T memory','CD4_Tem':'CD4 T memory','CD4_Treg':'Treg','CD4_Tn':'CD4 T naive','CD8_CTL':'CD8 T memory','CD8_Tcm':'CD8 T memory','CD8_Tem':'CD8 T memory','CD8_Tn':'CD8 T naive','CD56_bright_NK':'NK CD56bright','Mature_NK':'NK','Terminal_NK':'NK','Naive_B':'B naive','Transitional_B':'B naive','Atypical_Bm':'B memory','Switched_Bm':'B memory','Unswitched_Bm':'B memory','Plasma':'Plasma','Plasmablast':'Plasma','MAIT':'MAIT','gdT1':'gdT','gdT2':'gdT','cMono':'CD14 Mono','ncMono':'CD16 Mono','DC':'cDC','pDC':'pDC'}
# Ambiguous helper, Tr1, intermediate monocytes, NKT and proliferating states remain unmapped.
started=time.time();dest=pathlib.Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
with h5py.File(args.input,'r',rdcc_nbytes=256*1024**2) as h:
 if 'layers/counts' not in h:raise ValueError('Missing verified raw-count layer')
 sample=read_elem(h['obs/sample']);rng=np.random.default_rng(args.seed)
 take=[]
 for donor in sorted(set(sample)):
  candidates=np.flatnonzero(np.asarray(sample)==donor)
  take.extend(rng.choice(candidates,min(args.cap,len(candidates)),replace=False))
 take=np.sort(take)
 obs=pd.DataFrame({'source_row':take,'sample':np.asarray(sample)[take]})
 for name in ['cell_type_l3','age','sex']:
  obs[name]=np.asarray(read_elem(h['obs/'+name]))[take]
 names=np.asarray(read_elem(h['obs/_index']))[take].astype(str)
 obs['cell_id']='CIMA:'+obs['sample'].astype(str)+':'+names
 if obs.cell_id.duplicated().any():raise ValueError('Duplicate CIMA cell IDs')
 obs.index=obs.cell_id
 obs['donor_id']='CIMA:'+obs['sample'].astype(str)
 obs['dataset']='CIMA';obs['population']='Chinese (CIMA)';obs['split']='external_test'
 obs['label']=obs.cell_type_l3.map(LABELS).fillna('__unmapped__')
 obs['assay']='DNBelab C4'
 genes=np.asarray(read_elem(h['var/_index'])).astype(str)
 csr=h['layers/counts'];ptr=csr['indptr'][:];ind=[];vals=[];outptr=[0]
 for j,row in enumerate(take):
  lo,hi=int(ptr[row]),int(ptr[row+1]);v=csr['data'][lo:hi]
  if not np.isfinite(v).all() or (v<0).any() or not np.allclose(v,np.rint(v),rtol=0,atol=1e-5):raise ValueError('Non-count expression')
  vals.append(v.astype(np.float32));ind.append(csr['indices'][lo:hi]);outptr.append(outptr[-1]+hi-lo)
  if j%10000==0:print('CIMA rows',j,'of',len(take),flush=True)
 X=sp.csr_matrix((np.concatenate(vals),np.concatenate(ind),np.asarray(outptr,dtype=np.int64)),shape=(len(take),len(genes)))
 if (np.asarray(X.sum(axis=1)).ravel()<=0).any():raise ValueError('Empty selected cells')
 var=pd.DataFrame({'gene_symbol':genes},index=genes)
 a=ad.AnnData(X=X,obs=obs,var=var)
 a.uns['count_source']='layers/counts';a.uns['cap_per_donor']=args.cap;a.uns['seed']=args.seed
 a.write_h5ad(dest,compression='gzip')
manifest={'dataset':'CIMA','raw_RNA_cells':6484974,'study_donors':428,'RNA_donors':int(obs.donor_id.nunique()),'selected_cells':len(obs),'mapped_cells':int(obs.label.ne('__unmapped__').sum()),'cap_per_donor':args.cap,'seed':args.seed,'input_count_layer':'layers/counts','used_for_training':False,'label_map':LABELS,'unmapped_categories':obs.loc[obs.label.eq('__unmapped__'),'cell_type_l3'].value_counts().to_dict(),'seconds':time.time()-started}
dest.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({k:v for k,v in manifest.items() if k!='label_map'},indent=2),flush=True)
