"""Evaluate the frozen scGPT source probes on a separately prepared CIMA RNA cohort."""
import sys,os,json,pathlib,traceback
os.environ['MPLBACKEND']='Agg'
root=pathlib.Path(sys.argv[1]);counts=pathlib.Path(sys.argv[2]);target_dataset=sys.argv[3] if len(sys.argv)>3 else 'CIMA';out=root/('external_results/scgpt_'+target_dataset);out.mkdir(parents=True,exist_ok=True)
status=out/'status.json'
try:
 status.write_text(json.dumps({'status':'loading_source_and_target'}))
 nb=json.loads((pathlib.Path(__file__).parent/'01_scgpt_frozen_baseline.ipynb').read_text());ns={'__name__':'__main__'}
 for i in [2,4,5]:
  code=''.join(nb['cells'][i]['source'])
  if i==4:code=code.split('if IN_COLAB and not')[0]
  exec(compile(code,f'source-cell-{i}','exec'),ns)
 ns['DIRS']={'model':root/'scgpt/full/model'}
 exec(''.join(nb['cells'][8]['source']),ns)
 import numpy as np,pandas as pd,anndata as ad,hashlib
 source=pd.read_csv(root/'scgpt/full/data/splits.csv');classes=sorted(source.label.unique());mapping={c:i for i,c in enumerate(classes)}
 source['y']=source.label.map(mapping).astype(int)
 E=np.load(root/'scgpt/full/embeddings/scgpt_cls_embeddings.npy',mmap_mode='r')
 rows=pd.read_csv(root/'scgpt/full/embeddings/scgpt_cls_embeddings_rows.csv')
 if not np.array_equal(rows.soma_joinid.to_numpy(),source.soma_joinid.to_numpy()):raise ValueError('Source embedding identity mismatch')
 target=ad.read_h5ad(counts)
 if not target.obs.cell_id.is_unique:raise ValueError('Duplicate external IDs')
 if not bool(target.uns.get('raw_counts_verified',False)) and target.uns.get('count_source')!='layers/counts':raise ValueError('Unexpected external count provenance')
 ns.update(CLASSES=classes,vocab_genes=set(ns['vocab'].get_stoi()))
 code=''.join(nb['cells'][20]['source']).split('\nemb_cache =')[0];exec(code,ns)
 exec(''.join(nb['cells'][24]['source']),ns)
 status.write_text(json.dumps({'status':'embedding_external_RNA','cohort':target_dataset,'cells':target.n_obs}))
 # Fresh embeddings; never accept cache on row count alone.
 Q=ns['embed_adata'](target,gene_col='gene_symbol')
 if len(Q)!=target.n_obs or not np.isfinite(Q).all():raise ValueError('Invalid target embeddings')
 np.save(out/'embeddings.npy',Q);target.obs[['cell_id','donor_id','label']].to_csv(out/'embedding_rows.csv',index=False)
 kept=target.obs.label.isin(classes).to_numpy();yt=target.obs.label.map(mapping).fillna(-1).to_numpy(dtype=int)
 coverage={'all_cells':target.n_obs,'evaluated_cells':int(kept.sum()),'RNA_donors':int(target.obs.donor_id.nunique()),'excluded_labels':target.obs.loc[~kept,'label'].value_counts().to_dict(),'target_used_for_training':False}
 (out/'coverage.json').write_text(json.dumps(coverage,indent=2))
 if not kept.any():raise ValueError('No harmonized target labels overlap source classes')
 metrics=[]
 for dataset in ['OneK1K','AIDA']:
  tr=(source.dataset.eq(dataset)&source.split.eq('train')).to_numpy();va=(source.dataset.eq(dataset)&source.split.eq('val')).to_numpy()
  status.write_text(json.dumps({'status':'evaluating','source':dataset}))
  lp=ns['fit_linear_probe'](E[tr],source.y.to_numpy()[tr],E[va],source.y.to_numpy()[va])
  probas={'scGPT+LR':lp(Q[kept]),'scGPT+kNN':ns['knn_predict'](E[tr],source.y.to_numpy()[tr],Q[kept])}
  for method,P in probas.items():
   pred=P.argmax(1);obs=target.obs.loc[kept]
   record={'source':dataset,'target':target_dataset,'method':method,**ns['cls_metrics'](yt[kept],pred)}
   record.update(ns['donor_bootstrap'](yt[kept],pred,obs.donor_id.to_numpy()));metrics.append(record)
   pd.DataFrame({'cell_id':obs.cell_id,'donor_id':obs.donor_id,'true':obs.label,'pred':[classes[i] for i in pred],'confidence':P.max(1)}).to_csv(out/f'{dataset}_{method}_predictions.csv.gz',index=False)
 pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
 status.write_text(json.dumps({'status':'completed',**coverage},indent=2))
except BaseException:
 status.write_text(json.dumps({'status':'failed','error':traceback.format_exc()},indent=2));raise
