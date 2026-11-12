"""Frozen TranscriptFormer transfer to CIMA; raw RNA, explicit assay fallback and row identities."""
import os,sys,json,pathlib,traceback,ast
os.environ['MPLBACKEND']='Agg'
root=pathlib.Path(sys.argv[1]);counts=pathlib.Path(sys.argv[2]);target_dataset=sys.argv[3] if len(sys.argv)>3 else 'CIMA';out=root/('external_results/TF_'+target_dataset);out.mkdir(parents=True,exist_ok=True);status=out/'status.json'
try:
 nb=json.loads((pathlib.Path(__file__).parent/'02_transcriptformer_frozen_baseline.ipynb').read_text());ns={'__name__':'__main__'}
 for i in [2,5,6,7,13,18]:
  if i==6:ns.update(SCGPT_RUN_DIR=str(root/'scgpt/full'),TF_OUT_DIR=str(root/'transcriptformer'))
  code=''.join(nb['cells'][i]['source'])
  if i==18:code=code.replace('soma_joinid','external_row')
  exec(compile(code,f'TF-source-cell-{i}','exec'),ns)
 import numpy as np,pandas as pd,anndata as ad,cellxgene_census
 source=pd.read_csv(root/'scgpt/full/data/splits.csv');classes=sorted(source.label.unique());mapping={c:i for i,c in enumerate(classes)};source['y']=source.label.map(mapping).astype(int)
 tfrows=pd.read_csv(root/'transcriptformer/full/embeddings/embeddings_rows.csv')
 if not np.array_equal(tfrows.soma_joinid.to_numpy(),source.soma_joinid.to_numpy()):raise ValueError('TF source row mismatch')
 ns['CLASSES']=classes
 base=json.loads((pathlib.Path(__file__).parent/'01_scgpt_frozen_baseline.ipynb').read_text())
 exec(''.join(base['cells'][24]['source']),ns)
 for node in ast.parse(''.join(nb['cells'][15]['source'])).body:
  if isinstance(node,ast.FunctionDef) and node.name=='subsample_genes':exec(compile(ast.Module(body=[node],type_ignores=[]),'subsample','exec'),ns)
 target=ad.read_h5ad(counts)
 if (not bool(target.uns.get('raw_counts_verified',False)) and target.uns.get('count_source')!='layers/counts') or not target.obs.cell_id.is_unique:raise ValueError('Invalid CIMA input provenance or identities')
 with cellxgene_census.open_soma(census_version=ns['CENSUS_VERSION']) as census:
  genes=cellxgene_census.get_var(census,'homo_sapiens',column_names=['feature_id','feature_name'])
 # Reject ambiguous gene-symbol mappings instead of picking an arbitrary Ensembl ID.
 genes=genes.drop_duplicates(['feature_name','feature_id']);genes=genes[~genes.feature_name.duplicated(keep=False)]
 symmap=genes.set_index('feature_name').feature_id
 ens=target.var.gene_symbol.map(symmap);valid=ens.notna().to_numpy()
 target=target[:,valid].copy();target.var['ensembl_id']=ens[valid].astype(str).to_numpy()
 target=target[:,~target.var.ensembl_id.duplicated()].copy();target.var_names=target.var.ensembl_id
 kept=target.obs.label.isin(classes).to_numpy();yt=target.obs.label.map(mapping).fillna(-1).to_numpy(dtype=int)
 if not kept.any():raise ValueError('No label overlap')
 work=pathlib.Path('/content/'+target_dataset+'_tf_work');work.mkdir(exist_ok=True)
 models=ns['TF_MODELS'];length=min(ns['TF_INFO'][m]['seq_len'] for m in models)
 metrics=[]
 for model in models:
  info=ns['TF_INFO'][model];prefix=out/model;prefix.mkdir(exist_ok=True)
  # DNBelab is a real platform shift. Use a checkpoint-defined unknown token only,
  # never falsely describe it as a 10x assay.
  assays=target.obs.assay.astype(str).unique()
  if len(assays)!=1:raise ValueError('Expected one assay per external study')
  token=str(assays[0]);assay_note='native assay token'
  if 'assay' in info['aux_cols']:
   vocab=info['aux_vocab'].get('assay',{})
   if token not in vocab:
    match=next((str(k) for k in vocab if str(k).casefold()==token.casefold()),None)
    if match is not None:token=match
   if token not in vocab:
    choices=[x for x in ['unknown','<unk>','unk'] if x in vocab]
    if not choices:raise ValueError(f'{model} has no supported {assays[0]} or explicit unknown assay token')
    token=choices[0];assay_note=str(assays[0])+' represented by checkpoint unknown token'
  ref=np.load(root/f'transcriptformer/full/embeddings/{model}_embeddings.npy',mmap_mode='r')
  if len(ref)!=len(source):raise ValueError('TF reference length mismatch')
  cols=target.var.ensembl_id.isin(info['genes']).to_numpy();parts=[]
  for shard,start in enumerate(range(0,target.n_obs,2000)):
   status.write_text(json.dumps({'status':'embedding_external_RNA','cohort':target_dataset,'model':model,'first_row':start}))
   a=target[start:start+2000,cols].copy();a.X,over=ns['subsample_genes'](a.X,length,np.random.default_rng(ns['SEED']+shard))
   a.obs['external_row']=np.arange(start,start+a.n_obs,dtype=np.int64);a.obs['assay']=token
   path=work/f'{model}_{shard:03}.h5ad';a.write_h5ad(path)
   ids,Ei=ns['embed_file'](model,path)
   if not np.array_equal(ids,a.obs.external_row.to_numpy()) or not np.isfinite(Ei).all():raise ValueError('Target TF row identity mismatch')
   parts.append(Ei);path.unlink()
  Q=np.concatenate(parts).astype(np.float32);np.save(prefix/'embeddings.npy',Q)
  target.obs[['cell_id','donor_id','label']].to_csv(prefix/'embedding_rows.csv',index=False)
  coverage={'all_cells':target.n_obs,'evaluated_cells':int(kept.sum()),'RNA_donors':int(target.obs.donor_id.nunique()),'mapped_genes':int(cols.sum()),'assay_input':token,'assay_note':assay_note,'target_used_for_training':False}
  (prefix/'coverage.json').write_text(json.dumps(coverage,indent=2))
  for dataset in ['OneK1K','AIDA']:
   tr=(source.dataset.eq(dataset)&source.split.eq('train')).to_numpy();va=(source.dataset.eq(dataset)&source.split.eq('val')).to_numpy()
   lp=ns['fit_linear_probe'](ref[tr],source.y.to_numpy()[tr],ref[va],source.y.to_numpy()[va])
   for method,P in {'LR':lp(Q[kept]),'kNN':ns['knn_predict'](ref[tr],source.y.to_numpy()[tr],Q[kept])}.items():
    pred=P.argmax(1);obs=target.obs.loc[kept]
    record={'source':dataset,'target':target_dataset,'encoder':model,'head':method,**ns['cls_metrics'](yt[kept],pred)}
    record.update(ns['donor_bootstrap'](yt[kept],pred,obs.donor_id.to_numpy()));metrics.append(record)
    pd.DataFrame({'cell_id':obs.cell_id,'donor_id':obs.donor_id,'true':obs.label,'pred':[classes[i] for i in pred],'confidence':P.max(1)}).to_csv(prefix/f'{dataset}_{method}_predictions.csv.gz',index=False)
  pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
 status.write_text(json.dumps({'status':'completed','models':models},indent=2))
except BaseException:
 status.write_text(json.dumps({'status':'failed','error':traceback.format_exc()},indent=2));raise
