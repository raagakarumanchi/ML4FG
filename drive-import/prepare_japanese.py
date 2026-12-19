"""Stream only published RNA-bearing donor samples from E-GEAD-1053; preserve donor identity."""
import argparse, pathlib,json,requests,struct,zlib,io,tarfile,hashlib,concurrent.futures,traceback,time
import numpy as np,pandas as pd,scipy.sparse as sp,anndata as ad
from remotezip import RemoteZip
URL='https://ddbj.nig.ac.jp/public/ddbj_database/gea/experiment/E-GEAD-1000/E-GEAD-1053/E-GEAD-1053.processed.zip'
LABELS={'CD14_mono':'CD14 Mono','CD16_mono':'CD16 Mono','CD8_memory':'CD8 T memory','CD8_naive':'CD8 T naive','CD4_memory':'CD4 T memory','CD4_naive':'CD4 T naive','NK_cells':'NK','B_naive':'B naive','B_memory':'B memory','MAIT':'MAIT','Treg':'Treg','cDC':'cDC','pDC':'pDC','gDT':'gdT','Plasmablast':'Plasma'}
class InflateReader(io.RawIOBase):
 def __init__(self,response,method):self.it=response.iter_content(1024*1024);self.decoder=zlib.decompressobj(-15);self.buffer=b'';self.done=False;self.method=method
 def readable(self):return True
 def readinto(self,b):
  while len(self.buffer)<len(b) and not self.done:
   try:
    block=next(self.it);self.buffer+=self.decoder.decompress(block) if self.method==8 else block
   except StopIteration:self.buffer+=self.decoder.flush() if self.method==8 else b'';self.done=True
  n=min(len(b),len(self.buffer));b[:n]=self.buffer[:n];self.buffer=self.buffer[n:];return n

class NonSeekableMember(io.RawIOBase):
 def __init__(self,source):self.source=source
 def readable(self):return True
 def seekable(self):return False
 def readinto(self,b):
  block=self.source.read(len(b));n=len(block);b[:n]=block;return n

def load_sample(sample,info,cap,directory):
 dest=directory/(sample['sample']+'.h5ad')
 if dest.exists():
  a=ad.read_h5ad(dest)
  if a.uns.get('raw_counts_verified') and a.uns.get('cap_per_donor')==cap and a.obs.donor_id.nunique()==1 and str(a.obs.donor_id.iloc[0])==sample['donor_id']:return dest
  raise ValueError('Existing unverified sample cache')
 print('Reading RNA archive',sample['sample'],flush=True)
 start=info['offset'];r=requests.get(URL,headers={'Range':f'bytes={start}-{start+29}'},timeout=60,stream=True);r.raise_for_status()
 if r.status_code!=206:r.close();raise ValueError('Server did not honor byte range')
 header=struct.unpack('<4s5H3I2H',r.raw.read(30));r.close();offset=start+30+header[-2]+header[-1]
 response=requests.get(URL,headers={'Range':f'bytes={offset}-{offset+info["size"]-1}'},stream=True,timeout=120);response.raise_for_status()
 if response.status_code!=206:response.close();raise ValueError('Refusing whole ZIP response')
 matrix=None;annotation=None;genes=[];columns=None
 try:
  with tarfile.open(fileobj=io.BufferedReader(InflateReader(response,info['method']),buffer_size=1024*1024),mode='r|') as tar:
   for member in tar:
    if not member.isfile():continue
    if 'RNAexpMat_' in member.name and member.name.endswith('_count.txt'):
     parts=[]
     for frame in pd.read_csv(io.BufferedReader(NonSeekableMember(tar.extractfile(member)),buffer_size=1024*1024),sep='\t',index_col=0,chunksize=512):
      if columns is None:columns=frame.columns.astype(str)
      if not columns.equals(frame.columns.astype(str)):raise ValueError('RNA column order changed')
      values=frame.to_numpy(dtype=np.float32)
      if not np.isfinite(values).all() or (values<0).any() or not np.allclose(values,np.rint(values),rtol=0,atol=1e-5):raise ValueError('Not raw integer RNA counts')
      genes.extend(frame.index.astype(str));parts.append(sp.csr_matrix(values))
     matrix=sp.vstack(parts,format='csr').T.tocsr()
    elif 'CellAnnotationData_' in member.name and member.name.endswith('.txt'):
     annotation=pd.read_csv(io.BufferedReader(NonSeekableMember(tar.extractfile(member)),buffer_size=1024*1024),sep='\t',index_col=0)
    if matrix is not None and annotation is not None:break
 finally:response.close()
 if matrix is None or annotation is None:raise ValueError('RNA matrix or annotation absent')
 if not pd.Index(genes).is_unique or not annotation.index.is_unique or not columns.is_unique:raise ValueError('Duplicate cell or gene identities')
 rows=pd.Index(columns).get_indexer(annotation.index.astype(str))
 if (rows<0).any():raise ValueError('Annotated cells missing from RNA matrix')
 matrix=matrix[rows]
 if not np.allclose(np.asarray(matrix.sum(axis=1)).ravel(),annotation.nCount_RNA.to_numpy(),rtol=0,atol=1e-3):raise ValueError('RNA totals disagree with author nCount_RNA')
 seed=int(hashlib.sha256(('0:'+sample['donor_id']).encode()).hexdigest()[:16],16)
 keep=np.sort(np.random.default_rng(seed).choice(matrix.shape[0],min(cap,matrix.shape[0]),replace=False))
 obs=annotation.iloc[keep].copy();obs['source_barcode']=obs.index.astype(str);obs['cell_id']='Japanese_catalog:'+sample['sample']+':'+obs.source_barcode
 obs.index=obs.cell_id;obs.index.name=None
 obs['donor_id']=sample['donor_id'];obs['sample_id']=sample['sample'];obs['dataset']='Japanese_catalog';obs['population']='Japanese (catalog)';obs['split']='external_test';obs['assay']='10x multiome'
 obs['age']=sample['age'];obs['sex']=sample['sex'];obs['published_cohort']=sample['published_cohort'];obs['label']=obs.final_annotation.map(LABELS).fillna('__unmapped__')
 a=ad.AnnData(X=matrix[keep].astype(np.float32),obs=obs,var=pd.DataFrame({'gene_symbol':genes},index=genes));a.uns['raw_counts_verified']=True;a.uns['cap_per_donor']=cap;a.uns['source_RNA_cells']=matrix.shape[0];a.uns['count_source']='RNAexpMat_count.txt, checked against annotation nCount_RNA'
 temp=dest.with_suffix('.tmp.h5ad');a.write_h5ad(temp,compression='gzip');temp.replace(dest)
 print('Prepared',sample['sample'],a.n_obs,'cells',flush=True);return dest

def main():
 p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');p.add_argument('--cap',type=int,default=300);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 manifest=json.loads(pathlib.Path(a.manifest).read_text());samples=manifest['samples'];dest=pathlib.Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True);directory=dest.parent/'Japanese_catalog_donors';directory.mkdir(exist_ok=True)
 if len({x['donor_id'] for x in samples})!=len(samples):raise ValueError('Repeated donors in selected cohort')
 with RemoteZip(URL,timeout=60) as z:info={s['sample']:{'offset':z.getinfo(s['sample']+'.tar').header_offset,'size':z.getinfo(s['sample']+'.tar').compress_size,'method':z.getinfo(s['sample']+'.tar').compress_type} for s in samples}
 def fetch(s):
  for attempt in range(3):
   try:return load_sample(s,info[s['sample']],a.cap,directory)
   except (requests.RequestException,EOFError,zlib.error,tarfile.ReadError,OSError):
    if attempt==2:
     print('FAILED',s['sample'],traceback.format_exc(),flush=True);raise
    print('Retrying transfer',s['sample'],attempt+1,flush=True);time.sleep(2**(attempt+1))
   except Exception:
    print('FAILED',s['sample'],traceback.format_exc(),flush=True);raise
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  paths=list(pool.map(fetch,samples))
 cohorts=[ad.read_h5ad(p) for p in paths];combined=ad.concat(cohorts,join='outer',merge='same',fill_value=0)
 if not combined.obs.cell_id.is_unique or combined.obs.donor_id.nunique()!=len(samples):raise ValueError('Combined identity mismatch')
 combined.var['gene_symbol']=combined.var_names.astype(str);combined.uns['raw_counts_verified']=True;combined.uns['count_source']='RNAexpMat_count.txt, checked against annotation nCount_RNA';combined.uns['study_donors']=105;combined.uns['selected_RNA_donors']=len(samples)
 combined.write_h5ad(dest,compression='gzip')
 manifest.update(status='completed',available_source_RNA_cells=sum(int(c.uns['source_RNA_cells']) for c in cohorts),selected_cells=combined.n_obs,selected_RNA_donors=len(samples),cap_per_donor=a.cap,used_for_training=False,label_map=LABELS)
 dest.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2));print('Japanese catalog RNA cohort ready',dest,flush=True)
if __name__=='__main__':main()
