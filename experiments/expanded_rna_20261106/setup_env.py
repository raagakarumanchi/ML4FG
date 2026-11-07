import pathlib,subprocess,sys,os
base=pathlib.Path('/content/ml4fg_env')
def run(cmd):
 print('Installing:', ' '.join(map(str,cmd)),flush=True)
 subprocess.run(list(map(str,cmd)),check=True)
run([sys.executable,'-m','pip','install','uv'])
run(['uv','venv','--python','3.11',base])
py=base/'bin/python'
# Install model-independent analysis requirements first; use isolated Python 3.11.
run(['uv','pip','install','--python',py,'torch==2.5.1','numpy<2.3','pandas','scipy','scanpy','anndata','cellxgene-census>=1.16','datasets<3','huggingface_hub','gdown','h5py','seaborn','matplotlib','IPython','scikit-misc','scib','wandb','einops','leidenalg','packaging','psutil','setuptools','brisc'])
run(['uv','pip','install','--python',py,'--no-deps','git+https://github.com/bowang-lab/scGPT.git@cebd6fae'])
run([py,'-c','import torch, scgpt, cellxgene_census, scanpy; print("CUDA:", torch.cuda.is_available()); assert torch.cuda.is_available()'])
print('ENVIRONMENT_READY',py,flush=True)
