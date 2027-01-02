"""Limit disk use to confirmed final scores, trial curves and accounts. No user data paths are accepted."""
from data import HERE, OUT, DIRS, sha
from pathlib import Path
import json,shutil
def finish_trials(model,src):
 import os
 if os.getenv('WF_DROP_SCRATCH')!='1':return
 assert model in ('MLP','LSTM','Transformer','PatchTST','StockMixer','HireVAE','RSAP-DFM','PRISM-VQ')
 assert src in DIRS
 folder=(OUT/'learn'/model)
 root=folder/('trials_'+src)
 # Only scratch arrays created by this run after hash validation of selected scores.
 if not root.is_dir():return
 assert root.resolve().parent.parent.parent==(HERE/'results').resolve()
 for t in DIRS[src]:
  sub=folder/(src+'_'+t);done=sub/'complete.json'
  if not done.is_file() or not (sub/'validation.csv').is_file():return
  for file,h in json.loads(done.read_text()).items():
   assert (sub/file).parent==sub and sha(sub/file)==h
 gone={}
 for file in list(root.glob('*.npy'))+list(root.glob('*.pt')):
  assert file.resolve().parent==root.resolve() and not file.is_symlink()
  assert file.name.startswith(('pre_','pred_','final_')) or file.name[0].isdigit()
  gone[file.name]=sha(file)
 if gone:
  (root/'scratch_hashes.json').write_text(json.dumps(gone,indent=1))
  for name in gone:(root/name).unlink()
  print('Released recomputable training scratch',model,src,len(gone),'files. Free MB',shutil.disk_usage(HERE).free//1000000,flush=True)
if __name__=='__main__':
 for mod in ('MLP','LSTM','Transformer','PatchTST','StockMixer','HireVAE','RSAP-DFM','PRISM-VQ'):
  for s in DIRS:finish_trials(mod,s)
