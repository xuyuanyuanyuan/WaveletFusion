"""Run GPU methods in sequence. A failed method has its own log and can be resumed."""
from pathlib import Path
import sys,subprocess,os,shutil,time
here=Path(__file__).resolve().parent
(here/'log').mkdir(exist_ok=True)
def say(*args): print(time.strftime('%m-%d %H:%M:%S'),*args,flush=True)
def run(label,args):
 # Reserve measured peak scratch for one source group plus a safety margin.
 reserve=295e6 if label=='PRISM-VQ' else 180e6
 if shutil.disk_usage(here).free<reserve: raise OSError('Too little disk to continue')
 logfile=here/'log'/(label+'.log')
 say('start',label,'free',shutil.disk_usage(here).free//1000000,'MB')
 with logfile.open('a',encoding='utf8') as f:
  cp=subprocess.run([sys.executable,'-B','-u','-X','utf8']+args,cwd=here,stdout=f,stderr=subprocess.STDOUT)
 say('finished',label,cp.returncode)
 if cp.returncode:
  say(logfile.read_text(encoding='utf8',errors='replace')[-900:])
 return cp.returncode==0
if __name__=='__main__':
 models=sys.argv[1:] or ['MLP','LSTM','XGBoost','StockMixer','Transformer','PatchTST','HireVAE','RSAP-DFM','PRISM-VQ','Kronos']
 bad=[]
 for m in models:
  if m=='Kronos':
   ok=run('smoke-Kronos',['kronos_night.py','--check']) and run(m,['kronos_night.py'])
  else:
   script='temporal.py' if m in ('MLP','StockMixer','Transformer','PatchTST','LSTM') else 'factors_night.py'
   ok=run(m,['tree_gpu.py'] if m=='XGBoost' else [script,'--model',m])
   ok=run(m+'-account',['allocate.py','learn','--model',m]) and ok
  if not ok:bad.append(m)

 say('failures',bad)
 sys.exit(int(bool(bad)))
