"""Real HireVAE, RSAP-DFM and PRISM-VQ night adapter. Use published training and PyTorch-only prediction classes."""
from temporal import *
import contextlib,io
FACT=SOURCE/'factor-baselines'
neur=import_module('factor_neural',FACT/'neural.py')
prism=import_module('prism_adapter',FACT/'prism.py')
def read_author():
 # Lightning fit, wandb and trainer-only utilities are not used in night17.
 # Retain the original init, load, freeze, and forward functions in the published modules.
 sys.path.insert(0,str(PR))
 from module.autoencoder import VQVAE
 f=PR/'trainer/train_ypred.py'
 src=ast.parse(f.read_text('utf-8'))
 env=dict(torch=torch,nn=nn,F=F,os=os,math=math,np=np,random=random,
          RankLoss=import_module('prism_rank',PR/'utils/rankloss.py').RankLoss)
 body=[]
 for x in src.body:
  if isinstance(x,ast.ImportFrom) and x.module and x.module.startswith('module.'):body.append(x)
  if isinstance(x,(ast.FunctionDef,ast.ClassDef)):
   if x.name=='GenerateReturn':
    x.bases=[ast.parse('nn.Module',mode='eval').body]
    x.body=[a for a in x.body if isinstance(a,ast.FunctionDef) and a.name in ('__init__','forward','load_pretrained_vqvae','freeze_vqvae')]
    # Compile the author's own suffix after z_q.detach(). A trained, frozen,
    # deterministic VQ representation is a function of the input day only.
    fun=copy.deepcopy(next(a for a in x.body if a.name=='forward'))
    bound=[i for i,v in enumerate(fun.body) if isinstance(v,ast.Assign) and ast.unparse(v.value)=='z_q.detach()']
    assert len(bound)==1
    fun.name='from_frozen_codes';fun.args.args.append(ast.arg(arg='z_q'))
    fun.body=fun.body[bound[0]+1:]
    x.body.append(fun)
   body.append(x)
 exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),str(f),'exec'),env)
 return VQVAE,env['GenerateReturn']
class DayBank:
 def __init__(self,b):
  self.b=b;self.m={};self.pr={};self.full={};self.labeled={}
  for k,p in b.pools.items():
   with np.load(CACHE/(k+'_state.npz')) as a:
    self.m[k]=torch.tensor(a['market'],device='cuda')
    self.pr[k]=torch.tensor(a['prior'],device='cuda')
   for i in range(p.start,p.n-1):
    ix=b.daily[k][i];self.full[k,i]=ix
    mask=np.flatnonzero(np.isfinite(p.y[i,p.ids[i]]))
    self.labeled[k,i]=ix if len(ix)==len(mask) else ix[torch.tensor(mask,device='cuda')]
 def at(self,day,labeled):
  k,i=day;a=(self.labeled if labeled else self.full)[day]
  return self.b.Xat(a,True),self.m[k][i-59:i+1],self.pr[k][i:i+1].expand(len(a),-1),self.b.Y[a] if labeled else None
def make(name,params,pre,ck,total):
 if name=='HireVAE':return neur.HireVAE(smoothing=params[1]).cuda()
 if name=='RSAP-DFM':return neur.RSAPDFM(epsilon=params[1]).cuda()
 cfg=prism.configuration(PR)
 if pre:return AUTHOR[0](cfg).cuda()
 cfg['predictor']['saved_model']=str(ck.resolve())
 with contextlib.redirect_stdout(io.StringIO()):net=AUTHOR[1](cfg,total).cuda()
 net.aux_weight=params[1]
 return net
def forward(net,name,item,pre=False):
 x,m,pri,y=item
 if name=='HireVAE':return net(x,m,y,update_regimes=True)
 if name=='RSAP-DFM':return net(x,y)
 if pre:return {'loss':net(x,pri,y[:,None])[3]}
 return prism.forward(net,x,pri,y)
def perday(net,name,db,day,labeled,pre=False):
 item=db.at(day,labeled)
 if name!='PRISM-VQ' or pre or not hasattr(db,'full') or os.environ.get('FJ_NOCACHE','')=='1':
  return forward(net,name,item,pre)
 x,_,pri,y=item
 if not hasattr(net,'_daymemo'):
  frozen=[net.encoder,net.quantizer,net.revin]
  assert all(not v.training and all(not p.requires_grad for p in v.parameters()) for v in frozen)
  net._daymemo={}
 key=(*day,labeled)
 if key not in net._daymemo:
  with torch.no_grad():
   code=net.quantizer(net.encoder(net.revin(x,mode='norm')))[0].detach()
   if not net._daymemo:
    # Confirm forward identity on the actual checkpoint before the first step.
    old=net.training;net.eval()
    ref=net(x,pri)
    out=net.from_frozen_codes(x,pri,code)
    for a,b in zip(ref,out):torch.testing.assert_close(a,b,rtol=1.e-6,atol=1.e-7)
    if old:prism.set_training(net)
   net._daymemo[key]=code
 code=net._daymemo[key]
 assert code.shape[0]==x.shape[0]
 z,_,_,_,aux=net.from_frozen_codes(x,pri,code)
 ans={'prediction':z.reshape(-1)}
 if y is not None:ans['loss']=F.mse_loss(ans['prediction'],y)+net.aux_weight*aux
 return ans
def step(loss,opt,params):
 opt.zero_grad(set_to_none=True)
 loss.backward()
 nn.utils.clip_grad_norm_(params,5.,foreach=True)
 opt.step()
def trainonce(net,name,days,db,optim,rng,sched,pre):
 losses=[]
 if name=='PRISM-VQ' and not pre:prism.set_training(net)
 else:net.train()
 if name=='RSAP-DFM':
  a,b=net.construction_parameters(),net.decoder_parameters()
  for j in rng.permutation(len(days)):
   for q in b:q.requires_grad_(False)
   x,_,_,y=db.at(days[j],True)
   loss=net(x,y,auxiliary=True)['loss']
   step(loss,optim[0],a)
   for q in b:q.requires_grad_(True)
   for q in a:q.requires_grad_(False)
   x,_,_,y=db.at(days[rng.integers(len(days))],True)
   loss2=net(x,y)['loss']
   step(loss2,optim[1],b)
   for q in a:q.requires_grad_(True)
   losses.append(loss2.detach())
 else:
  for i in (range(len(days)) if name=='HireVAE' else rng.permutation(len(days))):
   loss=perday(net,name,db,days[i],True,pre)['loss']
   step(loss,optim,net.parameters());losses.append(loss.detach())
   if sched is not None:sched.step()
 score=float(torch.stack(losses).mean());assert np.isfinite(score)
 return score
@torch.no_grad()
def predict(net,name,p,phase,db,pre):
 net.eval();days=p.step(phase)
 if name=='HireVAE':
  state=copy.deepcopy(net.state_dict())
  if phase=='ext':
   for i in p.step('year'):forward(net,name,db.at((p.key,i),False))
 if pre:
  assert phase=='val'
  scores=[forward(net,name,db.at((p.key,i),True),True)['loss'] for i in days[:-1]]
  return float(torch.stack(scores).double().mean()),None
 z=torch.cat([perday(net,name,db,(p.key,i),False)['prediction'].reshape(-1) for i in days]).cpu().numpy()
 if name=='HireVAE':net.load_state_dict(state)
 assert np.isfinite(z).all()
 return (decode_val(p,z) if phase=='val' else None),z
FGRID={'HireVAE':[(1e-4,.95),(3e-4,.95),(5e-5,.9),(5e-4,.99)],
       'RSAP-DFM':[(1e-4,.1),(3e-4,.1),(5e-5,.05),(5e-4,.2)],
       'VQVAE':[(1e-4,0),(3e-4,0),(5e-5,0)],
       'PRISM-VQ':[(1e-4,.01),(3e-4,.01),(5e-5,.001),(5e-4,.03)]}
def fit(name,s,db,targets,root,phase,seed,ix,pre=False,ck=None,epochs=None,cycle=None):
 cap,pat=(10,3) if pre else (16,4)
 if cycle is not None:
  assert name=='PRISM-VQ' and not pre
  cap=cycle
 expand=name in ('HireVAE','RSAP-DFM') and not pre
 par=FGRID['VQVAE' if pre else name][ix]
 days=db.b.alldays(s,phase);seed_all(seed);rng=np.random.default_rng(seed)
 net=make(name,par,pre,ck,cap*len(days));sched=None
 if name=='HireVAE':opt=torch.optim.Adam(net.parameters(),lr=par[0],fused=True)
 elif name=='RSAP-DFM':opt=[torch.optim.Adam(pp,lr=par[0],fused=True) for pp in (net.construction_parameters(),net.decoder_parameters())]
 else:
  opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=par[0],weight_decay=.01,fused=True)
  sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cap*len(days))
 info={p.key:dict(index=ix,params=par,epoch=0,loss=1e10,curve=[]) for p in targets}
 for ep in range(1,((2*cap if expand else cap) if phase=='val' else max(epochs.values()))+1):
  start=time.perf_counter()
  value=trainonce(net,name,days,db,opt,rng,sched,pre)
  for p in targets:
   t=p.key;d=info[t]
   if phase=='val':
    if ep-1-d['epoch']>=pat or (ep>cap and not d.get('extended',False)):continue
    error,z=predict(net,name,p,phase,db,pre)
    assert np.isfinite(error);d['curve'].append([value,error])
    if error<d['loss']:
     d.update(loss=error,epoch=ep)
     if pre:prism.save_pretrained(net,root/f'pre_{ix}_{t}.pt')
     else:np.save(root/f'pred_{ix}_{t}.npy',z)
    if ep==cap:d['extended']=(expand and d['epoch']==cap)
   elif ep==epochs[t]:
    if pre:prism.save_pretrained(net,root/f'final_{seed}_{t}.pt')
    else:
     for ph in ('year','ext'):
      _,z=predict(net,name,p,ph,db,False)
      save_scores(name,s,p,ph,seed,z)
  log(name,'pre' if pre else 'head',s,phase,seed,ix,'epoch',ep,'loss',round(value,8),'time',round(time.perf_counter()-start,1),'val',[(k,v['epoch']) for k,v in info.items()])
  if phase=='val' and all(ep-v['epoch']>=pat or (ep>=cap and not v.get('extended',False)) for v in info.values()):break
 return info
def groups(picks,targets):
 r={}
 for p in targets:r.setdefault(picks[p.key]['index'],[]).append(p)
 return r
def train(name,s,db):
 if done(name,s):return
 root=LEARN/name/('trials_'+s);root.mkdir(exist_ok=True,parents=True)
 targets=[db.b.pools[k] for k in DIRS[s]]
 before={p.key:dict(index=-1,epoch=0) for p in targets}
 if name=='PRISM-VQ':
  for ix in range(3):
   f=root/f'pre_{ix}.json'
   if not f.exists():write_json(f,fit(name,s,db,targets,root,'val',17,ix,True))
  for p in targets:
   trial=[json.loads((root/f'pre_{ix}.json').read_text())[p.key] for ix in range(3)]
   before[p.key]=min(trial,key=lambda a:a['loss'])
   write_json(path_of(name,s,p.key)/'pretrain.json',dict(best=before[p.key],all=trial))
 picked={}
 for pre_ix,tt in groups(before,targets).items():
  ck=None if pre_ix<0 else root/f'pre_{pre_ix}_{tt[0].key}.pt'
  # If the same pretraining configuration selects different epochs, split these targets.
  for pe in sorted(set(before[p.key]['epoch'] for p in tt)):
   bucket=[p for p in tt if before[p.key]['epoch']==pe]
   if pre_ix>=0:ck=root/f'pre_{pre_ix}_{bucket[0].key}.pt'
   for ix in range(len(FGRID[name])):
    f=root/f'head_{pre_ix}_{pe}_{ix}.json'
    if not f.exists():write_json(f,fit(name,s,db,bucket,root,'val',17,ix,False,ck))
   for p in bucket:
    trial=[json.loads((root/f'head_{pre_ix}_{pe}_{ix}.json').read_text())[p.key] for ix in range(len(FGRID[name]))]
    best=min(trial,key=lambda v:v['loss']);predroot=root
    # PRISM uses a cosine schedule. A longer schedule is a new validation
    # candidate; extending a run whose learning rate already hit zero is invalid.
    if name=='PRISM-VQ' and best['epoch']==16:
     plus=root/('cycle32_'+p.key);plus.mkdir(exist_ok=True)
     ix=best['index'];h=plus/'curve.json'
     if not h.exists():write_json(h,fit(name,s,db,[p],plus,'val',17,ix,False,ck,cycle=32))
     candidate=json.loads(h.read_text())[p.key];candidate['cycle']=32
     trial.append(candidate)
     if candidate['loss']<best['loss']:predroot=plus
    b=picked[p.key]=lock_model(name,s,p,trial)
    save_scores(name,s,p,'val',17,np.load(predroot/f'pred_{b["index"]}_{p.key}.npy'))
 for seed in SEEDS:
  for pre_ix,tt in groups(before,targets).items():
   need=[p for p in tt if not (path_of(name,s,p.key)/f'ext_{seed}.npy').exists()]
   if not need:continue
   epochs={p.key:before[p.key]['epoch'] for p in need}
   if name=='PRISM-VQ' and not all((root/f'final_{seed}_{p.key}.pt').exists() for p in need):
    fit(name,s,db,need,root,'year',seed,pre_ix,True,epochs=epochs)
   for pe in sorted(set(epochs.values())):
    for ix,group0 in groups(picked,[p for p in need if epochs[p.key]==pe]).items():
     for cycle in (None,32):
      group=[p for p in group0 if picked[p.key].get('cycle')==cycle]
      if group:
       ck=None if pre_ix<0 else root/f'final_{seed}_{group[0].key}.pt'
       fit(name,s,db,group,root,'year',seed,ix,False,ck,{p.key:picked[p.key]['epoch'] for p in group},cycle=cycle)
 for p in targets:complete(name,s,p)
 from housekeep import finish_trials
 finish_trials(name,s)
 log(name,s,'complete')
def check(db,names):
 p=db.b.pools['B'];item=db.at(('B',p.start+1),True)
 for name in names:
  ck=None
  if name=='PRISM-VQ':
   net=make(name,(1e-4,0),True,None,2);r=forward(net,name,item,True)
   r['loss'].backward();ck=CACHE/'samplepre.pt';prism.save_pretrained(net,ck)
   log('VQVAE check',float(r['loss'].detach()))
  net=make(name,FGRID[name][0],False,ck,2)
  r=forward(net,name,item);r['loss'].backward()
  net.eval();pred=forward(net,name,db.at(('B',p.start+1),False))['prediction']
  assert torch.isfinite(pred).all() and pred.numel()==len(item[0])
  log(name,'check',float(r['loss'].detach()),pred.shape)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--src',nargs='+',default=list(DIRS));a.add_argument('--model',nargs='+',default=['HireVAE','RSAP-DFM','PRISM-VQ']);a.add_argument('--check',action='store_true')
 args=a.parse_args()
 if not args.check:
  need=[]
  for name in args.model:
   if all(done(name,s) for s in args.src):log(name,'previously verified checkpoints available');continue
   flag=HERE/'log'/(name+'.cpu-active')
   if flag.exists():
    roster=CACHE/(name+'.cpu-src.json')
    if len(args.model)==1 and name=='PRISM-VQ' and roster.exists() and int(flag.read_text())==json.loads(roster.read_text())['pid']:
     cpu_src=json.loads(roster.read_text())['sources']
     args.src=[s for s in args.src if s not in cpu_src]
     log(name,'CPU sources',cpu_src,'GPU sources',args.src)
     if not args.src:continue
    else:log(name,'training on the CPU worker');continue
   need.append(name)
  if not need:sys.exit(0)
  args.model=need
 device();seed_all(17)
 torch.distributions.Distribution.set_default_validate_args(False)
 if 'PRISM-VQ' in args.model:AUTHOR=read_author()
 db=DayBank(XBank({k:Pool(k) for k in (['B'] if args.check else POOLS)}))
 if args.check:check(db,args.model)
 else:
  from allocate import runlearn
  for name in args.model:
   for s in args.src:
    train(name,s,db)
    for t in DIRS[s]:runlearn(name,s,db.b.pools[t])
