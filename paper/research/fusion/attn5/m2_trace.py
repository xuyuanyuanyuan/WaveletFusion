"""Recover the full inference path from archived weights. No fitting in this file."""
from m2_fit import OUT, D, R, F, env, torch, np, SEEDS, DEV, flush, json, Extended, smooth96, price, Pool, dates, dump, save, statehash
from bridge import log
from router import basis
from network import weights
import sys,math
CASES=['match','read_A','read_D','no_prior','no_net','no_local','flat_scale','flat_time','no_enc_mem','now_energy','freeze','no_x','one_scale']
def center(t):
    return t-t.mean(-1,keepdim=True)
def summarise(x):
    return [float(t) for t in x.cpu().flatten()]
def trace(a,b,cross):
    q=cross.q(a[:,19:])
    k=cross.k(b).unfold(1,20,1)
    v=cross.v(b).unfold(1,20,1).transpose(-1,-2)
    p=((q.unsqueeze(-2)@k)/math.sqrt(8.)).softmax(-1)
    return (p@v).squeeze(-2),p.squeeze(-2),v.mean(-2)
@torch.no_grad()
def build(pp,sl,net,sample,seed,example):
    size=len(pp.idx)
    keep=pp.valid.bool()
    across={m:[] for m in ['match','no_x','no_local','flat_time','no_enc_mem']}
    stats={j:dict(count=0,peak=0.,recent5=0.,effective=0.,age=0.,lag=0.) for j in range(2)}
    for ids in torch.arange(len(pp.x),device=DEV).split(10):
        x=pp.x[ids]
        scale=net.center.expand_as(x[...,0])
        h=net.encoder(torch.cat([x,scale[...,None]],-1))
        now=h[:,95:]
        mem=smooth96(h,net.alpha())
        base=net.read(torch.cat((now,mem),-1)).transpose(-2,-1)+net.global_logits
        inst=net.read(torch.cat((now,now),-1)).transpose(-2,-1)+net.global_logits
        a,d=x[:,76:,:,0],x[:,76:,:,1]
        ca,wa,ma=trace(a,d,net.a_from_d)
        cd,wd,md=trace(d,a,net.d_from_a)
        cross=torch.stack([ca,cd],2)
        full=base+cross
        variants={'match':full,'no_x':base,'no_local':net.global_logits+cross,
                  'flat_time':base+torch.stack([ma,md],2),'no_enc_mem':inst+cross}
        for key,y in variants.items():
            z=center(y.softmax(-1).clamp_min(1.e-12).log())-center(net.global_logits)
            across[key].append(z)
        for j,w in enumerate([wa,wd]):
            ok=w[keep[ids]].double()
            ob=stats[j]
            ob['count']+=len(ok)
            ob['peak']+=float(ok.max(-1).values.sum())
            ob['recent5']+=float(ok[:,-5:].sum())
            ob['effective']+=float((1./ok.square().sum(-1)).sum())
            ob['age']+=float((ok*torch.arange(19,-1,-1,dtype=ok.dtype)).sum())
            if sample is not None and sample[0] in ids and seed==17:
                ii=int(torch.where(ids==sample[0])[0][0])
                jj=sample[1]
                example['paths'][j]=dict(time=summarise(w[ii,jj]),raw=summarise(x[ii,jj+95,:,j]),
                    local=summarise(center(base[ii,jj,j]-net.global_logits[j])),correction=summarise(center(cross[ii,jj,j])))
    across={m:torch.cat(q) for m,q in across.items()}
    en=pp.x[...,2]
    history=smooth96(en,net.alpha())
    prior=2.*history.unsqueeze(2)
    full=prior+.5*across['match']
    choices={'match':full,'no_prior':.5*across['match'],'no_net':prior.expand_as(full),
             'now_energy':2.*en[:,95:].unsqueeze(2)+.5*across['match'],
             'flat_scale':torch.zeros_like(full)}
    for key in ['no_local','flat_time','no_enc_mem','no_x']:
        choices[key]=prior+.5*across[key]
    # FIXED before this test signal. Use the first endpoint's per-stock weights.
    choices['freeze']=full[:,:1].expand_as(full)
    result={}
    for key,y in choices.items():
        z,raw,p=price(pp,sl,y[:,:,0],y[:,:,1],True)
        result[key]=z
        if key=='match':
            result['read_A']=sl.z(raw[:,:,0])
            result['read_D']=sl.z(raw[:,:,1])
            if sample is not None and seed==17:
                ii,jj=sample
                example['energy']=summarise(history[ii,jj])
                example['sigma']=float(pp.raw[ii,jj+95,2])
                example['score']=float(z[jj,pp.keys[ii]])
                for j,w in enumerate([p[ii,jj,0],p[ii,jj,1]]):
                    example['paths'][j].update(weights=summarise(w),z=float(raw[jj,pp.keys[ii],j]),
                        weighted=float((w*pp.x[ii,jj+95,:,j]).sum()))
            for j in range(2):
                ww=p[:,:,j][keep].double()
                stats[j].update(lag=float((ww@torch.tensor(basis()@np.arange(1.,121.))).sum()),
                    distribution=summarise(ww.sum(0)))
        if key=='flat_scale':
            # Separate equal weighting of all 120 *primitive* widths cannot be recovered from 16 bands.
            # Middle band index 7, from the fixed 16-column map, for a single-band diagnostic.
            s=torch.full_like(y,-torch.inf)
            s[:,:,:,7]=0.
            result['one_scale']=price(pp,sl,s[:,:,0],s[:,:,1],True)[0]
    return result,stats
@torch.no_grad()
def run(k):
    p=Pool(k)
    with np.load(p.p/'tape.npz') as f:p.t['amount']=f['amount']
    d=dates(p,'full')
    # One uninterrupted period, including contiguous warmup. Freeze uses first date only.
    sl=env.Slice(p,d)
    sampleday=len(d)//2
    selected=int(p.ids[d[sampleday]][0])
    ix=sampleday
    stats=[]
    example=dict(paths=[{},{}],pool=k,symbol=str(p.t['symbol'][selected]),day=str(p.d[d[ix]]),
                 trade=str(p.d[d[ix]+1]),last=str(p.d[d[ix]-5]),dates=list(p.d[d[ix]-24:d[ix]-4]),
                 widths=list(basis()@np.arange(1.,121.)))
    acc={key:np.zeros(sl.shape) for key in CASES}
    with np.load(R/f'{k}_M2.npz') as z:
        np.testing.assert_array_equal(z['signal'],p.d[d])
        np.testing.assert_array_equal(z['symbols'],p.t['symbol'])
        pp=env.panel_long(p,d)
        sample=(int(np.where(pp.keys==selected)[0][0]),ix)
        print('panel',k,pp.x.shape,flush=True)
        for sd in SEEDS:
            net=Extended('M2').to(DEV)
            f=F/f'{k}_M2_{sd}.npz'
            with np.load(f) as data:net.load_state_dict({i:torch.from_numpy(data[i]) for i in data.files})
            assert statehash(net)==json.loads(f.with_suffix('.json').read_text('utf8'))['hash']
            net.eval()
            y,s=build(pp,sl,net,sample,sd,example)
            age=weights(net.alpha(),96,DEV)
            for j in [0,1]:
                stats.append(dict(branch=j,seed=sd,alpha=float(net.alpha()),memory20=float(age[:20].sum()),
                    mean_age=float((torch.arange(96)*age).sum()),**s[j]))
            for name,tag in [('match',''),('no_x','off')]:
                err=float(np.abs(y[name]-z[tag+str(sd)]).max())
                print('match',k,name,sd,err,flush=True)
                assert err<4.e-5
            for name,q in y.items():
                assert not np.any(q[~sl.v]) and np.isfinite(q).all()
                acc[name]+=q/len(SEEDS)
            del y
    for key in acc:acc[key]=sl.z(acc[key])
    example['combined']=float(acc['match'][ix,selected])
    save(OUT/f'{k}_trace.npz',signal=p.d[d],symbols=p.t['symbol'],**acc)
    dump(dict(stats=stats,example=example),OUT/f'{k}_trace.json')
    log('done',k)
if __name__=='__main__':
    torch.set_num_threads(3)
    for k in sys.argv[1] if len(sys.argv)>1 else 'ABC':
        run(k)
        flush()
