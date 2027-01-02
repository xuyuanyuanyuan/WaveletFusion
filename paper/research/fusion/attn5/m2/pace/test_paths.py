"""Historical path identification and forward pair evaluation, independent of training.
Run after extract.py. Ranking tests use neither the scale tag nor the matched labels as inputs.
"""
from pathlib import Path
import csv,json,sys,time,hashlib,gzip,io
import numpy as np
from scipy.stats import rankdata
H=Path(__file__).resolve().parent
M=H.parent
W=M.parent
import os
P=Path(os.environ.get('NIGHT_ROOT',next(q for q in Path(__file__).resolve().parents if q.name=='research')/'inputs'))/'main/latest/panels'
MK={'A':'CSI300','B':'CSI500','C':'SP500'}
LENS=[10,20,60]
WINDOWS=[1,2,3,5,7,10,15,20,30,40,60,80,100,120,180,240]
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,data):
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def pref(x):
    return np.concatenate([np.zeros((1,x.shape[1])),np.cumsum(x,axis=0,dtype=np.float64)])
def band_data(t,days,base):
    # Replicate router.routes using float64 prefixes and its own float32 preprocessing.
    r=t['ret'].clip(-.3,.3)
    c=pref(np.log1p(r))
    z=pref(r*r)
    u=days-4
    s=np.sqrt(np.maximum((z[u]-z[u-120])/120,0)).clip(.005,.10).astype('f4')
    d=np.arange(1,121)
    orm=np.sqrt(2*d).astype('f4')
    n=len(days)
    ret=np.empty((n,r.shape[1],len(WINDOWS)),dtype='f4')
    A=np.empty_like(ret);D=np.empty_like(ret)
    for i in range(0,n,12):
        sl=slice(i,i+12)
        e=u[sl]
        last=c[e,None]
        mid=c[e[:,None]-d]
        old=c[e[:,None]-2*d]
        T=(last-old).transpose(0,2,1)
        Q=(last-2*mid+old).transpose(0,2,1)
        np.testing.assert_allclose(2*(last-mid)-(last-old),Q.transpose(0,2,1),atol=1.e-12)
        A[sl]=np.arcsinh(T.astype('f4')/orm/s[sl,:,None])@base.T.astype('f4')
        D[sl]=np.arcsinh(Q.astype('f4')/orm/s[sl,:,None])@base.T.astype('f4')
        ret[sl]=((last-c[e[:,None]-np.array(WINDOWS)]).transpose(0,2,1)/np.sqrt(WINDOWS)/s[sl,:,None])
    return dict(multi=ret,A=A,D=D)
def slope(c,u,n):
    # Slope of log wealth at n+1 price endpoints, in log returns per trading day.
    z=np.arange(n+1,dtype=float)-n*.5
    w=z/(z@z)
    out=np.zeros_like(c[u])
    for j,coef in enumerate(w):
        out+=coef*c[u-n+j]
    sample=np.arange(0,len(u),43)
    np.testing.assert_allclose(out[sample,0],[np.polyfit(np.arange(n+1),c[a-n:a+1,0],1)[0] for a in u[sample]],atol=1e-12)
    return out
def setup(t,days):
    r=t['ret'].astype(float)
    if np.any(r[t['live']]<=-1):raise ValueError('nonpositive price')
    c=pref(np.log1p(np.where(np.isfinite(r)&(r>-1),r,0.)))
    l=pref(t['live']&np.isfinite(r)&(r>-1))
    u=days-4
    a=pref(np.where(np.isfinite(r),r,0.)**2)
    v=np.sqrt(np.maximum((a[u]-a[u-120])/120,0.))
    obj={}
    for h in LENS:
        d=h//2
        b0,b1=slope(c,u-d,d),slope(c,u,d)
        total=c[u]-c[u-h]
        delta=b1-b0
        sign=np.sign(total)
        valid=(t['valid'][days] & (l[u]-l[u-h]==h) & (v>1.e-8) &
               (sign*b0>1.e-12)&(sign*b1>1.e-12)&(abs(delta)>1.e-12))
        pace=np.sign(delta)*sign
        raw=2*(c[u]-c[u-d])-total
        obj[h]=dict(total=total,b0=b0,b1=b1,delta=delta,sign=sign,ok=valid,pace=pace,simple=raw,vol=v)
    return obj,c
def match(obj,group=None):
    idx=[]
    for j in range(len(obj['ok'])):
        total=obj['total'][j];v=obj['vol'][j]
        for sign in [1,-1]:
            eligible=obj['ok'][j]&(obj['sign'][j]==sign)
            pos=np.flatnonzero(eligible&(obj['pace'][j]>0))
            neg=np.flatnonzero(eligible&(obj['pace'][j]<0))
            if not len(pos) or not len(neg):continue
            dt=np.abs(total[pos,None]-total[neg])
            dv=np.abs(np.log(v[pos,None]/v[neg]))
            ok=(dt<=.0025)&(dv<=np.log(1.2))
            if group is not None:ok&=(group[j,pos,None]==group[j,neg])&(group[j,pos,None]>=0)
            f,s=np.nonzero(ok)
            score=dt[f,s]/.0025+dv[f,s]/np.log(1.2)
            used=set()
            for ii in np.argsort(score,kind='stable'):
                aa,bb=int(pos[f[ii]]),int(neg[s[ii]])
                if aa in used or bb in used:continue
                idx.append((j,aa,bb,sign))
                used.update([aa,bb])
    q=np.array(idx,dtype='i4').reshape(-1,4)
    j,a,b,sg=q.T
    assert (obj['pace'][j,a]==1).all() and (obj['pace'][j,b]==-1).all()
    assert len(set(zip(np.r_[j,j],np.r_[a,b])))==2*len(q)
    assert np.all(np.abs(obj['total'][j,a]-obj['total'][j,b])<=.0025)
    assert np.all(np.abs(np.log(obj['vol'][j,a]/obj['vol'][j,b]))<=np.log(1.2)+1e-12)
    return q
def ridge(u,v,y,mask):
    x=u[mask].astype('f8')
    t=y[mask].astype('f8')
    assert np.isfinite(t).all() and np.isfinite(x).all()
    mu=x.mean(0);scale=x.std(0).clip(1.e-7)
    x=(x-mu)/scale
    w=np.linalg.solve(x.T@x/len(t)+.001*np.eye(x.shape[-1]),x.T@(t-t.mean())/len(t))
    return (v@(w/scale)-mu@(w/scale)+t.mean())
def standard(y,ok):
    n=ok.sum(1,keepdims=True).clip(1)
    m=np.where(ok,y,0.).sum(1,keepdims=True)/n
    x=np.where(ok,y-m,0.)
    return x/(np.sqrt((x*x).sum(1,keepdims=True)/n).clip(1e-9))
def hit(x):return 100*((x>1.e-11).astype(float)+.5*(np.abs(x)<=1.e-11))
def rate(x):return float(np.mean(hit(x))) if len(x) else None
def byday(v,j):
    if not len(v):return None
    count=np.bincount(j)
    return float(np.mean((np.bincount(j,weights=v)/count.clip(1))[count>0]))
def signed_diff(v,q):
    j,a,b,d=q.T
    return (v[j,a]-v[j,b])*d
def pair_accuracy(v,q):
    return rate(signed_diff(v,q))
def example(t,ds,stat,idx,h,c,key,band):
    # Dates and order are chosen by historical conditions only.
    j,a,b,sign=idx
    u=ds[j]-4
    data=dict(group=key,horizon=h,dir=int(sign),signal=t['date'][ds[j]],end=t['date'][ds[j]-5],
              days=t['date'][u-h-1:u].tolist(),legs=[])
    for i in [a,b]:
        line=np.expm1(c[u-h:u+1,i]-c[u-h,i])*100
        data['legs'].append(dict(symbol=str(t['symbol'][i]),path=line.round(6).tolist(),
            old=float(stat['b0'][j,i])*100,new=float(stat['b1'][j,i])*100,
            total=float(stat['total'][j,i])*100,vol=float(stat['vol'][j,i])*100,
            D=float(band[j,i])))
    return data
def summary_one(pool,key,h,stat,q,score,where):
    j,a,b,d=q.T
    same=stat['total']
    row=dict(pool=pool,match=key,days=h,direction=where,pairs=len(j),dates=len(np.unique(j)))
    row['mean_gap_bp']=float(abs(same[j,a]-same[j,b]).mean()*10000) if len(q) else None
    row.update({k:pair_accuracy(x,q) for k,x in score.items()})
    return row
def future_one(pool,key,h,obj,q,y,models,step,direction='all'):
    j,a,b,d=q.T
    diff=y[j,a]-y[j,b]
    valid=np.isfinite(diff)&(abs(diff)>1e-11)
    j,a,b,d=j[valid],a[valid],b[valid],d[valid]
    ydiff=diff[valid]
    row=dict(pool=pool,match=key,window=h,horizon=step,direction=direction,pairs=len(j),dates=len(np.unique(j)),
          fast_beats_slow=rate(ydiff),fast_minus_slow_bp=np.mean(ydiff)*1.e4 if len(j) else None)
    for name,pred in models.items():
        u=(pred[j,a]-pred[j,b])*np.sign(ydiff)
        row[name]=rate(u)
        row['daily_'+name]=byday(hit(u),j)
    return row
def run(k,ident,future,conflicts,reads,examples,pair_rows,forward,datesout,account):
    pool=MK[k];start=time.perf_counter()
    path=P/pool/'tape.npz'
    meta=json.loads((H/f'{k}_source.json').read_text('utf8'))
    assert sha(path)==meta['tape'] and sha(H/f'{k}_frozen.npz')==meta['frozen']
    with np.load(path) as f:t={name:f[name] for name in ['ret','live','valid','industry','date','symbol']}
    with np.load(H/f'{k}_frozen.npz') as f: w=dict(f)
    train=w['train'];test=w['test']
    assert np.array_equal(t['date'][test],w['signal']) and np.array_equal(w['symbols'],t['symbol'])
    assert t['date'][train[-1]+21]<='2025-06-27'<t['date'][test[0]]
    raw,c=setup(t,test)
    pairs={}
    for h in LENS:
        pairs[h,'primary']=match(raw[h])
        pairs[h,'industry']=match(raw[h],t['industry'][test])
    frac,_=setup(t,train)
    print(k,'matched',[(h,kind,len(q)) for (h,kind),q in pairs.items()],flush=True)
    feat=band_data(t,test,w['basis'])
    fit=band_data(t,train,w['basis'])
    for d in [feat,fit]: d['AD']=np.concatenate([d['A'],d['D']],axis=-1)
    # Check a 16-band extension against the archived raw vector for a deterministic real ticker.
    old=json.loads((M/f'{k}_trace.json').read_text('utf8'))['example']
    ix=np.flatnonzero(w['signal']==old['day'])[0]
    name=np.flatnonzero(w['symbols']==old['symbol'])[0]
    for b,lab in enumerate(['A','D']):
        np.testing.assert_allclose(feat[lab][ix,name],old['paths'][b]['raw'],atol=2.e-6)
    print(k,'features checked',round(time.perf_counter()-start,2),flush=True)
    fit_mask=t['valid'][train]
    y5,y20=w['fit5'],w['fit20']
    future_scores={}
    for h in [5,20]:
        y=w['fit'+str(h)]
        ok=np.isfinite(y5)&np.isfinite(y20)&fit_mask
        rank=standard(rankdata(np.where(ok,y,np.nan),axis=1,nan_policy='omit'),ok)
        preds={typ:ridge(fit[typ],feat[typ],rank,ok) for typ in fit}
        future_scores[h]=preds
        goal=w['future'+str(h)]
        dayvalid=t['valid'][test]&np.isfinite(goal)
        gr=standard(rankdata(np.where(dayvalid,goal,np.nan),axis=1,nan_policy='omit'),dayvalid)
        for m,pred in {**preds,'M2':w['M2'],'no_D':w['no_D'],'M1':w['M1'],'final_M2':w['final_M2'],'final_no_D':w['final_no_D']}.items():
            pr=standard(rankdata(np.where(dayvalid,pred,np.nan),axis=1,nan_policy='omit'),dayvalid)
            days=dayvalid.sum(1)>=60
            ric=((pr*gr).sum(1)/dayvalid.sum(1).clip(1))[days]
            if m=='M2':
                expected=float(next(x for x in rows(W/'summary.csv') if x['pool']==pool and x['model']=='M2')['raw_ic'+str(h)])
                assert abs(expected-np.mean(ric))<1.e-7
            forward.append(dict(pool=pool,step=h,score=m,dates=int(days.sum()),rankic=float(np.mean(ric))))
    allread={}
    for index,h in enumerate(LENS):
        obj=raw[h];tr=frac[h]
        j=int(w['tick'][index])
        # Direction of drift change is signed. For sustained losses flip the direction at evaluation.
        y=tr['delta']*np.sqrt(h/4)/tr['vol'].clip(1e-7)
        read={typ:ridge(fit[typ],feat[typ],y,tr['ok']) for typ in fit}
        band=feat['D'][:,:,j]
        score={'total':obj['total'],'simple20':raw[20]['simple'],'simple_same':obj['simple'],
               'D_band':band,'D20_band':feat['D'][:,:,int(w['tick'][1])],
               'Dweighted':w['unscaledD'],'Dread':w['fusedD'],'same_A':feat['A'][:,:,j],
               'no_D':w['no_D'],'M2':w['M2'],'M1':w['M1'],
               'ridge_multi':read['multi'],'ridge_A':read['A'],'ridge_D':read['D'],'ridge_AD':read['AD']}
        allread[h]=score
        valid=obj['ok']
        for tag,x in score.items():
            z=(np.sign(x[valid])==np.sign(obj['delta'][valid])).mean()
            reads.append(dict(pool=pool,window=h,score=tag,n=int(valid.sum()),exact_sign=100*z))
        for key in ['primary','industry']:
            q=pairs[h,key]
            for lab,sg in [('all',0),('up',1),('down',-1)]:
                qq=q[q[:,3]==sg] if sg else q
                ident.append(summary_one(pool,key,h,obj,qq,score,lab))
                for step in [5,20]:
                    model={m:w[m] for m in ['M0','M1','M2','no_D','no_mem','Aonly','fusedD','uniformD','Donly20','final_M2','final_no_D','final_Aonly','final_M1','final_uniformD','final_Donly20']}
                    model.update({'total':obj['total'],'simple20':raw[20]['simple'],'D_band':band})
                    model.update({'ridge_'+s:a for s,a in future_scores[step].items()})
                    future.append(future_one(pool,key,h,obj,qq,w['future'+str(step)],model,step,lab))
            if key!='primary':continue
            jj,aa,bb,sgn=q.T
            datesout.extend([dict(pool=pool,window=h,signal=t['date'][test[day]],pairs=int((jj==day).sum()),
                       correct_D=int((signed_diff(score['D_band'],q[jj==day])>0).sum()),
                       correct_raw=int((signed_diff(score['M2'],q[jj==day])>0).sum()))
                       for day in np.unique(jj)])
            if h==20:
                for sg in [1,-1]:
                    qq=q[q[:,3]==sg]
                    mid=len(test)//2
                    # One pair per sign, nearest day to midpoint. Within-day select the closest total.
                    order=np.lexsort((qq[:,1],abs(obj['total'][qq[:,0],qq[:,1]]-obj['total'][qq[:,0],qq[:,2]]),abs(qq[:,0]-mid)))
                    examples.append(example(t,test,obj,qq[order[0]],h,c,k,band))
            for row in q:
                dt,a,b,d=map(int,row)
                rec=dict(pool=pool,window=h,signal=t['date'][test[dt]],end=t['date'][test[dt]-5],
                    faster=t['symbol'][a],slower=t['symbol'][b],direction=d,
                    a_total=obj['total'][dt,a],b_total=obj['total'][dt,b],
                    a_old=obj['b0'][dt,a],a_new=obj['b1'][dt,a],b_old=obj['b0'][dt,b],b_new=obj['b1'][dt,b],
                    a_vol=obj['vol'][dt,a],b_vol=obj['vol'][dt,b],same_industry=int(t['industry'][test[dt],a]==t['industry'][test[dt],b] and t['industry'][test[dt],a]>=0))
                for method in ['D_band','Dweighted','M2','M1','no_D','total','simple_same','simple20','ridge_multi','ridge_A','ridge_D','ridge_AD']:
                    rec[method]=score[method][dt,a]-score[method][dt,b]
                for method in ['final_M2','final_no_D','future5','future20']:
                    rec[method]=w[method][dt,a]-w[method][dt,b]
                pair_rows.append(rec)
    a=raw[10];b=raw[60]
    joint=a['ok']&b['ok']&(a['sign']==b['sign'])
    mask=joint&(a['pace']!=b['pace'])
    for direction,sign in [('all',0),('up',1),('down',-1)]:
        mt=mask&(a['sign']==sign) if sign else mask
        jt=joint&(a['sign']==sign) if sign else joint
        res=dict(pool=pool,direction=direction,eligible=int(jt.sum()),conflict=int(mt.sum()),share=100*mt.sum()/jt.sum())
        for key in ['simple20','simple_same','D_band','ridge_multi','ridge_A','ridge_D','ridge_AD','Dweighted']:
            good=(np.sign(allread[10][key])==np.sign(a['delta']))&(np.sign(allread[60][key])==np.sign(b['delta']))
            res[key]=100*good[mt].mean()
        conflicts.append(res)
    # Choose closest time to midpoint, then first eligible id, no score or future criterion.
    i,n=np.nonzero(mask)
    loc=np.lexsort((n,abs(i-len(test)//2)))[0]
    tid=int(i[loc]);s=int(n[loc]);u=test[tid]-4
    e=dict(group=k,symbol=str(w['symbols'][s]),day=w['signal'][tid],end=t['date'][u-1],
           dates=t['date'][u-61:u].tolist(),line=(np.expm1(c[u-60:u+1,s]-c[u-60,s])*100).round(6).tolist())
    for h in [10,60]:
        e[str(h)]=dict(a=float(raw[h]['b0'][tid,s]*100),b=float(raw[h]['b1'][tid,s]*100),
                  D=float(allread[h]['D_band'][tid,s]),direction=int(raw[h]['sign'][tid,s]),acc=int(raw[h]['pace'][tid,s]))
    (H/f'{k}_conflict.json').write_text(json.dumps(e,ensure_ascii=False,indent=1),encoding='utf8')
    for name,q in meta['accounts'].items():
        for pref,src in [('path_','year'),('plain_','direct')]:
            value=(np.prod(1+w[pref+name])**(252/len(w['test']))-1)*100
            assert abs(value-q[src])<1e-7
        account.append(dict(pool=pool,name=name,**q))
    np.savez_compressed(H/f'{k}_ridge.npz',**{f'{m}{h}':v for h,y in future_scores.items() for m,v in y.items()})
    print('OK',k,'seconds',round(time.perf_counter()-start,2),'examples',len(examples),flush=True)
def main():
    reports=[[] for _ in range(9)]
    for k in 'ABC':
        run(k,*reports)
    for name,u in zip(['identification','future','conflict','sign_check','examples','pairs','rankic','day_counts','accounts'],reports):
        if name=='examples':
            (H/'examples.json').write_text(json.dumps(u,ensure_ascii=False,indent=1),encoding='utf8')
        elif name=='pairs':
            with gzip.open(H/'pairs.csv.gz','wt',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,list(u[0]));w.writeheader();w.writerows(u)
        else:write(name+'.csv',u)
    print('rows',[len(u) for u in reports],flush=True)
if __name__=='__main__':main()
