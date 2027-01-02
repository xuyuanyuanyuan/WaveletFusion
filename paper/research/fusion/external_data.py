"""Independent mainland universe. Available end date from Qlib. No ranking on this data."""
from history_data import *
from history_fit import Slice,fixed_inputs,panel_long
from router import controls
from datetime import datetime,timezone
sw=csi.parent.parent
events=sw/'official_events.parquet'
dictionary=sw/'sw_2014_2021_dictionary.parquet'
def known(days,names):
    official=pd.read_parquet(events)
    table=pd.read_parquet(dictionary)
    sw21=table[table.taxonomy=='SW2021'].set_index('sw_product').l2.to_dict()
    codes={str(s):i for i,s in enumerate(sorted(set(sw21.values())))}
    cat={str(s):codes[str(v)] for s,v in sw21.items()}
    mapping={str(a):g.sort_values('effective') for a,g in official.groupby('code')}
    state=np.full((len(days),len(names)),-1,'i4')
    closes=days.astype('datetime64[ns]')+np.timedelta64(15,'h')
    seen=0
    for j,name in enumerate(names):
        hist=mapping.get(name[2:])
        if hist is None:continue
        updated=hist.updated.to_numpy('datetime64[ns]');effective=hist.effective.to_numpy('datetime64[ns]')
        lab=np.array([cat.get(str(i),-1) for i in hist.sw_product])
        ix=np.searchsorted(effective,closes,'right')-1
        ok=(ix>=0)&(updated[ix]<=closes)&(lab[ix]>=0)
        assert np.all(effective[ix[ok]]<=closes[ok])
        state[ok,j]=lab[ix[ok]]
        seen+=int(ok.sum())
    return state
class NewPool(Historical):
    def __init__(self,k):
        self.key=k;self.start=422
        target,index={'D':('csi1000','sh000852'),'B':('csi500','sh000905')}[k]
        calendar=cn/'calendars/day.txt';comp=cn/'instruments'/(target+'.txt')
        cal=np.array(calendar.read_text().splitlines(),dtype='datetime64[D]')
        org=cal.searchsorted(np.datetime64('2022-01-04'))
        stop=cal.searchsorted(np.datetime64('2026-09-02'),'right')
        date=cal[org:stop]
        self.n=n=len(date);self.d=date.astype('U10')
        raw=pd.read_csv(comp,sep='\t',names=['id','start','end'],dtype=str)
        source=raw[(raw.end>=self.d[0])&(raw.start<=self.d[-1])]
        names=np.unique(source.id.to_numpy('U'))
        active=np.zeros((n,len(names)),bool)
        for x in source.itertuples():
            i=self.d.searchsorted(x.start);j=self.d.searchsorted(x.end,'right')
            active[i:j,names.searchsorted(x.id)]=True
        val=self.d>='2024-01-01'
        assert np.min(active[val].sum(1))>=.96*int(target[3:])
        sector=known(date,names)
        sh=active.shape
        op,cl,ro,rc,amount=[np.full(sh,np.nan,'f4') for j in range(5)]
        source_digest=hashlib.sha256()
        for j,tick in enumerate(names):
            af,cf,v,scale,of,hi,lo,turn=[field(tick,label,org,n) for label in ['adjclose','close','volume','factor','open','high','low','amount']]
            g=np.stack([af,cf,v,scale,of,hi,lo,turn])
            source_digest.update(tick.encode());source_digest.update(g.tobytes())
            good=(np.isfinite(g[:7])&(g[:7]>0)).all(0)
            if not good.any():continue
            op[good,j]=of[good]*af[good]/cf[good]
            cl[good,j]=af[good]
            ro[good,j]=of[good]/scale[good];rc[good,j]=cf[good]/scale[good]
            amount[good,j]=np.where(np.isfinite(turn)&(turn>0),turn*1000.,cf*v*100.)[good]
        index_close=field(index,'adjclose',org,n)
        miss=np.flatnonzero(~np.isfinite(index_close))
        assert list(self.d[miss])==(['2025-04-16'] if k=='D' else [])
        assert np.all(self.d[miss]<'2025-06-30')
        index_close[miss]=index_close[miss-1]
        assert np.isfinite(index_close).all() and (index_close>0).all()
        q=np.isfinite(cl)&(cl>0)&(op>0)&np.isfinite(op)&(amount>0)
        first=np.argmax(q,axis=0)
        valid=active&q&(rolling(q,240)>=.75)&(np.arange(n)[:,None]-first>=239)
        self.t=t=dict(op=op,cl=cl,raw_open=ro,raw_close=rc,amount=amount,benchmark_tr=index_close,
                    member=active,industry=sector,valid=valid,symbol=names,segment=None)
        valuation(t,k,names,date)
        t['ret']=t['overnight']*t['intraday']-1.
        nobs=0;err=0.
        for g in range(1,n):
            ok=t['live'][g-1]&t['live'][g]
            if ok.any():
                obs=cl[g,ok].astype(float)/cl[g-1,ok]-1.
                err=max(np.max(abs(obs-t['ret'][g,ok])),err)
                nobs+=len(obs)
        assert nobs>n*200 and err<1.e-6
        self.ids=[np.flatnonzero(a) for a in valid]
        obs=self.d>='2025-06-30';seats=active[obs].sum(1)
        self.audit=dict(pool=k,name=target,start=self.d[0],stop=self.d[-1],symbols=len(names),source=sha(comp),ffill='|'.join(self.d[miss]),
            price_sha=source_digest.hexdigest(),events=sha(events),mapping=sha(dictionary),calendar=sha(calendar),
            index_sha=hashlib.sha256(index_close.tobytes()).hexdigest(),member_min=seats.min(),member_max=seats.max(),
            eligible=valid[obs].sum(1).mean(),eligible_min=valid[obs].sum(1).min(),known=((sector[obs]>=0)&valid[obs]).sum()/valid[obs].sum(),
            checks=nobs,err=err,quotes_missing=(valid[:-1]&~t['live'][1:]).sum(),signal_max=np.max(abs(t['ret'][obs][valid[obs]])))
    def span(self):
        return np.flatnonzero(self.d>='2025-07-01')-1
def data_proof(k):
    p=NewPool(k);d=p.span()
    print(k,'observations',p.audit['checks'],'maxerr',p.audit['err'],'members',p.audit['member_min'],p.audit['member_max'],
            'eligible',round(p.audit['eligible'],1),'industry',round(p.audit['known'],4),'days',len(d),flush=True)
    write([p.audit],VIZ/f'external_info_{k}.csv')
if __name__=='__main__':
    for key in ['B','D']:data_proof(key);gc.collect()
