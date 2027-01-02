"""Separate reconstruction of the 2017-2023 equity panels. No writes under input directories."""
from bridge import *
anchor=REF.parent/'cross_market_latent_factors_20261210'
source=BASE/'legacy'
us=BASE/'legacy_us'
cn=BASE/'legacy_cn'
csi=anchor/'data_recovery/cn_industry/qmt_csi/listing_checked_member_days.parquet'
envelope=anchor/'data_recovery/us_long/envelope_v1/us_member_ohlcv.parquet'
def hdir(k):return source/('ohlcv52-auction' if k=='C' else 'ohlcv52-pit')/k


from gate_live import *
rosters=REF.parent/'mase_sp500_20261110/membership-source/S&P 500 Historical Components & Changes (Updated).csv'
def field(name,key,offset,n):
    file=cn/'features'/name.lower()/(key+'.day.bin')
    out=np.full(n,np.nan)
    if file.exists():
        a=np.fromfile(file,dtype='<f4')
        if len(a)>1:
            first=int(a[0])-offset;i=max(0,first);j=min(n,first+len(a)-1)
            if j>i:out[i:j]=a[1+i-first:1+j-first]
    return out
def code(ids,col):
    for v in pd.unique(col):
        if v not in ids:ids[v]=len(ids)
    return col.map(ids).to_numpy(dtype=np.int32)
def chunks(path,columns):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(columns=columns,batch_size=44000,use_threads=False):
        yield batch.to_pandas()
def china(k,dt,names):
    n=len(dt);sh=(n,len(names))
    cal=np.array((cn/'calendars/day.txt').read_text().splitlines(),dtype='datetime64[D]')
    org=cal.searchsorted(dt[0]);assert np.array_equal(cal[org:org+n],dt)
    ar=lambda key:field('sh000300' if k=='A' else 'sh000905',key,org,n)
    base=ar('adjclose')
    assert np.isfinite(base).all() and base.min()>0
    member=np.zeros(sh,bool);industry=np.full(sh,-1,'i4')
    keys={};target='csi300' if k=='A' else 'csi500'
    for file in [csi.parent/'warmup_member_days.parquet',csi]:
        for frame in chunks(file,['pool','stock','decision_date','l2','known_update']):
            day=frame.decision_date.to_numpy('datetime64[D]')
            mask=frame.pool.eq(target)&(day>=dt[0])&(day<=dt[-1])
            if not mask.any():continue
            d=frame.loc[mask]
            tick=d.stock.astype(str);tick=(tick.str[-2:]+tick.str[:6]).to_numpy('U')
            i=dt.searchsorted(day[mask]);j=names.searchsorted(tick)
            assert np.array_equal(names[j],tick) and (dt[i]==day[mask]).all()
            member[i,j]=True
            use=(d.known_update.fillna(False)&d.l2.notna()).to_numpy()
            industry[i[use],j[use]]=code(keys,d.l2[use].astype(str))
    op,cl,ro,rc,amt=[np.full(sh,np.nan,'f4') for _ in range(5)]
    for j,name in enumerate(names):
        a,c,v,f,o,h,l,q=[field(name,label,org,n) for label in ['adjclose','close','volume','factor','open','high','low','amount']]
        z=np.stack([a,c,v,f,o,h,l])
        good=np.logical_and(np.isfinite(z),z>0).all(0)
        if not good.any():continue
        op[good,j]=(o[good]*a[good])/c[good];cl[good,j]=a[good]
        ro[good,j]=o[good]/f[good];rc[good,j]=c[good]/f[good]
        val=np.where(np.isfinite(q)&(q>0),q*1000.,c*v*100.)
        amt[good,j]=val[good]
    return dict(op=op,cl=cl,raw_open=ro,raw_close=rc,amount=amt,benchmark_tr=base,member=member,industry=industry,segment=None)
def america(k,dt,names):
    n=len(dt);sh=(n,len(names));v=hdir(k)
    op,cl,seg=[np.load(v/(f+'.npy'),mmap_mode='r')[:n].copy() for f in ['open','close','segment']]
    a=pd.read_csv(rosters).sort_values('date')
    r=pd.to_datetime(a.date).to_numpy('datetime64[D]')
    states=r.searchsorted(dt,side='right')-1
    ix={s:j for j,s in enumerate(names)}
    member=np.zeros(sh,bool)
    for j in np.unique(states):
        row=a.tickers.iloc[j]
        vals=[x.strip().upper().replace('.','-') for x in row.split(',')]
        inds=[ix[x] for x in vals if x in ix]
        member[np.ix_(states==j,inds)]=True
    market=pd.read_parquet(us/'benchmark/benchmark_daily.parquet')
    market=market[market.symbol=='^SP500TR'].set_index('date')
    base=market.close.reindex(pd.DatetimeIndex(dt)).to_numpy(float)
    assert np.isfinite(base).all() and base.min()>0
    industry=np.full(sh,-1,'i4');amt=np.full(sh,np.nan,'f4');keys={}
    for path,cols in [(envelope,['raw_close','raw_volume','adj_open','adj_close']),(us/'sp500_member_daily.parquet',['industry_code'])]:
        for frame in chunks(path,['stock','date']+cols):
            q=frame.date.to_numpy('datetime64[D]')
            valid=(q>=dt[0])&(q<=dt[-1])&frame.stock.isin(names)
            if not valid.any():continue
            d=frame.loc[valid]
            i=dt.searchsorted(q[valid]);j=names.searchsorted(d.stock.to_numpy('U'))
            assert np.array_equal(dt[i],q[valid]) and (names[j]==d.stock.to_numpy('U')).all()
            if path==envelope:
                val=d.raw_close*d.raw_volume
                amt[i,j]=val.to_numpy()
                assert np.allclose(op[i,j],d.adj_open.to_numpy('f4'),rtol=1.e-6,equal_nan=True)
                assert np.allclose(cl[i,j],d.adj_close.to_numpy('f4'),rtol=1.e-6,equal_nan=True)
            else:
                use=d.industry_code.notna().to_numpy()
                industry[i[use],j[use]]=code(keys,d.industry_code[use].astype(str))
    return dict(op=op,cl=cl,raw_open=op,raw_close=cl,amount=amt,benchmark_tr=base,member=member,industry=industry,segment=seg)
def valuation(t,k,names,dt):
    op=t['op'];cl=t['cl'];seg=t['segment'];amount=t['amount']
    valid=t['valid'];live=np.isfinite(op)&np.isfinite(cl)&(op>0)&(cl>0)
    if k=='C':live&=np.isfinite(amount)&(amount>0)&(seg>=0)
    last=np.ones(len(names));seen=np.zeros_like(last,bool);previous_id=np.full(len(names),-1)
    ov=np.ones(op.shape,'f8');it=np.ones_like(ov)
    missing=np.zeros_like(live)
    for i,v in enumerate(live):
        carry=seen.copy()
        if seg is not None:carry&=seg[i]==previous_id
        ok=v&carry
        ov[i,ok]=op[i,ok]/last[ok];it[i,v]=cl[i,v].astype(float)/op[i,v]
        if i:missing[i]=live[i-1]&(~v|~carry)
        last[v]=cl[i,v]
        if seg is not None:
            previous_id[v]=seg[i,v]
            seen=v.copy()
        else:seen|=v
    buy=live&t['member'];sell=live.copy()
    if k=='C':
        sell|=~live|missing;buy&=~missing
    else:
        star=np.char.startswith(names,'SH688')
        gem=np.char.startswith(names,'SZ30')
        limit=np.where(star[None,:]|(gem[None,:]&(dt[:,None]>=np.datetime64('2020-08-24'))),.199,.099)
        buy&=ov<1.+limit;sell&=ov>1.-limit
    t.update(overnight=ov,intraday=it,cashadj=np.zeros_like(cl),live=live,buy=buy,sell=sell,missing=missing)
    assert not np.any(valid&~live)
    assert np.isfinite(ov).all() and np.isfinite(it).all()

class Historical:
    def __init__(self,k):
        v=hdir(k);self.key=k
        meta=json.loads((v/'done.json').read_text())
        src=([envelope] if k=='C' else [csi.parent/f for f in ('warmup_member_days.parquet','member_days.parquet')])
        assert [sha(f) for f in src]==meta['lock'].split(':')[1:]
        dt=np.load(v/'dates.npy');names=np.load(v/'names.npy')
        sh=(len(dt),len(names))
        n=self.n=dt.searchsorted(np.datetime64('2024-01-01'));dt=dt[:n]
        self.d=dt.astype('U10')
        tab=(america if k=='C' else china)(k,dt,names)
        self.t=t=tab;index=np.load(v/'idx.npy',mmap_mode='r')[:n]
        valid=(index>=0)&t['member']
        hist=np.memmap(v/'work/ret.bin',mode='r',dtype='<f4',shape=sh)[:n]
        t.update(valid=valid,symbol=names,ret=np.nan_to_num(hist,nan=0.).astype('f8'))
        valuation(t,k,names,dt)
        self.row=np.where(valid,index,-1)
        self.ids=[np.flatnonzero(a) for a in valid]
        self.checks=[]
        self.checks.append(dict(pool=k,index_sha=sha(v/'idx.npy'),return_sha=sha(v/'work/ret.bin'),roster_sha=sha(rosters if k=='C' else csi),
            data_sha=meta['lock'],missing_roster=int(((index>=0)&~t['member']).sum()),price_indices=k!='C'))
        sm=t['live'][1:]&t['live'][:-1]&np.isfinite(hist[1:])
        err=np.max(abs((t['intraday'][1:]*t['overnight'][1:]-1.-hist[1:])[sm]))
        f=np.load(v/'forward.npy',mmap_mode='r')[:n-2]
        y=self.labels(1)[:n-2]
        a=np.isfinite(f)&np.isfinite(y)
        er=float(np.max(abs(y[a]-f[a])))
        self.checks[0].update(close_err=err,open_err=er,checked=a.sum(),valid=valid.sum(),live=t['live'].sum())
        assert err<1.e-5 and er<1.e-5 and a.sum()>.93*valid.sum(),self.checks
        assert valid[self.d>='2016-01-01'].sum(1).min()>200
        self.cover=[]
        for year in range(2015,2024):
            period=np.char.startswith(self.d,str(year));j=valid[period]
            self.cover.append(dict(pool=k,year=year,days=period.sum(),eligible=j.sum(1).mean(),least=j.sum(1).min(),member=t['member'][period].sum(1).mean(),
                industry=(j&(t['industry'][period]>=0)).sum()/j.sum(),amount=(j&(t['amount'][period]>0)).sum()/j.sum(),
                missing=(j[:-1]&t['missing'][period][1:]).sum(),quote_fwd=np.isfinite(y[:n-2][valid[:-2]&period[:-2,None]]).mean()))
    def labels(self,h):
        t=self.t;end=self.n-h-1
        # A fully observed interval on the same series, without bridging quote gaps.
        active=t['valid'][:end].copy()
        for j in range(1,h+2):
            active&=t['live'][j:end+j]&~t['missing'][j:end+j]
        y=np.full(t['op'].shape,np.nan,'f4')
        np.divide(t['op'][1+h:],t['op'][1:end+1],out=y[:end],where=active)
        y[:end]-=1.
        return y
    def dates(self,y0=2017,y1=2023):
        return np.flatnonzero((self.d>=str(y0))&(self.d<str(y1+1)))-1
class HistoryBook(Book):
    def __init__(self,p,d):
        self.days=d;self.p=p;self.k=k=p.key
        self.v=v=p.t['valid'][d];self.n,self.dim=self.shape=v.shape
        self.ids=[p.ids[i] for i in d];self.cn=int(k!='C');self.tax=.0005*self.cn
        t=p.t;z=t['benchmark_tr'];self.market=z[d+1]/z[d]-1.
        self.beta=beta=np.zeros(v.shape)
        for j,i in enumerate(d):
            idx=self.ids[j]
            h=z[i-60:i+1];r=h[1:]/h[:-1]-1.;r-=r.mean()
            beta[j,idx]=np.clip((r@t['ret'][i-59:i+1,idx])/max(r@r,1.e-14),-1.,3.)
        self.star=numpy64(np.char.startswith(t['symbol'],'SH688'))
        self.common=np.ones(self.n);self.default=np.ones(v.shape);self.events=np.full((self.n,33),-1.,dtype='f8')
        self.tape=np.empty((self.n,9,self.dim),'f8')
        for j,name in enumerate('overnight intraday cashadj raw_open raw_close buy sell'.split()):
            self.tape[:,j]=np.nan_to_num(t[name][d+1],nan=1.)
        self.tape[:,7]=v;self.tape[:,8]=self.beta
    def missing_cost(self,z,pm):
        # Only used for adverse-event sensitivity analysis, do not alter any signal.
        x=self.tape.copy();missing=self.p.t['missing'][self.days+1]
        self.tape[:,0][missing]=.95
        self.tape[:,1][missing]=1.
        self.tape[:,6][missing|~self.p.t['live'][self.days+1]]=1.
        try:a=self.fast(z,pm)
        finally:self.tape=x
        return a
def audit(k):
    p=Historical(k)
    q=pd.DataFrame(p.cover);print(k,p.checks[0]['checked'],p.checks[0]['close_err'],p.checks[0]['open_err'])
    print(q.iloc[[2,-1]].round(3).to_string(index=False))
    write(q,VIZ/f'coverage_{k}.csv')
if __name__=='__main__':
    for k in sys.argv[1:] or POOLS:audit(k);gc.collect()
