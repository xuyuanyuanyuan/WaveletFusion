from bridge import *
def compare(out,phase='year',**opts):
    refs=refset()
    t=refs[(refs.phase==phase)].copy()
    t=t.rename(columns={k:k+'_ref' for k in ['ar','sharpe','total']})
    group=out.merge(t,on='direction',validate='many_to_many')
    group['gap_ar']=group.ar-group.ar_ref
    group['gap_sr']=group.sharpe-group.sharpe_ref
    group['win_ar']=(group.gap_ar>1.e-7).astype(int)
    group['win_sr']=(group.gap_sr>1.e-7).astype(int)
    group['both']=group.win_ar*group.win_sr
    group['hit5']=((group.gap_ar>=5)&(group.gap_sr>=.5)).astype(int)
    group['hit10']=((group.gap_ar>=10)&(group.gap_sr>=.5)).astype(int)
    return group
def summary(tab,cols):
    rec=[]
    for name,z in tab.groupby(cols+['ref']):
        inds=dict(zip(cols+['ref'],name))
        rec.append(dict(**inds,n=len(z),markets=z.loc[z.both==1,'direction'].str[-1].nunique(),
            ar=z.win_ar.sum(),sr=z.win_sr.sum(),both=z.both.sum(),hit5=z.hit5.sum(),hit10=z.hit10.sum(),
            median_ar=z.gap_ar.median(),median_sr=z.gap_sr.median(),low_ar=z.gap_ar.min(),low_sr=z.gap_sr.min()))
    return pd.DataFrame(rec)
def run():
    cfg=json.loads((OUT/'round1.json').read_text())
    files=[VIZ/'diagnostics/year'/f'{k}_{s}.csv' for k in POOLS for s in SEEDS]
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True).rename(columns={'sr':'sharpe'})
    assert set(df.epoch)=={cfg['epoch']} and len(df)==11*3*8*4
    assert not df.duplicated(['direction','seed','arm','readout']).any()
    core=df.groupby(['arm','readout','direction'],as_index=False).mean(numeric_only=True)
    cmp=compare(core)
    win=summary(cmp,['arm','readout'])
    write(df,OUT/'round1_year_seeds.csv.gz')
    write(cmp,OUT/'round1_year.csv.gz')
    write(win,OUT/'round1_wins.csv')
    core['pool']=core.direction.str[-1]
    pool=core.groupby(['arm','readout','pool'],as_index=False)[['ar','sharpe','mdd','beta','to','ri5','ri20','ql','dl']].mean()
    write(pool,OUT/'round1_year_pool.csv')
    print('Locked',cfg['arm'],cfg['epoch'])
    print(win[(win.ref=='text33')&win.arm.isin([cfg['arm'],'N','E','R'])].round(3).to_string(index=False))
    print(pool[(pool.readout=='direct')].round(4).to_string(index=False))
    print(cmp[(cmp.ref=='text33')&(cmp.arm==cfg['arm'])&(cmp.readout=='direct')][['direction','ar','sharpe','gap_ar','gap_sr']].round(4).to_string(index=False))
if __name__=='__main__':run()
