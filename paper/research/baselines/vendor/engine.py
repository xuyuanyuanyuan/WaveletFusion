"""Self-financing, unlevered daily accounts. No brokerage interface. Dollar marks in local currency."""
from pathlib import Path
import numpy as np,pandas as pd
from orders import target
import os
def read_events():
 path=Path(os.getenv('WF_ACTIONS',Path(__file__).with_name('actions.csv')))
 return pd.read_csv(path,keep_default_na=False)
def event_map(t):
 syms=list(t['symbol']);days=list(t['date']);ev={}
 for r in read_events().itertuples():
  if r.old not in syms or r.book_close not in days:continue
  u=syms.index(r.old);j=days.index(r.book_close)
  if r.successor and r.successor not in syms:continue
  new=syms.index(r.successor) if r.successor else -1
  b=np.where(t['live'][:j,u])[0]
  if not len(b):continue
  if new>=0:assert t['live'][j,new],(r.old,r.successor,r.book_close)
  ev.setdefault(j,[]).append((u,new,r.ratio,r.cash,t['raw_close'][b[-1],u]))
 return ev
class Account:
 def __init__(self,view,bps=10.,tax_bps=None,lots=True,audit=False,initial=None):
  self.view=view;self.t=view.t; self.cn=view.m!='SP500'; t=self.t
  self.bps=bps
  self.tax=(5. if self.cn else 0.)*.0001 if tax_bps is None else tax_bps*.0001
  self.cb=bps*.0001;self.cs=self.cb+self.tax
  self.start=initial if initial is not None else (1.e8 if self.cn else 1.e7)
  self.cash=self.start;self.h=np.zeros(len(t['symbol']));self.lots=lots and self.cn
  self.star=np.array([s.startswith(('688','689')) for s in t['symbol']])
  self.audit=audit;self.actions=event_map(t);self.events=[];self.orders=[];self.last=-1
 def decide(self,i,ids,scenario,prob,policy='joint',rho=0.,scale=1.):
  # All portfolio decisions are functions of close-i information, without next-day flags or prices.
  before=self.h.sum()+self.cash
  p=self.h/before
  assert len(ids)>=50 and len(np.unique(ids))==len(ids)
  probability=prob/np.sum(prob)
  variance=None
  if policy=='mv':variance=self.t['ret'][i-59:i+1,ids].var(0,ddof=1)
  q=target(policy,scenario,probability,p[ids],p.sum()-p[ids].sum(),self.cb,self.cs,rho,scale,var=variance)
  delta=-p
  delta[ids]+=q
  delta[abs(delta)<1e-10]=0.
  return delta*before
 def round_lots(self,notional,price,exit_all=None):
  # Mainland order-size approximation. Full liquidation may clear residual odd lots.
  units=notional/np.where(price>0,price,1.)
  rounded=np.where(self.star,np.where(units>=200,np.floor(units+1e-7),0.),100*np.floor(units/100+1e-8))
  value=rounded*np.where(price>0,price,0.)
  value=np.minimum(notional,value)
  if exit_all is not None:value=np.where(exit_all,notional,value)
  return value
 def execute(self,i,order):
  t=self.t;j=i+1
  if self.last!=-1:assert self.last==i,(self.last,i)
  self.last=j
  before=self.h.sum()+self.cash
  live=t['live'][j];buyable=t['buy'][j];sellable=t['sell'][j]
  prices=t['raw_open'][j]
  isbuy=order>0.;issell=order<0.
  # Only shares that were already on the books at yesterday's close may be sold.
  old_open=self.h*t['overnight'][j]
  open_wealth=old_open.sum()+self.cash
  wanted_buy=np.maximum(order,0.)*t['overnight'][j]
  wanted_sell=np.minimum(np.maximum(-order,0.)*t['overnight'][j],old_open)
  sold=np.where(sellable,wanted_sell,0.)
  if self.lots:sold=self.round_lots(sold,prices,exit_all=wanted_sell>=old_open-1e-6)
  funds=self.cash+sold.sum()*(1-self.cs)
  possible=np.where(buyable,wanted_buy,0.)
  factor=min(1.,max(0.,funds)/(possible.sum()*(1+self.cb))) if possible.sum()>0 else 1.
  bought=possible*factor
  if self.lots:bought=self.round_lots(bought,prices)
  gross_b=bought.sum();gross_s=sold.sum()
  assert np.all(sold<=old_open+1e-5) and not np.any((sold>0)&(bought>0))
  assert not np.any((bought>0)&~buyable) and not np.any((sold>0)&~sellable)
  before_evt_cash=funds-gross_b*(1+self.cb)
  assert before_evt_cash>=-1e-5
  after_open=old_open+bought-sold
  navstock=after_open*t['intraday'][j]
  distributions=self.h@t['cashadj'][j]
  closing_cash=before_evt_cash+distributions
  eventgain=0.
  for old,successor,ratio,cash,unit in self.actions.get(j,[]):
   value=navstock[old]
   if value<1.e-5:continue
   assert not live[old] and unit>0,(t['date'][j],t['symbol'][old],unit)
   shares=value/unit
   cashvalue=shares*cash
   conversion=shares*ratio*t['raw_close'][j,successor] if successor>=0 else 0.
   navstock[old]=0.
   if successor>=0:navstock[successor]+=conversion
   closing_cash+=cashvalue
   eventgain+=cashvalue+conversion-value
   self.events.append(dict(date=t['date'][j],old=t['symbol'][old],weight=value/before,change=(cashvalue+conversion-value)/before,proceeds=cashvalue,shares_value=conversion))
  cost=self.cb*(gross_b+gross_s)+self.tax*gross_s
  nav=closing_cash+navstock.sum()
  # Conservation includes old holdings, intraday return on executed changes, cash distributions, merger claims, fees.
  expected=before+self.h@t['ret'][j]+(bought-sold)@(t['intraday'][j]-1)+eventgain-cost
  err=abs(nav-expected)/before
  assert err<1.e-10 and np.isfinite(nav) and nav>0 and closing_cash>=-1.e-5 and navstock.min()>=-1.e-5,(err,nav,closing_cash)
  if self.audit:
   for k in np.flatnonzero(isbuy|issell):
    status=('suspended_or_missing' if not live[k] else 'up_limit' if isbuy[k] and not buyable[k] else 'down_limit' if issell[k] and not sellable[k] else 'open_fill')
    if status=='open_fill' and bought[k]+sold[k]<1.e-8:status='lot_or_cash'
    self.orders.append((t['date'][i],t['date'][j],t['symbol'][k],float(self.h[k]),float(order[k]),float(prices[k]),float(bought[k]),float(sold[k]),float(self.cb*(bought[k]+sold[k])),float(self.tax*sold[k]),status,float(navstock[k])))
  out=dict(origin=t['date'][i],date=t['date'][j],before=before,after=nav,net=nav/before-1,gross=(nav+cost)/before-1,carry=open_wealth/before-1,open_to_close=after_open@(t['intraday'][j]-1)/before,distributions=distributions/before,events=eventgain/before,
    buy=gross_b/open_wealth,sell=gross_s/open_wealth,turnover=(gross_b+gross_s)/open_wealth,one_way=.5*(gross_b+gross_s)/open_wealth,cost=cost/before,tax=gross_s*self.tax/before,cash=closing_cash/nav,max_weight=navstock.max()/nav,held=int(np.sum(navstock>.01)),blocked_upper=int(np.sum(isbuy&live&~buyable)),blocked_lower=int(np.sum(issell&live&~sellable)),halt_orders=int(np.sum((isbuy|issell)&~live)),frozen_weight=self.h[~live].sum()/before,buy_fill=factor,err=err,bp=self.bps)
  out['benchmark']=t['benchmark'][j]/t['benchmark'][i]-1
  out['benchmark_tr']=t['benchmark_tr'][j]/t['benchmark_tr'][i]-1
  self.cash=max(0.,closing_cash);self.h=navstock.clip(0.)
  return out
 def order_frame(self):
  return pd.DataFrame(self.orders,columns=['signal','fill','symbol','old_close','order_at_close','open','bought','sold','fees','stamp','status','marked_close'])
def book(view,i,coef,prob):
 ids,x=view.cohort(i)
 return ids,coef@x.T,prob
def simulate(view,series,policy,bps=10.,lots=True,audit=False,tax_bps=None):
 # series yields signal index, a [scenario,101] coefficient matrix, probabilities, rho, cost scale.
 acc=Account(view,bps=bps,tax_bps=tax_bps,lots=lots,audit=audit)
 daily=[]
 for i,state,prob,rho,scale in series:
  ids,scenarios,prob=book(view,i,state,prob)
  orders=acc.decide(i,ids,scenarios,prob,policy,rho,scale)
  daily.append(acc.execute(i,orders))
 return pd.DataFrame(daily),acc
