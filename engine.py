import pandas as pd
import numpy as np

def snapshot(h,p,date):
 d=pd.Timestamp(date); h=h.copy(); h['filed']=pd.to_datetime(h.filed); h['fye']=pd.to_datetime(h.fye); h=h[(h.filed<d)&(h.fye>=d-pd.Timedelta(days=550))].sort_values(['fye','filed']).drop_duplicates('ticker',keep='last').set_index('ticker'); q=p[p.date<d].sort_values('date').drop_duplicates('ticker',keep='last').set_index('ticker'); q=q[q.date>=d-pd.Timedelta(days=10)]; h=h.join(q[['Close','Adj Close']],how='left');
 for c in ['shares','total_debt','cash','gross_profit','liabilities','current_assets','current_liab','retained']:
  if c not in h: h[c]=np.nan
 def div(a,b): return a/b.where(b>0)
 h['STA']=div(h.net_income-h.cfo,h.total_assets); h['GPA']=div(h.gross_profit,h.total_assets); h['CFOA']=div(h.cfo,h.total_assets); h['ROA']=div(h.net_income,h.total_assets); h['Market cap']=h.Close*h.shares; h['P/E']=div(h['Market cap'],h.net_income); h['EY']=div(h.ebit,h['Market cap']+h.total_debt-h.cash); h['BTM']=div(h.equity,h['Market cap']); h['Z']=1.2*div(h.current_assets-h.current_liab,h.total_assets)+1.4*div(h.retained,h.total_assets)+3.3*div(h.ebit,h.total_assets)+.6*div(h['Market cap'],h.liabilities)+div(h.sales,h.total_assets); return h.replace([np.inf,-np.inf],np.nan)

def screen(h,metrics,high,cut=50,select=15,short=False):
 h=h.dropna(subset=list(set(metrics+['STA']))).copy(); h=h.sort_values('STA',ascending=not short).head(int(np.ceil(len(h)*(1-cut/100)))); h['Score']=sum(h[m].rank(pct=True,ascending=direction) for m,direction in zip(metrics,high))/len(metrics)*100; return h.sort_values('Score',ascending=False).head(int(np.ceil(len(h)*select/100)))

def backtest(h,p,metrics,high,cut,select,start,end):
 results=[]; members=[]
 for y in range(start,end):
  a=pd.Timestamp(f'{y}-07-01'); b=pd.Timestamp(f'{y+1}-07-01'); s=snapshot(h,p,a); chosen=screen(s,metrics,high,cut,select); endp=p[(p.date<b)&(p.date>=b-pd.Timedelta(days=10))].sort_values('date').drop_duplicates('ticker',keep='last').set_index('ticker')['Adj Close']; ret=endp/s['Adj Close']-1; selected=ret.reindex(chosen.index); results.append({'Year':y,'Strategy':selected.mean() if selected.notna().all() else np.nan,'Universe':ret.mean(),'Selected':len(chosen),'Missing returns':int(selected.isna().sum())}); members.append(chosen.assign(Year=y,Return=selected).reset_index())
 return pd.DataFrame(results),pd.concat(members,ignore_index=True) if members else pd.DataFrame()

# Additional ratios calculated only when underlying fields exist.
_base_snapshot=snapshot
def snapshot(h,p,date):
 s=_base_snapshot(h,p,date)
 def div(a,b): return a/b.where(b>0)
 s['CFY']=div(s.cfo,s['Market cap']); s['FCFY']=div(s.cfo-s.capex.abs(),s['Market cap']) if 'capex' in s else np.nan
 s['ROE']=div(s.net_income,s.equity); s['Margin']=div(s.ebit,s.sales); s['ROC']=div(s.ebit,s.total_assets-s.current_liab)
 s['P/E']=s['P/E'].where(s.net_income>0)
 return s.replace([np.inf,-np.inf],np.nan)

def rank_screen(s, rules, cut=0, pct=15, gate='STA', gate_high=False):
 required=list(rules)+([gate] if cut and gate not in rules else [])
 eligible=s.dropna(subset=required).copy()
 stage=eligible.sort_values(gate,ascending=not gate_high).head(int(np.ceil(len(eligible)*(1-cut/100)))) if cut else eligible.copy()
 total=sum(w for high,w in rules.values())
 stage['Score']=sum(stage[m].rank(pct=True,ascending=high)*w for m,(high,w) in rules.items())/total*100
 stage=stage.sort_values('Score',ascending=False); stage['Rank']=range(1,len(stage)+1)
 return eligible,stage,stage.head(int(np.ceil(len(stage)*pct/100))).copy()

def experiment(h,p,rules,cut,pct,short,dates,gate='STA',gate_high=False):
 rows=[]; members=[]
 for a,b in zip(dates,dates[1:]):
  s=snapshot(h,p,a); eligible,stage,f=rank_screen(s,rules,cut,pct,gate,gate_high)
  end=p[(p.date<b)&(p.date>=b-pd.Timedelta(days=10))].sort_values('date').drop_duplicates('ticker').set_index('ticker')['Adj Close']
  # last observation per ticker
  end=p[(p.date<b)&(p.date>=b-pd.Timedelta(days=10))].sort_values('date').drop_duplicates('ticker',keep='last').set_index('ticker')['Adj Close']
  r=end/s['Adj Close']-1; rr=r.reindex(f.index); bench=r.reindex(eligible.index)
  rows.append({'Period end':b,'Strategy':(-1 if short else 1)*rr.mean() if len(rr) and rr.notna().all() else np.nan,'Universe':bench.mean(),'Selected':len(f),'Missing returns':rr.isna().sum()})
  members.append(f.assign(Period=a,Underlying_return=rr).reset_index())
 return pd.DataFrame(rows),pd.concat(members,ignore_index=True) if members else pd.DataFrame()

# Prior-year comparisons use only records available before the screening date.
_snapshot_v2=snapshot
def snapshot(h,p,date):
 p=p.copy(); p['date']=pd.to_datetime(p.date)
 s=_snapshot_v2(h,p,date)
 prev=h.copy(); prev['fye']=pd.to_datetime(prev.fye); prev['filed']=pd.to_datetime(prev.filed)
 prev=prev[prev.filed<pd.Timestamp(date)]
 prev=prev.merge(s[['fye']].rename(columns={'fye':'current_fye'}),left_on='ticker',right_index=True)
 prev=prev[(prev.fye<prev.current_fye)&(prev.fye>=prev.current_fye-pd.Timedelta(days=550))].sort_values('fye').drop_duplicates('ticker',keep='last').set_index('ticker').reindex(s.index)
 def div(a,b): return a/b.where(b>0)
 s['Asset growth']=div(s.total_assets,prev.total_assets)-1
 s['Margin growth']=div(s.gross_profit,s.sales)-div(prev.gross_profit,prev.sales)
 s['ROA change']=s.ROA-div(prev.net_income,prev.total_assets)
 s['Debt ratio']=div(s.total_debt,s.total_assets)
 s['Current ratio']=div(s.current_assets,s.current_liab)
 s['Cash conversion']=div(s.cfo,s.net_income)
 return s.replace([np.inf,-np.inf],np.nan)
