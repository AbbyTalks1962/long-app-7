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
