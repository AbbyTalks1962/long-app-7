import argparse,time
from pathlib import Path
import pandas as pd
import yfinance as yf
P=Path(__file__).parent/'data'; P.mkdir(exist_ok=True)
a=argparse.ArgumentParser(); a.add_argument('--limit',type=int,default=1000); args=a.parse_args()
u=pd.read_csv('https://raw.githubusercontent.com/JANalytics/us-stock-universe/main/us_listed_companies.csv',low_memory=False).dropna(subset=['Ticker']).drop_duplicates('Ticker'); u['coverage']=u.notna().sum(axis=1); u=u.sort_values('coverage',ascending=False)
fields={'sales':['Total Revenue'],'net_income':['Net Income'],'ebit':['EBIT','Operating Income'],'gross_profit':['Gross Profit'],'total_assets':['Total Assets'],'equity':['Stockholders Equity'],'shares':['Ordinary Shares Number'],'total_debt':['Total Debt'],'cash':['Cash Cash Equivalents And Short Term Investments','Cash And Cash Equivalents'],'liabilities':['Total Liabilities Net Minority Interest'],'current_assets':['Current Assets'],'current_liab':['Current Liabilities'],'retained':['Retained Earnings'],'cfo':['Operating Cash Flow'],'capex':['Capital Expenditure']}
rows=[]; prices=[]; selected=[]
def save():
 pd.DataFrame(selected).to_csv(P/'universe.csv',index=False); pd.concat(rows,ignore_index=True).to_parquet(P/'history.parquet',index=False); pd.concat(prices,ignore_index=True).to_parquet(P/'prices.parquet',index=False)
for _,r in u.iterrows():
 if len(selected)>=args.limit: break
 t=str(r.Ticker)
 try:
  q=yf.Ticker(t.replace('.','-')); statements=[q.income_stmt,q.balance_sheet,q.cashflow]; dates=sorted(set.intersection(*(set(x.columns) for x in statements))); records=[]
  for d in dates:
   rec={'ticker':t,'fye':pd.Timestamp(d),'filed':pd.Timestamp(d)+pd.Timedelta(days=180)}
   for k,names in fields.items():
    rec[k]=next((float(x.loc[n,d]) for x in statements for n in names if n in x.index and pd.notna(x.loc[n,d])),float('nan'))
   records.append(rec)
  h=pd.DataFrame(records).dropna(subset=['sales','net_income','total_assets','cfo','equity','ebit','shares','total_debt','cash']) if records else pd.DataFrame()
  if len(h)<3: continue
  p=q.history(start='2019-01-01',end='2026-12-01',auto_adjust=False)
  if len(p)<500 or 'Adj Close' not in p: continue
  p=p.reset_index(); p['date']=pd.to_datetime(p.Date).dt.strftime('%Y-%m-%d'); p['ticker']=t
  rows.append(h); prices.append(p[['ticker','date','Close','Adj Close']]); selected.append(r.to_dict()); print(len(selected),t,flush=True)
  if len(selected)%25==0: save()
 except Exception as e: print(t,str(e)[:150],flush=True)
 finally: time.sleep(.5)
if not selected: raise RuntimeError('No eligible companies downloaded')
save(); print(f'Saved {len(selected)} of {args.limit} requested companies')
