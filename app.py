from pathlib import Path
import pandas as pd
import streamlit as st
from engine import snapshot,screen,backtest
st.set_page_config(page_title='Equity Screening Lab',layout='wide')
st.title('Equity Screening Lab'); st.caption('Fixed historical records for educational research; not current investment recommendations.')
P=Path(__file__).parent/'data'
@st.cache_data
def load():
 u=pd.read_csv(P/'universe.csv'); h=pd.read_parquet(P/'history.parquet'); p=pd.read_parquet(P/'prices.parquet'); p.date=pd.to_datetime(p.date); return u,h,p
try: u,h,p=load()
except FileNotFoundError: st.error('Database not prepared. Run prepare.py before deploying. See README.'); st.stop()
st.sidebar.metric('Companies in database',u.Ticker.nunique()); st.sidebar.caption('Only companies in this database are searchable.')
if 'page' not in st.session_state: st.session_state.page='Long Strategy'
page=st.sidebar.radio('Explore',['Long Strategy','Short Strategy','Individual Stock Analysis','Investing Basics & Backtesting'],key='page')
labels={'STA':'Accruals / assets','GPA':'Gross profit / assets','CFOA':'Operating cash flow / assets','ROA':'Return on assets','P/E':'Price / earnings','EY':'Enterprise yield','BTM':'Book / market','Z':'Altman Z (manufacturing model)'}
name=u.set_index('Ticker')['Issuer'] if 'Issuer' in u else pd.Series(u.Ticker.values,index=u.Ticker)
def show_company(t): st.session_state.page='Individual Stock Analysis'; st.session_state.company=t
if page in ['Long Strategy','Short Strategy']:
 short=page.startswith('Short'); st.header(page); st.write('Research accounting warning signs and weaker profitability.' if short else 'Research financial reliability, profitability and valuation using historical statements.')
 date=st.date_input('Historical formation date',value=pd.Timestamp('2026-07-01').date(),min_value=pd.Timestamp('2014-07-01').date(),max_value=pd.Timestamp('2026-11-30').date()); cut=st.slider('Remove percentage based on accruals',0,90,50); pct=st.slider('Select percentage of remaining companies',1,50,15); metrics=st.multiselect('Ranking measures',list(labels),default=['ROA','CFOA'] if short else ['P/E','EY'],format_func=lambda x:labels[x]);
 if not metrics: st.stop()
 high=[st.checkbox(f'Prefer higher {m}',value=(m in ['STA','P/E'] if short else m not in ['STA','P/E']),key=m) for m in metrics]; s=snapshot(h,p,date); final=screen(s,metrics,high,cut,pct,short); tabs=st.tabs(['Overview','Screening process','Ratio analysis','Final Portfolio']);
 with tabs[0]: st.write('Accruals are earnings minus operating cash flow, divided by assets. The screen excludes missing required ratios before ranking.'); st.write(labels)
 with tabs[1]: st.metric('Historical observations (estimated reporting lag)',len(s)); st.metric('Complete required ratios',len(s.dropna(subset=list(set(metrics+['STA']))))); st.metric('Final companies',len(final))
 with tabs[2]: st.dataframe(s[metrics+(['STA'] if 'STA' not in metrics else [])]);
 with tabs[3]:
  st.subheader('Final Short Portfolio' if short else 'Final Long Portfolio'); f=final[metrics+['Score']].copy(); f.insert(0,'Company',f.index.map(name)); f.insert(0,'Rank',range(1,len(f)+1)); st.dataframe(f); st.download_button('Download portfolio',f.to_csv(),'portfolio.csv');
  if len(f): t=st.selectbox('View selected company',f.index); st.button('Open company analysis',on_click=show_company,args=(t,))
elif page=='Individual Stock Analysis':
 st.header(page); st.info('Search includes only companies analyzed in this application, not every listed company.'); t=st.selectbox('Company',sorted(u.Ticker.unique()),format_func=lambda x:f'{x} — {name.get(x,x)}',key='company'); st.dataframe(u[u.Ticker==t]); st.subheader('Annual financial statements (reported currency units)'); st.dataframe(h[h.ticker==t].sort_values('fye')); st.subheader('Historical adjusted prices'); st.line_chart(p[p.ticker==t].set_index('date')['Adj Close']); st.subheader('Historical ratios'); st.dataframe(snapshot(h,p,'2026-07-01').reindex([t])[list(labels)])
else:
 st.header('Investing Basics & Backtesting'); st.write('Long research studies companies with strong financial quality or attractive valuations. Short research studies weaker companies; actual short selling has substantial risks. A backtest ranks using statements dated at least 180 days before formation (estimated availability) and measures later returns.'); st.write('A strategy is effective in a historical test if it achieves its stated objective relative to a benchmark; a poor result may reflect weak signals, concentration or overfitting. Neither proves future performance.'); st.write(labels); start,end=st.slider('July-to-July test years',2022,2026,(2023,2026)); pct=st.slider('Selection percentage',5,50,15); m=st.multiselect('Test measures',list(labels),default=['P/E','EY']);
 if m and st.button('Run historical backtest'):
  r,mem=backtest(h,p,m,[x not in ['P/E','STA'] for x in m],50,pct,start,end); st.dataframe(r); st.line_chart((1+r.set_index('Year')[['Strategy','Universe']]).cumprod(skipna=False)*10000); st.caption('Equal-weight annual returns; universe benchmark excludes unavailable returns. Missing selected returns invalidate that year. Restated statements and estimated availability can introduce lookahead bias. Current-universe survivorship bias, trading costs, delistings and historical share-count/split alignment limitations remain.'); st.subheader('Historical portfolio constituents'); st.dataframe(mem); st.download_button('Download backtest',r.to_csv(index=False),'backtest.csv')
