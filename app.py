"""Equity Screening Lab — offline educational dashboard."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from engine import clean,snapshot,rank_screen,experiment,growth,RATIOS

st.set_page_config(page_title="Equity Screening Lab",page_icon="📊",layout="wide")
st.markdown("""<style>
.block-container{max-width:1350px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{border-right:1px solid #aab7c433}
[data-testid="stMetric"]{border:1px solid #7793a633;border-radius:14px;padding:16px; min-height:112px}
[data-testid="stMetricLabel"]{font-weight:600}
h1,h2,h3{letter-spacing:-.025em}
.lab-hero{background:linear-gradient(110deg,#142d3c,#214d61);color:#fff;padding:25px 30px;border-radius:18px;margin-bottom:18px}
.lab-hero h1{color:#fff;margin:0 0 8px;font-size:2rem}.lab-hero p{color:#d4e6eb;margin:0;line-height:1.6}
.lab-kicker{font-size:.73rem;letter-spacing:.13em;font-weight:700;color:#b0e0dd;margin-bottom:8px}
</style>""",unsafe_allow_html=True)
DATA=Path(__file__).parent/'data'
# code: friendly name, group, plain explanation, long direction, display
M={
'STA':('Scaled total accruals (STA)','Accounting reliability','(Net income − operating cash flow) / assets. A high number means reported profit exceeds operating cash by more; investigate why.',False,'%'),
'SNOA':('Net operating assets (SNOA, estimate)','Accounting reliability','(Assets − cash − liabilities + debt) / assets. High net operating assets may indicate more investment in non-cash operating assets; this simplified calculation uses available balances.',False,'%'),
'Z':('Altman Z-score (estimate)','Financial health','1.2 × working capital/assets + 1.4 × retained earnings/assets + 3.3 × operating earnings/assets + 0.6 × market equity/liabilities + 0.999 × sales/assets. Higher suggests lower distress under the original public manufacturing model; not universal.',True,'number'),
'PMAN':('Probability of manipulation (PMAN)','Accounting reliability','A statistical model estimating accounting manipulation risk; not a finding of fraud. The stored fields do not support this full model.',False,'%'),
'PFD':('Probability of financial distress (PFD)','Financial health','A statistical forecast of distress using accounting and market inputs. The full model is not supported by the saved fields.',False,'%'),
'M-score':('Beneish M-score','Accounting reliability','Eight-variable accounting manipulation warning model. Missing receivables, depreciation, expense and other inputs prevent a dependable calculation.',False,'number'),
'F-score':('Piotroski F-score','Financial health','Nine binary checks of profits, cash flow, leverage, liquidity, equity issuance and efficiency. All nine must be present for the full score.',True,'number'),
'Quality checks':('Available quality checks (partial)','Financial health','Share of available Piotroski-style checks passed, with at least four checks required. Not a full F-score; different firms may have different checks available.',True,'%'),
'GPA':('Gross profitability (GPA)','Profitability','Gross profit / assets. Higher means more gross profit for each dollar invested in assets.',True,'%'),
'CFOA':('Cash flow on assets (CFOA)','Profitability','Operating cash flow / assets. Shows how much cash operations generate relative to assets.',True,'%'),
'ROA':('Return on assets (ROA)','Profitability','Net income / assets. Shows how efficiently assets produce profit.',True,'%'),
'ROE':('Return on equity (ROE)','Profitability','Net income / positive book equity. A high value can also reflect leverage.',True,'%'),
'ROC':('Return on capital (simplified)','Profitability','Operating earnings / (assets − current liabilities). A simplified measure of operating return on capital.',True,'%'),
'Margin':('Operating margin','Profitability','Operating earnings / revenue. The share of sales left after operating costs.',True,'%'),
'Gross margin':('Gross margin','Profitability','Gross profit / sales. The share of revenue remaining after direct costs.',True,'%'),
'BTM':('Book-to-market (BTM)','Valuation','Book equity / market capitalization. Higher positive values may indicate a cheaper price relative to book value.',True,'%'),
'EY':('EBIT enterprise yield','Valuation','Operating earnings / (market capitalization + debt − cash). High positive values mean more operating earnings per dollar of enterprise value.',True,'%'),
'CFY':('Operating cash flow yield','Valuation','Operating cash flow / market capitalization. A higher positive yield means more cash per dollar of equity value.',True,'%'),
'FCFY':('Free cash flow yield','Valuation','(Operating cash flow − capital spending) / market capitalization.',True,'%'),
'P/E':('Price-to-earnings (P/E)','Valuation','Market capitalization / positive earnings. Lower positive multiples are conventional value signals; high multiples may reflect growth expectations. Loss-making companies have unavailable P/E.',False,'multiple'),
'P/B':('Price-to-book (P/B)','Valuation','Market capitalization / positive book equity. Lower multiples may indicate a cheaper valuation.',False,'multiple'),
'Asset growth':('Asset growth','Growth & consistency','Change in total assets over a consecutive annual period. Rapid growth can also indicate investment risk.',False,'%'),
'Margin growth':('One-year gross margin change','Growth & consistency','Current gross margin minus prior-year gross margin. Not the book’s long-horizon MG.',True,'%'),
'ROA change':('Change in return on assets','Growth & consistency','Difference between current and prior-year net income/assets.',True,'%'),
'Debt ratio':('Debt / assets','Financial health','Total debt divided by total assets. Higher indicates more debt relative to the asset base.',False,'%'),
'Current ratio':('Current ratio','Financial health','Current assets / current liabilities. Higher can indicate more ability to meet near-term obligations.',True,'multiple'),
'Cash conversion':('Cash conversion','Accounting reliability','Operating cash flow / positive net income. Shows cash backing of earnings.',True,'multiple'),
'Revenue growth':('Revenue growth','Growth & consistency','Sales change over a comparable annual period.',True,'%'),
'MS':('Margin stability (MS)','Growth & consistency','Book-specific long-horizon margin stability requires more comparable annual periods than the saved dataset reliably provides.',True,'number'),
'MG':('Margin growth (MG)','Growth & consistency','Book-specific long-horizon margin growth; different from the available one-year gross margin change.',True,'%'),
'MaxMargin':('Maximum margin rank','Growth & consistency','Combined margin stability and growth rank; requires the underlying long-horizon measures.',True,'number'),
'Long-term profitability':('Long-term profitability','Growth & consistency','Multi-year historical profitability; the book-specific long-horizon measure is not implemented.',True,'%')
}
def fmt(m,x):
    if pd.isna(x): return 'Unavailable'
    return f'{x:.1%}' if M[m][4]=='%' else f'{x:.2f}×' if M[m][4]=='multiple' else f'{x:.2f}'
@st.cache_data(show_spinner=False)
def load(paths):
    return clean(pd.read_csv(DATA/'universe.csv'),pd.read_parquet(DATA/'history.parquet'),pd.read_parquet(DATA/'prices.parquet'))
def hero(title,sub,tag):
    st.markdown(f'<div class="lab-hero"><div class="lab-kicker">{tag}</div><h1>{title}</h1><p>{sub}</p></div>',unsafe_allow_html=True)
try:
    paths=tuple((DATA/f).stat().st_mtime_ns for f in ['universe.csv','history.parquet','prices.parquet'])
    u,h,p=load(paths)
except Exception as e:
    hero('Equity Screening Lab','Your saved data stays separate from the website.','OFFLINE DATABASE')
    st.error('The saved database could not be opened. Restore data/universe.csv, data/history.parquet and data/prices.parquet in this repository. No data collection is started.')
    st.caption(str(e)); st.stop()
u=u.set_index('Ticker')
name=u.get('Issuer',u.get('Company',pd.Series(u.index,index=u.index))).fillna(pd.Series(u.index,index=u.index)).astype(str)
sector=u.get('Sector',pd.Series('Unclassified',index=u.index)).fillna('Unclassified').astype(str)
industry=u.get('SIC Industry',u.get('Industry',sector)).fillna('Unclassified').astype(str)
meta=pd.DataFrame({'Company':name,'Sector':sector,'Industry':industry})
last=p.date.max()+pd.Timedelta(days=1); first=h.filed.min()+pd.Timedelta(days=1)
@st.cache_data(show_spinner=False,max_entries=60)
def snap(date,version=paths):
    return snapshot(h,p,date).join(meta)
latest=snap(last)
def title_for(t): return f'{t} — {name.get(t,t)}'
def cards(items):
    cols=st.columns(len(items))
    for c,(label,val,helptext) in zip(cols,items):
        c.metric(label,val,help=helptext)
def bar(df,x,y,title,color='#287a83',format=None):
    xenc=alt.X(x+':Q',title=x,axis=alt.Axis(format=format) if format else alt.Axis())
    ch=alt.Chart(df).mark_bar(color=color,cornerRadiusEnd=5).encode(x=xenc,y=alt.Y(y+':N',sort=None,title=None),tooltip=list(df.columns)).properties(title=title,height=max(140,min(420,40*len(df))))
    st.altair_chart(ch,use_container_width=True)
def glossary(s,short=None):
    for group in dict.fromkeys(v[1] for v in M.values()):
        with st.expander(group,expanded=group in ('Accounting reliability','Valuation')):
            for m,v in M.items():
                if v[1]!=group: continue
                n=int(s[m].notna().sum())
                st.markdown(f'**{v[0]}** · {n:,} companies with this measure')
                st.write(v[2])
                st.caption(('Long: '+('higher' if v[3] else 'lower')+' · Short: '+('lower' if v[3] else 'higher')) if short is None else ('Preferred for this screen: '+('Higher' if v[3]!=short else 'Lower')))
                if not n: st.caption('Unavailable at this date; not used in calculations.')
def config(s,short,key,defaults,where=st.sidebar,default_cut=None):
    avail=[m for m in M if s[m].notna().any()]
    if not avail: where.warning('No ratios are available on this date.'); return None
    where.markdown('### 1 · Choose the financial signals')
    where.caption('Pick the characteristics that matter. Higher/lower preferences are explained below.')
    d=[m for m in defaults if m in avail] or avail[:2]
    selected=where.multiselect('Financial ratios to rank',avail,default=d,format_func=lambda m:M[m][0],key=key+'metrics')
    rules={}
    for m in selected:
        rules[m]=(M[m][3]!=short,2)
    with where.expander('Customize directions, importance and limits'):
        thresholds={}
        for m in selected:
            st.markdown('**'+M[m][0]+'**')
            st.caption(M[m][2])
            c1,c2=st.columns(2)
            direction=c1.radio('Prefer',['Higher','Lower'],index=0 if rules[m][0] else 1,key=key+m+'dir',horizontal=True)
            weight=c2.selectbox('Importance',['Low','Medium','High'],index=1,key=key+m+'weight',help='Low = 1, Medium = 2, High = 3. Importance changes the contribution to the ranking, not the ratio itself.')
            rules[m]=(direction=='Higher',{'Low':1,'Medium':2,'High':3}[weight])
            limit=st.checkbox('Require a numerical limit',key=key+m+'limit')
            if limit:
                value=st.number_input(('Minimum' if direction=='Higher' else 'Maximum')+' value (decimal for percentages)',value=float(s[m].median()),format='%.4f',key=key+m+'threshold')
                thresholds[m]=(direction=='Higher',value)
        coverage=st.slider('Required share of selected ratios present (%)',25,100,75,5,key=key+'coverage',help='100% requires every selected ratio. Missing results are never treated as actual zero ratios; partial scores penalize missing signals.')
        demean=st.checkbox('Compare within industries (demeaning)',key=key+'demean',help='Subtract industry average for groups with at least three observations; smaller groups use the overall average.')
    where.markdown('### 2 · Filter the starting group')
    cut=where.slider('Remove poorest matches to initial signal (%)',0,90,(50 if not short else 25) if default_cut is None else default_cut,5,key=key+'cut',help='This percentage is removed from eligible companies, not the original database.')
    gate=where.selectbox('Initial filter',avail,index=avail.index('STA') if 'STA' in avail else 0,format_func=lambda m:M[m][0],key=key+'gate')
    gh=where.radio('Keep companies with',['Higher values','Lower values'],index=0 if M[gate][3]!=short else 1,key=key+'gate'+gate)=='Higher values'
    where.markdown('### 3 · Select the final portfolio')
    pct=where.slider('Keep strongest matches (%)',1,100,15,1,key=key+'pct',help='Percentage of companies remaining after the initial filter.')
    if not rules: where.info('Choose at least one ratio.'); return None
    return dict(rules=rules,cut=cut,pct=pct,gate=gate,gate_high=gh,thresholds=thresholds,coverage=coverage,demean=demean)
def portfolio(f,rules):
    out=f[['Rank','Company','Sector','Score']+list(rules)].copy()
    def reason(row):
        vals=[(row[m+' fit'],m) for m in rules if pd.notna(row[m+' fit'])]
        return '; '.join(f'{M[m][0]} {fmt(m,row[m])} (fit {v:.0f}/100)' for v,m in sorted(vals,reverse=True)[:3])
    out['Why selected']=f.apply(reason,axis=1) if len(f) else ''
    return out.rename_axis('Ticker').reset_index()
def formatted(df):
    return df.style.format({m:(lambda x,m=m:fmt(m,x)) for m in M if m in df},na_rep='—').format({'Score':'{:.1f}'} if 'Score' in df else {},na_rep='—')
def open_company(t,date):
    st.session_state['page']='Individual Stock Analysis'; st.session_state['company']=t; st.session_state['stock_date']=date
def send_test(short,cfg,sectors):
    st.session_state['page']='Investing Basics'; st.session_state['saved_config']=(short,cfg,sectors); st.session_state['bt_source']='Use last screening rules'
with st.sidebar:
    st.markdown('## Equity Screening Lab')
    st.caption('EXPLORE · ANALYZE · TEST · LEARN')
    page=st.radio('Workspace',['Short Strategy','Long Strategy','Individual Stock Analysis','Investing Basics'],key='page')
    st.divider()
    st.metric('Saved companies',len(u))
    st.caption(f'Offline database · prices through {p.date.max():%b %d, %Y}. No downloads or live prices.')
if page in ['Long Strategy','Short Strategy']:
    short=page.startswith('Short')
    hero(page,'Identify financial weakness and accounting warning signs in historical records.' if short else 'Find companies that combine attractive historical valuations with financial quality.','01 / STOCK SCREENING')
    st.info('A short position benefits from a price decline, but losses can exceed the initial investment. The screen identifies warning signs, not certain future declines.' if short else 'A long position benefits when a share rises in value. A low price relative to earnings is only useful if the business is financially sound.')
    date=st.sidebar.date_input('Historical formation date',last.date(),min_value=min(first,last).date(),max_value=last.date(),key=page+'date')
    s=snap(pd.Timestamp(date))
    sectors=st.sidebar.multiselect('Limit to selected sectors (optional)',sorted(sector.unique()),key=page+'sectors')
    if sectors: s=s[s.Sector.isin(sectors)]
    defaults=['STA','Z','F-score','Quality checks','PMAN','SNOA'] if short else ['BTM','STA','Z','EY','CFY','P/E','GPA','F-score','Quality checks','PMAN']
    cfg=config(s,short,page,defaults)
    if cfg is None: st.stop()
    e,a,f=rank_screen(s,**cfg); rules=cfg['rules']; gate=cfg['gate']
    cards([('Companies in scope',len(s),'Available statements at formation date'),('Eligible',len(e),'Meet data and limits'),('After filter',len(a),'Survive initial elimination'),('Final portfolio',len(f),'Chosen by combined ranking')])
    tabs=st.tabs(['Overview','Screening process','Ratio analysis','Final Portfolio'])
    with tabs[0]:
        st.subheader('How this strategy works')
        stages=pd.DataFrame({'Stage':['1 · In scope','2 · Eligible','3 · After filter','4 · Final portfolio'],'Companies':[len(s),len(e),len(a),len(f)]})
        bar(stages,'Companies','Stage','Follow the companies through the screen',color='#287a83' if not short else '#a65e42')
        st.caption('The final group is a fraction of the survivors, not a fraction of the full database.')
        for heading,body in [('1. Check the information',f'{len(s)-len(e)} companies do not meet the selected data coverage or numerical limits.'),('2. Screen the companies',f'Keep {"higher" if cfg["gate_high"] else "lower"} {M[gate][0]} values and remove the weakest {cfg["cut"]}% of eligible firms.'),('3. Rank the survivors','Each selected ratio is converted into a relative score. Importance changes the influence of each signal; 100 means the strongest relative fit, not a return forecast.'),('4. Form the portfolio',f'Take the strongest {cfg["pct"]}% of the remaining companies. This yields {len(f)} real companies from the saved database.')]:
            with st.container(border=True): st.markdown('**'+heading+'**'); st.write(body)
        st.subheader('Your selected signals at a glance')
        for m,(high,w) in rules.items():
            st.markdown(f'**{M[m][0]} · {"Higher" if high else "Lower"} preferred** — {M[m][2]}')
        st.subheader('Understand the ratios')
        glossary(s,short)
        st.subheader('Selected companies — preview')
        if len(f): st.dataframe(portfolio(f,rules)[['Rank','Ticker','Company','Sector','Score']].head(10),hide_index=True,use_container_width=True)
        st.caption('Open Final Portfolio for the complete list, explanations, sector chart and company research.')
    with tabs[1]:
        st.subheader('Where did the companies go?')
        stages=pd.DataFrame({'Stage':['1 · In scope','2 · Eligible','3 · After filter','4 · Final portfolio'],'Companies':[len(s),len(e),len(a),len(f)]})
        bar(stages,'Companies','Stage','Companies remaining at each stage')
        st.caption('Each bar is a count, not a percent. The final selection percentage applies only to companies remaining after the initial filter.')
        for label,before,after in [('Data & limits',len(s),len(e)),('Initial screen',len(e),len(a)),('Final ranking',len(a),len(f))]:
            st.write(f'**{label}:** {before:,} entered → {after:,} kept → {before-after:,} removed ({(before-after)/before:.0%} of this stage)' if before else f'**{label}:** no companies entered this stage.')
        audit=s[['Company','Sector']].copy(); audit['Outcome']='Missing required data or failed limit'; audit.loc[e.index,'Outcome']='Removed by initial filter'; audit.loc[a.index,'Outcome']='Ranked, not selected'; audit.loc[f.index,'Outcome']='Final portfolio'
        st.dataframe(audit,use_container_width=True)
        st.download_button('Download screening audit',audit.to_csv(),'screening_audit.csv')
    with tabs[2]:
        st.subheader('What distinguishes the selected companies?')
        m=st.selectbox('Financial measure to explore',list(rules),format_func=lambda m:M[m][0])
        st.write(M[m][2])
        c=pd.DataFrame({'Group':['Eligible companies','Final portfolio'],'Typical value':[e[m].median(),f[m].median()]})
        bar(c,'Typical value','Group','Median ratio comparison',format='.1%' if M[m][4]=='%' else '.2f')
        st.caption(f'Eligible median: {fmt(m,e[m].median())} · Portfolio median: {fmt(m,f[m].median())}. The median is the middle observation, not a prediction.')
        if len(a):
            st.dataframe(a[['Company',m,m+' adjusted',m+' fit']].sort_values(m+' fit',ascending=False),use_container_width=True)
        st.subheader('Data coverage')
        cov=pd.DataFrame({'Ratio':[M[k][0] for k in M],'Available':[int(s[k].notna().sum()) for k in M]})
        st.dataframe(cov,hide_index=True,use_container_width=True)
    with tabs[3]:
        st.subheader('Final Short Portfolio' if short else 'Final Long Portfolio')
        if f.empty: st.warning('No companies match this combination. Relax a limit, reduce elimination, or choose fewer ratios.')
        else:
            out=portfolio(f,rules)
            st.caption(f'{len(f)} selected companies. Rank 1 best matches your rules. The table is sortable; click a column heading.')
            st.dataframe(formatted(out),hide_index=True,use_container_width=True)
            st.download_button('Download all selected companies',out.to_csv(index=False),'final_portfolio.csv')
            count=out.Sector.value_counts().rename_axis('Sector').reset_index(name='Companies')
            bar(count,'Companies','Sector','Which sectors are represented?')
            st.caption('Counts show concentration; they are not allocation recommendations.')
            t=st.selectbox('Explore a selected company',list(f.index),format_func=title_for)
            st.button('Open Individual Stock Analysis',on_click=open_company,args=(t,date))
            st.button('Test these screening rules historically',on_click=send_test,args=(short,cfg,sectors))
elif page=='Individual Stock Analysis':
    hero('Individual Stock Analysis','Choose any company in the saved database and understand its financial statements, ratios and historical trends.','02 / COMPANY RESEARCH')
    st.info('The searchable directory contains only companies included in this app, not every publicly traded company.')
    t=st.selectbox('Search by company name or ticker',sorted(u.index),format_func=title_for,key='company')
    date=st.date_input('Historical analysis date',last.date(),min_value=min(first,last).date(),max_value=last.date(),key='stock_date')
    s=snap(pd.Timestamp(date)); q=h[(h.ticker==t)&(h.filed<pd.Timestamp(date))].sort_values(['fye','filed']).drop_duplicates('fye',keep='last')
    st.header(title_for(t)); st.caption(sector[t]+' · '+industry[t])
    row=s.reindex([t]).iloc[0]
    cards([('Annual statements',str(len(q)),'Saved and available by the chosen date'),('Accruals',fmt('STA',row.STA),'Net income less operating cash flow relative to assets'),('Enterprise yield',fmt('EY',row.EY),'Operating earnings relative to enterprise value')])
    tabs=st.tabs(['Ratio guide','Financial statements','Historical trends','Company directory'])
    with tabs[0]:
        peer=s[s.Industry==industry[t]]
        m=st.selectbox('Explore a ratio',list(M),format_func=lambda m:M[m][0],index=0)
        st.subheader(M[m][0]); st.write(M[m][2])
        c=pd.DataFrame({'Group':[t,'Industry median','Universe median'],'Value':[row[m],peer[m].median(),s[m].median()]})
        bar(c,'Value','Group','Compare with similar companies',format='.1%' if M[m][4]=='%' else '.2f')
        st.write(f'{t}: **{fmt(m,row[m])}** · Industry median: **{fmt(m,peer[m].median())}** ({peer[m].notna().sum()} available peers including this company).')
        st.caption('Compare using the same formation date. A high or low ratio is a signal to investigate, not proof of performance.')
        st.dataframe(pd.DataFrame([{'Ratio':v[0],'Company':fmt(k,row[k]),'Industry median':fmt(k,peer[k].median()),'What it means':v[2]} for k,v in M.items()]),hide_index=True,use_container_width=True)
    with tabs[1]:
        st.write('Annual financial statement highlights from your saved data. Currency units are as reported by the source; no missing line is set to zero.')
        for title,fields in [('Income statement',['sales','gross_profit','ebit','net_income']),('Balance sheet',['total_assets','equity','liabilities','cash','total_debt','current_assets','current_liab','retained']),('Cash flow statement',['cfo','capex'])]:
            st.subheader(title)
            labels={'sales':'Revenue','gross_profit':'Gross profit','ebit':'Operating earnings (EBIT)','net_income':'Net income','total_assets':'Total assets','equity':'Book equity','liabilities':'Total liabilities','cash':'Cash','total_debt':'Total debt','current_assets':'Current assets','current_liab':'Current liabilities','retained':'Retained earnings','cfo':'Operating cash flow','capex':'Capital expenditures'}
            table=q.set_index('fye')[fields].T.rename(index=labels); table.columns=[d.strftime('%Y-%m-%d') for d in table.columns]
            st.dataframe(table.style.format('{:,.0f}',na_rep='—'),use_container_width=True)
        st.download_button('Download saved annual statements',q.to_csv(index=False),'company_statements.csv')
    with tabs[2]:
        st.subheader('How have the company’s finances changed?')
        c1,c2=st.columns(2)
        c1.markdown('**Revenue over time**')
        c1.line_chart(q.set_index('fye')[['sales']].rename(columns={'sales':'Revenue'}))
        c2.markdown('**Profit compared with cash flow**')
        c2.line_chart(q.set_index('fye')[['net_income','cfo']].rename(columns={'net_income':'Net income','cfo':'Operating cash flow'}))
        st.caption('Revenue (sales), net income and operating cash flow are different measures. Comparing them helps assess whether earnings are supported by cash.')
        st.subheader('Historical share price (adjusted)')
        st.line_chart(p[(p.ticker==t)&(p.date<pd.Timestamp(date))].set_index('date')['Adj Close'])
        st.caption('Historical adjusted prices only; no current quote is requested.')
    with tabs[3]:
        st.dataframe(meta.rename_axis('Ticker').reset_index(),hide_index=True,use_container_width=True)
else:
    hero('Investing Basics & Backtesting','Learn how quantitative screens work, compare possible approaches, then test your own historical rules.','03 / HISTORICAL LEARNING LAB')
    st.warning('Past performance does not predict future behavior. Annual financial history may cover only about three years. Reporting dates are estimated, financials may have been restated, and today’s surviving universe is not the historic market.')
    tabs=st.tabs(['Start learning','Ratio guide','Strategy examples','Build & Backtest'])
    with tabs[0]:
        st.subheader('What happens when a stock price changes?')
        st.write('A simple classroom example: a stock starts at $100. Compare the gain or loss on one share, before costs. These are illustrative numbers, not historical data.')
        demo=pd.DataFrame({'Ending share price':['Falls to $80','Remains $100','Rises to $120'],'Long position':[-20,0,20],'Short position':[20,0,-20]}).set_index('Ending share price')
        st.bar_chart(demo)
        st.caption('Positive bars represent a gain and negative bars a loss. Short losses can exceed the initial exposure if the price rises enough.')
        for heading,body in [('Long vs. short','A long position gains if a stock rises; a short position gains if it falls before costs. Short selling can produce losses beyond the initial amount.'),('Value vs. quality','A low positive P/E means less is paid for a dollar of earnings, but cheap firms may have deteriorating finances. Quality measures help study that possibility.'),('What is backtesting?','Form a portfolio with statements believed available at a past date, then measure later price returns. Rebalance means form a new portfolio at the next date.'),('What makes an effective test?','Compare against a common benchmark, account for costs and missing data, and avoid repeatedly choosing rules solely because they worked in one short period.')]:
            with st.container(border=True): st.markdown('**'+heading+'**'); st.write(body)
    with tabs[1]: glossary(latest)
    with tabs[2]:
        st.subheader('Explore different research hypotheses')
        for hd,body in [('Value and quality','Look for attractive enterprise yield, book value and gross profitability, together with lower accruals.'),('Cheap only','Compare low positive P/E without a quality screen. Cheapness alone can select a value trap; whether it did so is an empirical question.'),('Financial weakness','Investigate higher accruals, lower Z-scores and weaker operating cash flow. These may not translate into falling share prices.'),('Overfitting','Changing the rules until a chart looks good is not evidence of predictability. Compare the same preset across multiple dates.')]:
            with st.container(border=True): st.markdown('**'+hd+'**'); st.write(body)
        st.info('Use the comparison option in Build & Backtest to see which of the first two approaches actually did better on the same saved historical data. No example is guaranteed to win.')
    with tabs[3]:
        imported=st.session_state.get('saved_config')
        source=st.radio('Starting point',['Build your own','Use last screening rules'] if imported else ['Build your own'],horizontal=True,key='bt_source')
        if source=='Use last screening rules':
            short,cfg,imported_sectors=imported; st.write(('Short' if short else 'Long')+' screen settings imported. Switch to Build your own to edit independently.')
        else:
            imported_sectors=[]
            preset=st.selectbox('Choose an example or customize',['Value + quality','Cheap only','Financial weakness','Custom'])
            short=st.radio('Position studied',['Long','Short'],index=int(preset=='Financial weakness'),key='side'+preset,horizontal=True)=='Short'
            defaults={'Value + quality':['EY','BTM','GPA','STA'],'Cheap only':['P/E'],'Financial weakness':['STA','Z','CFOA','Quality checks'],'Custom':['STA','EY']}[preset]
            cfg=config(latest,short,'bt'+preset+str(short),defaults,where=st,default_cut=0 if preset=='Cheap only' else None)
        freq=st.radio('Rebalance frequency',['Annually','Every six months','Quarterly'],horizontal=True)
        months={'Annually':12,'Every six months':6,'Quarterly':3}[freq]
        dates=list(pd.date_range(first.normalize(),last.normalize(),freq='MS'))
        dates=[d for d in dates if d.month in range(1,13,months)]
        dates=[d for d in dates if len(snap(d))>0 and not p[(p.date<d)&(p.date>=d-pd.Timedelta(days=10))].empty]
        if len(dates)<2: st.warning('There are not enough dated financial statements and prices for two historical formation dates.'); st.stop()
        window=st.select_slider('Historical testing window',dates,value=(dates[0],dates[-1]),format_func=lambda d:d.strftime('%b %Y'))
        dates=[d for d in dates if window[0]<=d<=window[1]]
        c1,c2,c3=st.columns(3)
        capital=c1.number_input('Starting simulation balance ($)',min_value=100,value=10000,step=100)
        cost=c2.number_input('Trading cost per side (basis points)',min_value=0,value=10,step=5,help='100 basis points = 1%. Applied to full entry and exit each period.')
        borrow=c3.number_input('Annual short borrowing cost (%)',min_value=0.0,value=2.0,step=.5)
        compare=st.checkbox('Compare value + quality with cheap only (long examples)')
        if st.button('Run historical backtest',type='primary',disabled=not cfg or len(dates)<2):
            with st.spinner('Re-forming historical portfolios using your saved records…'):
                r,mem=experiment(h,p,short=short,dates=dates,cost=cost,borrow=borrow,metadata=meta,sectors=imported_sectors,**cfg)
                examples={}
                if compare:
                    for label,keys in [('Value + quality',['EY','BTM','GPA','STA']),('Cheap only',['P/E'])]:
                        rr={m:(M[m][3],1) for m in keys if latest[m].notna().any()}
                        if rr:
                            test,_=experiment(h,p,rr,0,cfg['pct'],False,dates,cost=cost)
                            examples[label]=test.Strategy
                st.session_state['result']=(r,mem,examples,capital,short)
        if 'result' in st.session_state:
            r,mem,examples,capital_used,short_used=st.session_state['result']
            st.subheader('Historical results — last run')
            st.caption('Change settings and press Run historical backtest again to update.')
            series={'Selected strategy':r.Strategy,'Eligible universe (long)':r.Universe,**examples}
            curve=pd.DataFrame({k:[capital_used]+growth(v,capital_used) for k,v in series.items()},index=[r.Start.iloc[0]]+list(r.End))
            if r.Strategy.isna().any(): st.warning('At least one period has missing selected-company returns or no selections. The cumulative path stops rather than inventing a return.')
            ending=curve['Selected strategy'].iloc[-1]; b=curve['Eligible universe (long)'].iloc[-1]
            total=ending/capital_used-1; benchmark=b/capital_used-1
            dd=(curve['Selected strategy']/curve['Selected strategy'].cummax()-1).min()
            cards([('Total return',f'{total:.1%}' if pd.notna(total) else 'Incomplete','Gain/loss over full test'),('Benchmark return',f'{benchmark:.1%}' if pd.notna(benchmark) else 'Incomplete','Equal-weight eligible companies, not market index'),('Drawdown at observed dates',f'{dd:.1%}' if pd.notna(dd) else 'N/A','Largest fall from prior observed peak; not daily drawdown')])
            st.subheader('How would the starting balance have changed?')
            st.line_chart(curve)
            if pd.notna(total) and pd.notna(benchmark):
                st.write(f'The selected strategy {"outperformed" if total>benchmark else "underperformed" if total<benchmark else "matched"} the eligible-universe benchmark by {abs(total-benchmark)*100:.1f} percentage points. This is evidence about this sample only.')
            if examples:
                st.subheader('Compare the two example approaches')
                example_returns={k:curve[k].iloc[-1]/capital_used-1 for k in examples}
                if all(pd.notna(v) for v in example_returns.values()):
                    best=max(example_returns,key=example_returns.get); worst=min(example_returns,key=example_returns.get)
                    bar(pd.DataFrame({'Example':list(example_returns),'Total return':list(example_returns.values())}),'Total return','Example','Historical example performance',format='.1%')
                    if example_returns[best]!=example_returns[worst]: st.write(f'In this window, **{best}** performed better than **{worst}**. That does not prove the better-performing strategy will work in the future.')
                st.write('Example outcomes: '+', '.join(f'{k}: {curve[k].iloc[-1]/capital_used-1:.1%}' if pd.notna(curve[k].iloc[-1]) else k+': incomplete' for k in examples)+'. No strategy is assumed to win. The two examples may have different eligible company groups because their required data differ.')
            st.subheader('Period-by-period results')
            st.dataframe(r.style.format({'Strategy':'{:.2%}','Universe':'{:.2%}'},na_rep='Unavailable'),hide_index=True)
            st.subheader('Historical portfolio constituents')
            st.dataframe(mem.reindex(columns=['Period','ticker','Company','Sector','Rank','Score','Underlying_return']),hide_index=True)
            st.download_button('Download backtest results',r.to_csv(index=False),'backtest.csv')
            st.download_button('Download historical portfolios',mem.to_csv(index=False),'historical_portfolios.csv')
            st.caption('Equal initial exposure per period; short research uses inverse underlying return minus costs, with account values floored at zero. This simplified model omits intraperiod margin calls, recalls, taxes and delistings. Statements use estimated availability and split/currency alignment may be imperfect. Missing benchmark or portfolio returns invalidate cumulative results.')
st.divider()
st.caption('Educational research only · fixed JANalytics / Yahoo Finance dataset · no current investment recommendations.')
