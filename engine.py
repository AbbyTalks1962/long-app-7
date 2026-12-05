"""Read-only historical screening and simulation engine. Never downloads data."""
import numpy as np
import pandas as pd

FIELDS = ['sales','net_income','ebit','gross_profit','total_assets','equity','shares','total_debt','cash','liabilities','current_assets','current_liab','retained','cfo','capex','lt_debt','receivables','ppe','sga','dep_cf','minority_interest','preferred_stock','equity_issued']
RATIOS = ['STA','SNOA','Z','GPA','CFOA','ROA','ROE','ROC','Margin','Gross margin','BTM','EY','CFY','FCFY','P/E','P/B','Asset growth','Margin growth','ROA change','Debt ratio','Current ratio','Cash conversion','Revenue growth','F-score','Quality checks','M-score','PMAN','PFD','MS','MG','MaxMargin','Long-term profitability']

def div(a,b):
    return a / b.where(b>0)

def clean(u,h,p):
    u=u.copy(); h=h.copy(); p=p.copy()
    for frame,key in [(u,'Ticker'),(h,'ticker'),(p,'ticker')]:
        if key not in frame: raise ValueError(f'Missing required ticker column: {key}')
        frame[key]=frame[key].astype('string').str.strip().str.upper()
        frame.dropna(subset=[key],inplace=True)
    for col in ['fye','filed']:
        h[col]=pd.to_datetime(h[col],errors='coerce',utc=True).dt.tz_localize(None)
    p['date']=pd.to_datetime(p['date'],errors='coerce',utc=True).dt.tz_localize(None)
    for col in FIELDS+['PMAN','PFD']:
        if col not in h: h[col]=np.nan
        h[col]=pd.to_numeric(h[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
    for col in ['Close','Adj Close']:
        p[col]=pd.to_numeric(p[col],errors='coerce').where(lambda x:x>0)
    u=u.drop_duplicates('Ticker')
    h=h.dropna(subset=['fye','filed']); h=h[(h.filed>=h.fye)&h.ticker.isin(u.Ticker)]
    p=p.dropna(subset=['date']); p=p[p.ticker.isin(u.Ticker)].drop_duplicates(['ticker','date'],keep='last')
    if u.empty or h.empty or p.empty: raise ValueError('Saved database has no usable company, statement or price records.')
    return u,h,p

def prices_at(p,date):
    date=pd.Timestamp(date)
    return p.loc[(p.date<date)&(p.date>=date-pd.Timedelta(days=10))].sort_values('date').drop_duplicates('ticker',keep='last').set_index('ticker')

def snapshot(h,p,date):
    d=pd.Timestamp(date)
    known=h[h.filed<d].sort_values(['fye','filed']).drop_duplicates(['ticker','fye'],keep='last')
    s=known[known.fye>=d-pd.Timedelta(days=550)].drop_duplicates('ticker',keep='last').set_index('ticker').copy()
    s=s.join(prices_at(p,d)[['Close','Adj Close']],how='left')
    # Only consecutive annual fiscal periods are comparable.
    prior=known.merge(s[['fye']].rename(columns={'fye':'now'}),left_on='ticker',right_index=True)
    prior=prior[(prior.now-prior.fye).dt.days.between(330,400)].drop_duplicates('ticker',keep='last').set_index('ticker').reindex(s.index)
    earlier=known.merge(prior[['fye']].rename(columns={'fye':'now'}),left_on='ticker',right_index=True)
    earlier=earlier[(earlier.now-earlier.fye).dt.days.between(330,400)].drop_duplicates('ticker',keep='last').set_index('ticker').reindex(s.index)
    assets=s.total_assets; cap=s.Close*s.shares; ev=cap+s.total_debt-s.cash
    s['Market cap']=cap
    s['STA']=div(s.net_income-s.cfo,assets)
    s['SNOA']=div(assets-s.cash-(s.liabilities-s.total_debt),assets)
    s['Z']=1.2*div(s.current_assets-s.current_liab,assets)+1.4*div(s.retained,assets)+3.3*div(s.ebit,assets)+.6*div(cap,s.liabilities)+.999*div(s.sales,assets)
    s['GPA']=div(s.gross_profit,assets); s['CFOA']=div(s.cfo,assets)
    s['ROA']=div(s.net_income,assets); s['ROE']=div(s.net_income,s.equity)
    s['ROC']=div(s.ebit,assets-s.current_liab); s['Margin']=div(s.ebit,s.sales)
    s['Gross margin']=div(s.gross_profit,s.sales)
    s['BTM']=div(s.equity,cap); s['EY']=div(s.ebit,ev)
    s['CFY']=div(s.cfo,cap); s['FCFY']=div(s.cfo-s.capex.abs(),cap)
    s['P/E']=div(cap,s.net_income); s['P/B']=div(cap,s.equity)
    s['Asset growth']=div(assets,prior.total_assets)-1
    s['Margin growth']=s['Gross margin']-div(prior.gross_profit,prior.sales)
    s['ROA change']=s.ROA-div(prior.net_income,prior.total_assets)
    s['Debt ratio']=div(s.total_debt,assets); s['Current ratio']=div(s.current_assets,s.current_liab)
    s['Cash conversion']=div(s.cfo,s.net_income); s['Revenue growth']=div(s.sales,prior.sales)-1
    def test(a,b,op):
        return op(a,b).astype(float).where(a.notna() & (b.notna() if isinstance(b,pd.Series) else True))
    roa=div(s.net_income,prior.total_assets); proa=div(prior.net_income,earlier.total_assets)
    cfoa=div(s.cfo,prior.total_assets)
    checks=pd.DataFrame({
        'Positive ROA':test(roa,0,lambda a,b:a>b),
        'Positive cash flow':test(s.cfo,0,lambda a,b:a>b),
        'Improving ROA':test(roa,proa,lambda a,b:a>b),
        'Cash exceeds earnings':test(cfoa,roa,lambda a,b:a>b),
        'Lower long-term leverage':test(div(s.lt_debt,(assets+prior.total_assets)/2),div(prior.lt_debt,(prior.total_assets+earlier.total_assets)/2),lambda a,b:a<b),
        'Improving liquidity':test(s['Current ratio'],div(prior.current_assets,prior.current_liab),lambda a,b:a>b),
        'No new equity issued':test(s.equity_issued,0,lambda a,b:a==b),
        'Improving gross margin':test(s['Gross margin'],div(prior.gross_profit,prior.sales),lambda a,b:a>b),
        'Improving asset turnover':test(div(s.sales,prior.total_assets),div(prior.sales,earlier.total_assets),lambda a,b:a>b)
    },index=s.index)
    n=checks.notna().sum(axis=1)
    s['F-score']=checks.sum(axis=1,min_count=9)
    s['Quality checks']=checks.sum(axis=1,min_count=1)/n.where(n>=4)
    s['Checks available']=n
    # The old database lacks the inputs for these models; do not substitute scores.
    for m in ['M-score','PMAN','PFD','MS','MG','MaxMargin','Long-term profitability']:
        s[m]=np.nan
    return s.replace([np.inf,-np.inf],np.nan)

def rank_screen(s,rules,cut=0,pct=15,gate='STA',gate_high=False,thresholds=None,coverage=100,demean=False):
    rules={m:r for m,r in rules.items() if r[1]>0}
    if not rules: raise ValueError('Choose at least one ratio.')
    thresholds=thresholds or {}
    valid=s[list(rules)].notna().mean(axis=1)*100>=coverage
    if cut: valid &= s[gate].notna()
    for m,(high,value) in thresholds.items():
        valid &= s[m].notna() & (s[m]>=value if high else s[m]<=value)
    e=s.loc[valid].copy()
    stage=e.sort_values(gate,ascending=not gate_high,kind='stable').head(len(e)-int(np.ceil(len(e)*cut/100))).copy() if cut else e.copy()
    scores=[]
    for m,(high,w) in rules.items():
        x=stage[m]
        if demean and 'Industry' in stage:
            groups=stage.groupby('Industry',dropna=False)[m]
            x=x-groups.transform('mean').where(groups.transform('count')>=3,x.mean())
        stage[m+' adjusted']=x
        stage[m+' fit']=x.rank(pct=True,ascending=high)*100
        scores.append(stage[m+' fit'].fillna(0)*w)
    stage['Score']=sum(scores)/sum(w for _,w in rules.values())
    stage=stage.sort_index().sort_values('Score',ascending=False,kind='stable')
    stage['Rank']=np.arange(1,len(stage)+1)
    return e,stage,stage.head(int(np.ceil(len(stage)*pct/100))).copy()

def experiment(h,p,rules,cut,pct,short,dates,gate='STA',gate_high=False,thresholds=None,coverage=100,demean=False,cost=0,borrow=0,metadata=None,sectors=None):
    rows=[]; members=[]
    for a,b in zip(dates,dates[1:]):
        s=snapshot(h,p,a)
        if metadata is not None: s=s.join(metadata,how='left')
        if sectors and 'Sector' in s: s=s[s.Sector.isin(sectors)]
        # Entry price must exist at formation, not chosen using future performance.
        s=s[s['Adj Close'].notna()]
        e,stage,f=rank_screen(s,rules,cut,pct,gate,gate_high,thresholds,coverage,demean)
        ret=prices_at(p,b)['Adj Close'].div(s['Adj Close'])-1
        r=ret.reindex(f.index); bench=ret.reindex(e.index)
        gross=(-1 if short else 1)*r.mean() if len(r) and r.notna().all() else np.nan
        net=gross-2*cost/10000-(borrow/100*(b-a).days/365.25 if short else 0)
        rows.append({'Start':a,'End':b,'Strategy':net,'Universe':bench.mean() if len(bench) and bench.notna().all() else np.nan,'Eligible':len(e),'Selected':len(f),'Missing returns':int(r.isna().sum()),'Benchmark missing':int(bench.isna().sum())})
        members.append(f.assign(Period=a,Underlying_return=r).reset_index())
    return pd.DataFrame(rows),pd.concat(members,ignore_index=True) if members else pd.DataFrame()

def growth(returns,capital):
    # A simplified unlevered account stops at zero; missing periods remain unknown.
    out=[]; v=capital
    for r in returns:
        if pd.isna(r) or pd.isna(v): v=np.nan
        else: v=max(0,v*(1+r))
        out.append(v)
    return out
