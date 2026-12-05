"""Extract annual US-GAAP facts from original annual filing accessions."""
import json, zipfile, argparse, os
from pathlib import Path
import pandas as pd
import numpy as np
import requests
TAGS={
'sales':['RevenueFromContractWithCustomerExcludingAssessedTax','Revenues','SalesRevenueNet'], 'net_income':['NetIncomeLoss','ProfitLoss'], 'gross_profit':['GrossProfit'], 'cogs':['CostOfRevenue','CostOfGoodsAndServicesSold'], 'ebit':['OperatingIncomeLoss'], 'sga':['SellingGeneralAndAdministrativeExpense'], 'total_assets':['Assets'], 'current_assets':['AssetsCurrent'], 'current_liab':['LiabilitiesCurrent'], 'liabilities':['Liabilities'], 'equity':['StockholdersEquity'], 'retained':['RetainedEarningsAccumulatedDeficit'], 'receivables':['AccountsReceivableNetCurrent'], 'ppe':['PropertyPlantAndEquipmentNet'], 'lt_debt':['LongTermDebtNoncurrent','LongTermDebtAndFinanceLeaseObligationsNoncurrent'], 'total_debt':['LongTermDebtAndFinanceLeaseObligations','LongTermDebt'], 'cash':['CashAndCashEquivalentsAtCarryingValue'], 'shares':['CommonStockSharesOutstanding'], 'cfo':['NetCashProvidedByUsedInOperatingActivities'], 'capex':['PaymentsToAcquirePropertyPlantAndEquipment'], 'dep_cf':['DepreciationDepletionAndAmortization','DepreciationDepletionAndAmortizationPropertyPlantAndEquipment']}
STOCK={'total_assets','current_assets','current_liab','liabilities','equity','retained','receivables','ppe','lt_debt','total_debt','cash','shares'}
def extract(obj):
    facts=obj.get('facts',{}).get('us-gaap',{}); rows={}
    for field,tags in TAGS.items():
        for tag in tags:
            for f in facts.get(tag,{}).get('units',{}).get('shares' if field=='shares' else 'USD',[]):
                if f.get('form') not in ('10-K','20-F','40-F') or not all(f.get(k) for k in ('end','filed','accn')): continue
                end=pd.Timestamp(f['end']); filed=pd.Timestamp(f['filed'])
                if end.year<2009 or not 0<=(filed-end).days<=200: continue
                if field in STOCK:
                    if f.get('start'): continue
                elif not f.get('start') or not 330<=(end-pd.Timestamp(f['start'])).days<=400: continue
                key=(f['end'],f['filed'],f['accn']); r=rows.setdefault(key,{'CIK':int(obj['cik']),'fye':key[0],'filed':key[1],'accession':key[2]})
                r.setdefault(field,float(f['val'])/1e6)
    return [r for r in rows.values() if 'total_assets' in r or 'sales' in r]
def build(archive,out):
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith('.json'):
                try: rows.extend(extract(json.loads(z.read(name))))
                except (ValueError,KeyError,TypeError): continue
    d=pd.DataFrame(rows); d.to_parquet(out,index=False); print(f'{len(d):,} annual filing observations saved')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--archive',default='companyfacts.zip'); p.add_argument('--output',default='historical.parquet'); p.add_argument('--download',action='store_true'); p.add_argument('--contact',default=os.getenv('SEC_CONTACT','')); a=p.parse_args()
    if a.download:
        if not a.contact: p.error('Provide --contact with your organization and contact email for SEC requests')
        with requests.get('https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip',headers={'User-Agent':a.contact},stream=True,timeout=120) as r:
            r.raise_for_status()
            with open(a.archive,'wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
    build(a.archive,a.output)
