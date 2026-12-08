"""Explainable financial indicators; all arithmetic is integer paise."""
import re
from collections import defaultdict
from datetime import date
from statistics import median
from ledgerlens.international import financial_text,unicode_text
from ledgerlens.currency import amount_minor

INCOME = {'salary','business_receipts'}
EXCLUSIONS = {'internal_transfers','refunds_reversals','loan_disbursements','other'}

def refs(t): return set(re.findall(r'\d{10,16}',unicode_text(t['description'])))

def annotate_pairs(txs):
    for t in txs: t.pop('paired_transaction_id',None)
    for t in txs:
        if t['category'] != 'refunds_reversals': continue
        candidates = [o for o in txs if o['id']!=t['id'] and not o.get('paired_transaction_id')
            and o['credit_paise']-o['debit_paise'] == -(t['credit_paise']-t['debit_paise'])
            and refs(t) & refs(o) and 0 <= (date.fromisoformat(t['date'])-date.fromisoformat(o['date'])).days <= 45]
        if len(candidates)==1:
            o=candidates[0]; t['paired_transaction_id']=o['id']; o['paired_transaction_id']=t['id']

def monthly_analysis(txs, account, reconciliation):
    annotate_pairs(txs)
    months=defaultdict(list)
    for t in txs: months[t['date'][:7]].append(t)
    recurring=defaultdict(list)
    for t in txs:
        if t['debit_paise'] and t['category'] in ('loan_instalments','common_expenses'):
            key=re.sub(r'\d+','',financial_text(t['description']).upper())
            key=re.sub(r'\b(NEFT|IMPS|UPI|DR|CR|NACH|ACH|ECS)\b|[^\w ]',' ',key)
            key=' '.join(key.split())
            if key: recurring[key].append(t)
    recurring_ids=set()
    for group in recurring.values():
        if len({t['date'][:7] for t in group})>=2:
            amounts=[t['debit_paise'] for t in group]; m=median(amounts)
            known_bill=any(re.search(r'\b(RENT|UTILITY|UTILITIES|SUBSCRIPTION|EMI)\b',financial_text(t['description']).upper()) for t in group)
            if known_bill or all(abs(a-m)<=m*.2 for a in amounts): recurring_ids.update(t['id'] for t in group)
    results=[]
    for month, rows in sorted(months.items()):
        included=[]; excluded=[]; obligations=[]
        for t in rows:
            if t['credit_paise']:
                reason=None
                if t.get('paired_transaction_id'): reason='Paired refund/reversal; excluded from estimated income'
                elif t['category'] not in INCOME: reason=f'{t["category"]} is not qualifying income'
                elif t.get('needs_review') and not t.get('corrected'): reason='Uncertain classification; review before income inclusion'
                (excluded if reason else included).append({'transaction_id':t['id'],'amount_paise':t['credit_paise'],'reason':reason or f'{t["category"]} credit'})
            if t['debit_paise'] and not t.get('paired_transaction_id') and (t['category']=='loan_instalments' or t['id'] in recurring_ids): obligations.append(t['id'])
        credits=sum(t['credit_paise'] for t in rows); debits=sum(t['debit_paise'] for t in rows)
        results.append({'month':month,'credits_paise':credits,'debits_paise':debits,'net_cash_flow_paise':credits-debits,
            'estimated_income_paise':sum(i['amount_paise'] for i in included),
            'recurring_obligations_paise':sum(t['debit_paise'] for t in rows if t['id'] in obligations),
            'minimum_observed_balance_paise':min(t['balance_paise'] for t in rows),'last_observed_balance_paise':rows[-1]['balance_paise'],
            'income_included':included,'income_excluded':excluded,'obligation_transaction_ids':obligations,
            'credit_transaction_ids':[t['id'] for t in rows if t['credit_paise']],
            'debit_transaction_ids':[t['id'] for t in rows if t['debit_paise']],
            'balance_transaction_ids':[t['id'] for t in rows], 'transaction_count':len(rows)})
    observed=set(months); missing=[]
    if account.get('period_start') and account.get('period_end'):
        start=date.fromisoformat(account['period_start']).replace(day=1); end=date.fromisoformat(account['period_end']).replace(day=1)
        while start<=end:
            if start.strftime('%Y-%m') not in observed: missing.append(start.strftime('%Y-%m'))
            start=date(start.year+(start.month==12),start.month%12+1,1)
    return {'months':results,'months_without_transactions':missing,
        'status':'provisional' if reconciliation['status']!='passed' else 'calculated',
        'notes':['Estimated income includes reviewed/high-confidence salary and business credits; excludes internal transfers, loans, refunds and uncertain credits.',
            'No-transaction months are coverage warnings, not zero income. Period endpoints do not prove daily completeness.',
            'Balances are observed transaction balances, not daily average balances. Obligations include labelled EMIs, repeated named bills, and similar recurring outflows over at least two months.'],
        'totals':{'credits_paise':sum(t['credit_paise'] for t in txs),'debits_paise':sum(t['debit_paise'] for t in txs),
            'net_cash_flow_paise':sum(t['credit_paise']-t['debit_paise'] for t in txs),
            'estimated_income_paise':sum(m['estimated_income_paise'] for m in results),
            'recurring_obligations_paise':sum(m['recurring_obligations_paise'] for m in results)}}

def risk_signals(txs, reconciliation, low_balance_paise=500000,account=None):
    currency=(account or {}).get('currency','INR')
    configured=(account or {}).get('risk_thresholds',{})
    low=amount_minor(configured['low_balance'],currency) if 'low_balance' in configured else (low_balance_paise if currency=='INR' else 0)
    large=amount_minor(configured['large_cash_credit'],currency) if 'large_cash_credit' in configured else (10000000 if currency=='INR' else None)
    signals=[]
    for t in txs:
        desc=financial_text(t['description']).upper()
        if large is not None and t['credit_paise']>=large and 'CASH' in desc:
            signals.append({'transaction_id':t['id'],'type':'large_cash_credit','severity':'medium','reason':f'Cash credit exceeds the configured {currency} source-currency threshold; source-of-funds review, not a fraud determination.'})
        if any(w in desc for w in ('INSUFFICIENT FUNDS','BOUNCE','RETURNED','REJECT')):
            signals.append({'transaction_id':t['id'],'type':'returned_payment','severity':'medium','reason':'Returned/failed payment wording in source narration; financial-stress review.'})
    if any(t['balance_paise']<low for t in txs):
        signals.append({'transaction_id':None,'type':'low_observed_balance','severity':'low','reason':f'At least one {currency} observed balance is below the configured threshold'+(' (zero for an unconfigured non-INR account).' if currency!='INR' and 'low_balance' not in configured else '.')})
    if reconciliation['status']!='passed':
        signals.append({'transaction_id':None,'type':'reconciliation','severity':'high','reason':'Statement does not fully reconcile or contains unprocessed content; verify source before relying on financial indicators.'})
    return signals
