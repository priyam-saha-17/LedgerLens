"""Strict multilingual extraction with exact source-currency minor units.
Legacy *_paise field names remain API-compatible. Never infer direction from balances.
"""
from __future__ import annotations
import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
import pdfplumber
from ledgerlens.currency import amount_minor,resolve_currency,precision
from ledgerlens.international import unicode_text,canonical_label,script_language,LABELS,label_text

MONEY = re.compile(r'^-?(?:\d{1,3}(?:,\d{2,3})*|\d+)\.\d{2}$')

def paise(value, blank=False):
    if value is None or str(value).strip() in ('', '-'):
        if blank: return 0
        raise ValueError('Required monetary value is missing')
    s = str(value).replace('Rs.', '').replace('₹', '').strip()
    if not MONEY.fullmatch(s): raise ValueError(f'Ambiguous monetary value: {value!r}; use two decimal places')
    return int(Decimal(s.replace(',', '')) * 100)

def date_iso(s,order='DMY'):
    s=unicode_text(s)
    for ar,en in [('يناير','Jan'),('فبراير','Feb'),('مارس','Mar'),('أبريل','Apr'),('ابريل','Apr'),('مايو','May'),('يونيو','Jun'),('يوليو','Jul'),('أغسطس','Aug'),('اغسطس','Aug'),('سبتمبر','Sep'),('أكتوبر','Oct'),('اكتوبر','Oct'),('نوفمبر','Nov'),('ديسمبر','Dec')]:s=s.replace(ar,en)
    numeric=('%m-%d-%Y','%m/%d/%Y') if order=='MDY' else ('%d-%m-%Y','%d/%m/%Y')
    for fmt in ('%Y-%m-%d','%Y/%m/%d',*numeric,'%d.%m.%Y','%d %b %Y','%d %B %Y'):
        try: return datetime.strptime(s.strip(), fmt).date().isoformat()
        except ValueError: pass
    raise ValueError(f'Unrecognised date: {s}')

def clean(s): return ' '.join((s or '').split())

def reconcile(statement):
    txs = statement['transactions']
    previous = statement['account'].get('opening_balance_paise')
    errors = []
    for tx in txs:
        if previous is not None:
            expected = previous + tx['credit_paise'] - tx['debit_paise']
            difference = tx['balance_paise'] - expected
            if difference:
                errors.append({'transaction_id': tx['id'], 'page': tx['page'], 'date': tx['date'],
                    'expected_paise': expected, 'observed_paise': tx['balance_paise'], 'difference_paise': difference})
        previous = tx['balance_paise']
    credits = sum(t['credit_paise'] for t in txs)
    debits = sum(t['debit_paise'] for t in txs)
    opening = statement['account'].get('opening_balance_paise')
    closing = statement['account'].get('closing_balance_paise')
    computed = opening + credits - debits if opening is not None else None
    discrepancy = closing - computed if closing is not None and computed is not None else None
    failed_pages = [p for p in statement['pages'] if p['status'] != 'processed']
    incomplete_metadata=any(statement['account'].get(k) in (None,'') for k in ('holder','account_number','currency','period_start','period_end','opening_balance_paise','closing_balance_paise'))
    statement['reconciliation'] = {
        'total_credits_paise': credits, 'total_debits_paise': debits,
        'computed_closing_paise': computed, 'reported_closing_paise': closing,
        'closing_discrepancy_paise': discrepancy,
        'last_row_matches_closing': previous == closing if previous is not None and closing is not None else None,
        'row_errors': errors,
        'status': 'incomplete' if failed_pages or incomplete_metadata else ('passed' if not errors and discrepancy == 0 and previous == closing else 'discrepancy'),
    }
    return statement

def _logical_arabic(value):
    return re.sub(r'[\u0621-\u064a\ufb50-\ufdff\ufe70-\ufefc]+(?:[ \t]+[\u0621-\u064a\ufb50-\ufdff\ufe70-\ufefc]+)*',lambda m:m[0][::-1],unicode_text(value))

def _digital_tables(page):
    result=[]
    for table in page.find_tables():
        raw=table.extract()
        # Some PDFs store Arabic glyphs in visual order. Establish direction from
        # known labels, then restore Arabic text runs while preserving number order.
        aliases={label_text(a) for values in LABELS.values() for a in values if script_language(a)=='ar'}
        reversed_order=any(label_text(cell) not in aliases and label_text(cell)[::-1] in aliases for row in raw for cell in row if cell)
        def logical(value):
            if not value or not reversed_order:return value
            return _logical_arabic(value)
        result.append({'cells':[[logical(c) for c in row] for row in raw],'source_cells':raw,'visual_order_arabic':reversed_order,'row_boxes':[list(r.bbox) for r in table.rows]})
    return result

def _metadata(tables,custom=None):
    result={}
    for table in tables:
        for row in table['cells']:
            if len(row)!=2:continue
            for i in (0,1):
                key=(custom or {}).get(clean(row[i]),canonical_label(row[i]))
                if key and key in ('holder','account_number','currency','period','opening_balance','closing_balance','country'):
                    result[key]=clean(row[1-i]);break
    return result

def _account(text,tables,options,warnings):
    values=_metadata(tables,options.get('column_map'));account={key:values.get(key) for key in ('holder','account_number','country')}
    account['bank_name']=text.splitlines()[0] if text else options.get('bank_name')
    if account['bank_name'] and any(t.get('visual_order_arabic') for t in tables):account['bank_name']=_logical_arabic(account['bank_name'])
    printed=values.get('currency')
    if not printed:
        # Search document text only for explicit ISO codes or unambiguous symbols.
        from ledgerlens.currency import currency_codes
        found=currency_codes(text)
        printed=next(iter(found)) if len(found)==1 else None
    account['currency']=resolve_currency(printed,options.get('currency'))
    account['minor_unit']=precision(account['currency']);account['currency_source']='user_confirmed' if options.get('currency') else 'document'
    account['currency_raw']=printed;account['schema_version']=2
    account['language']=options.get('language') if options.get('language') not in (None,'auto') else script_language(text)
    account['ocr_languages']=options.get('ocr_languages','ara+eng')
    account['number_locale']=options.get('number_locale','auto')
    account['date_order']=options.get('date_order','DMY')
    for key in ('holder','account_number','country','bank_name','period_start','period_end'):
        if not account.get(key) and options.get(key):account[key]=options[key]
    for key,label in [('opening_balance_paise','opening_balance'),('closing_balance_paise','closing_balance')]:
        try:
            account[key]=amount_minor(values.get(label),account['currency'],number_locale=account['number_locale']) if values.get(label) else options.get(key)
        except ValueError as e:warnings.append(str(e))
    period=unicode_text(values.get('period',''))
    dates=re.findall(r'\d{4}[/-]\d{2}[/-]\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{1,2}\s+[A-Za-z\u0600-\u06ff]+\s+\d{4}',period)
    if len(dates)>=2:account.update(period_start=date_iso(dates[0],account['date_order']),period_end=date_iso(dates[-1],account['date_order']))
    return account

def _row_transaction(row,columns,account):
    def cell(key):return row[columns[key]] if key in columns and columns[key]<len(row) else ''
    date_raw=unicode_text(cell('date') or cell('value_date'))
    match=re.search(r'\d{4}[/-]\d{2}[/-]\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{1,2}\s+[A-Za-z]+\s+\d{4}',date_raw)
    if not match:raise ValueError('Missing or unrecognised transaction date')
    description=clean(cell('description'));currency=account['currency']
    def money(key,blank=False):return amount_minor(cell(key),currency,blank,account.get('number_locale','auto'))
    if 'direction' in columns and 'amount' in columns:
        direction=unicode_text(cell('direction')).strip().upper();semantic=canonical_label(direction)
        if direction=='DR' or semantic=='debit':debit,credit=money('amount'),0
        elif direction=='CR' or semantic=='credit':debit,credit=0,money('amount')
        else:raise ValueError('Missing or invalid debit/credit direction')
    else:debit,credit=money('debit',True),money('credit',True)
    balance=money('balance')
    if not description or debit<0 or credit<0 or (debit>0)==(credit>0):raise ValueError('Row must have description and exactly one positive debit or credit')
    return {'date':date_iso(match[0],account.get('date_order','DMY')),'timestamp_raw':clean(cell('date')),'description':description,'debit_paise':debit,'credit_paise':credit,'balance_paise':balance,
        'debit_minor':debit,'credit_minor':credit,'balance_minor':balance,'currency':currency,'reference':clean(cell('reference'))}

def extract_pdf(path,options=None):
    path=Path(path);options=options or {};digest=hashlib.sha256(path.read_bytes()).hexdigest()
    result={'id':digest,'filename':path.name,'account':{},'pages':[],'transactions':[],'warnings':[]}
    with pdfplumber.open(path) as pdf:
        for number,page in enumerate(pdf.pages,1):
            page=page.filter(lambda o:o.get('object_type')!='char' or abs(o.get('matrix',[1,0])[1])<1e-8)
            text=page.extract_text() or '';method='digital_table';evidence=None
            tables=_digital_tables(page)
            status={'page':number,'status':'processed','method':method,'rows':0,'errors':[]}
            if not text.strip():
                try:
                    from ledgerlens.ocr import page_tables
                    tables,evidence=page_tables(path,number,options.get('ocr_languages','ara+eng'))
                    text='\n'.join(item['text'] for item in evidence);method='local_multilingual_ocr'
                    status.update(method=method,ocr_evidence=evidence)
                except Exception as e:
                    status.update(status='unreadable',errors=[f'Local OCR failed: {type(e).__name__}: {e}'])
            if number==1:
                result['account']=_account(text,tables,options,result['warnings'])
                if evidence is not None:result['account']['bank_name']=options.get('bank_name')
            matched=False
            for table in tables:
                cells=table['cells']
                if not cells:continue
                columns={}
                for idx,header in enumerate(cells[0]):
                    key=options.get('column_map',{}).get(clean(header),canonical_label(header))
                    if key:columns[key]=idx
                if not ('description' in columns and 'balance' in columns and ('date' in columns or 'value_date' in columns)):continue
                matched=True
                for rowno,row in enumerate(cells[1:],1):
                    try:
                        if table.get('confidence'):
                            for key in ('date','value_date','debit','credit','amount','balance'):
                                if key in columns:
                                    confidence=table['confidence'][rowno][columns[key]]
                                    if row[columns[key]] and confidence<85:raise ValueError(f'OCR confidence too low for {key}: {confidence:.1f}; review source')
                        tx=_row_transaction(row,columns,result['account'])
                        txid=hashlib.sha256(f'{digest}:{number}:{rowno}'.encode()).hexdigest()[:24]
                        tx.update(id=txid,statement_id=digest,page=number,row=rowno,bbox=table['row_boxes'][rowno],raw_cells=table.get('source_cells',cells)[rowno],extraction_method=method)
                        if table.get('confidence'):tx['ocr_cell_confidence']=table['confidence'][rowno]
                        result['transactions'].append(tx);status['rows']+=1
                    except (ValueError,IndexError,TypeError,InvalidOperation) as e:status['errors'].append({'row':rowno,'error':str(e),'raw_cells':row})
            if not matched and status['status']=='processed':status.update(status='unsupported',errors=['No supported transaction table found; page requires review.'])
            elif status['errors'] and status['status']=='processed':status['status']='partial'
            result['pages'].append(status)
    for key in ('holder','account_number','currency','period_start','period_end','opening_balance_paise','closing_balance_paise'):
        if result['account'].get(key) is None:result['warnings'].append(f'Missing account metadata: {key}')
    return reconcile(result)

def extract_structured(path,account):
    import pandas as pd
    path=Path(path);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix.lower()=='.json':
        obj=json.loads(path.read_text());rows=obj['transactions'] if isinstance(obj,dict) else obj
        if isinstance(obj,dict):
            original=obj.get('account',{})
            if original.get('currency') and account.get('currency'):resolve_currency(original['currency'],account['currency'])
            account={**original,**account}
    else:
        df=pd.read_excel(path,dtype=str,keep_default_na=False) if path.suffix.lower()=='.xlsx' else pd.read_csv(path,dtype=str,keep_default_na=False)
        df.rename(columns={col:account.get('column_map',{}).get(col,canonical_label(col) or col) for col in df.columns},inplace=True);rows=df.to_dict('records')
    account=dict(account);account['currency']=resolve_currency(account.get('currency'))
    account['minor_unit']=precision(account['currency']);account.setdefault('number_locale','auto');account['schema_version']=2
    for name in ('opening_balance','closing_balance'):
        if name in account:account[name+'_paise']=amount_minor(account[name],account['currency'],number_locale=account['number_locale'])
    result={'id':digest,'filename':path.name,'account':account,'pages':[],'transactions':[],'warnings':[]}
    status={'page':None,'status':'processed','method':'structured','rows':0,'errors':[]}
    for idx,r in enumerate(rows,1):
        r={account.get('column_map',{}).get(k,canonical_label(k) or k):v for k,v in r.items()}
        try:
            row_currency=resolve_currency(r.get('currency',account['currency']))
            if row_currency!=account['currency']:raise ValueError('Mixed row/account currencies cannot be reconciled without explicit source-currency balances')
            keys=list(r);tx=_row_transaction([r[k] for k in keys],{k:i for i,k in enumerate(keys)},account)
            tx.update(id=f'{digest[:16]}-{idx}',statement_id=digest,page=None,row=idx,raw_cells=r,extraction_method='structured')
            result['transactions'].append(tx);status['rows']+=1
        except (ValueError,KeyError,InvalidOperation) as e:status['errors'].append({'row':idx,'error':str(e),'raw_cells':r})
    if status['errors']:status['status']='partial'
    result['pages']=[status]
    for key in ('holder','account_number','currency','period_start','period_end','opening_balance_paise','closing_balance_paise'):
        if account.get(key) is None:result['warnings'].append(f'Missing account metadata: {key}')
    return reconcile(result)
