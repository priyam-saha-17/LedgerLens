"""Compare extracted numeric/date fields with public annotations; no model claims."""
import json
from decimal import Decimal
from pathlib import Path
from ledgerlens.extraction import extract_pdf,date_iso

def amount(v):return int(Decimal(str(v))*100) if v is not None else 0

results={}
for n in (1,2):
    truth=json.loads(Path(f'data/samples/digital_type{n}_ground_truth.json').read_text())
    extracted=extract_pdf(f'data/samples/digital_type{n}_00001.pdf')
    ground=truth['transactions'];actual=extracted['transactions']
    expected=[]
    for i,t in enumerate(ground):
        if n==1:
            expected.append({'date':t['date'][:10],'debit_paise':amount(t['debit']),'credit_paise':amount(t['credit']),'balance_paise':amount(t['balance'])})
        else:
            expected.append({'reference':t['transaction_id'],'date':date_iso(t['date']),'debit_paise':amount(t['transaction_amount']) if t['cr_dr']=='DR' else 0,'credit_paise':amount(t['transaction_amount']) if t['cr_dr']=='CR' else 0,'balance_paise':amount(t['available_balance'])})
    comparisons=[]
    aligned=[(a,next(e for e in expected if e['reference']==a['reference'])) for a in actual] if n==2 else list(zip(actual,expected))
    for idx,(a,b) in enumerate(aligned):
        for key in ('date','debit_paise','credit_paise','balance_paise'):
            comparisons.append({'row':idx+1,'field':key,'matches':a[key]==b[key],'actual':a[key],'expected':b[key]})
    results[f'type{n}']={'source_annotation_rows':len(ground),'accepted_rows':len(actual),'expected_rows_with_amount':len(expected),
        'row_count_matches':len(actual)==len(expected),'accepted_row_coverage':len(actual)/len(ground),'compared_fields':len(comparisons),'exact_field_matches':sum(c['matches'] for c in comparisons),
        'exact_field_match_rate':sum(c['matches'] for c in comparisons)/len(comparisons),'mismatches':[c for c in comparisons if not c['matches']],
        'unaccepted_source_rows':[t for t in ground if n==2 and t['transaction_id'] not in {a['reference'] for a in actual}],
        'note':'Comparison covers date/debit/credit/balance on accepted rows of two synthetic digital samples. Type 2 aligns by transaction reference, not row position. Blank-amount source rows remain explicit extraction errors even if JSON annotations encode zero. Not an OCR or general-layout benchmark.'}
Path('reports/extraction-metrics.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
