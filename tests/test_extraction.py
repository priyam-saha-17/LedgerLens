import json
from pathlib import Path
import pytest
from ledgerlens.extraction import paise,extract_pdf,extract_structured

@pytest.mark.parametrize('text,expected',[('Rs. 59,131.72',5913172),('1,23,456.78',12345678),('-3,919.51',-391951)])
def test_decimal_money(text,expected): assert paise(text)==expected

@pytest.mark.parametrize('text',['1O0.00','100.001','1,000','',None])
def test_ambiguous_money_is_not_silently_accepted(text):
    with pytest.raises(ValueError): paise(text)

def test_type1_keeps_source_discrepancies():
    d=extract_pdf('data/samples/digital_type1_00001.pdf')
    assert len(d['pages'])==6 and len(d['transactions'])==162
    assert all(p['status']=='processed' for p in d['pages'])
    assert d['account']['opening_balance_paise']==5913172
    assert d['transactions'][0]['credit_paise']==608663
    assert d['transactions'][0]['debit_paise']==0
    assert len(d['reconciliation']['row_errors'])==20
    assert d['reconciliation']['closing_discrepancy_paise']==2798773
    assert all(t['page'] and len(t['bbox'])==4 and t['raw_cells'] for t in d['transactions'])

def test_type2_missing_amount_is_explicit():
    d=extract_pdf('data/samples/digital_type2_00001.pdf')
    assert len(d['transactions'])==160
    assert d['pages'][2]['status']=='partial'
    error=d['pages'][2]['errors'][0]
    assert error['raw_cells'][0]=='64' and 'missing' in error['error'].lower()
    assert d['reconciliation']['status']=='incomplete'

def test_structured_bad_row_is_retained_as_error(tmp_path):
    p=tmp_path/'input.csv'
    p.write_text('date,description,debit,credit,balance\n2024-01-01,Salary,,100.00,200.00\n2024-01-02,Unknown,1O0.00,,100.00\n')
    d=extract_structured(p,{'currency':'INR','opening_balance_paise':10000,'closing_balance_paise':10000})
    assert len(d['transactions'])==1 and d['pages'][0]['errors'][0]['row']==2
    assert d['reconciliation']['status']=='incomplete'
