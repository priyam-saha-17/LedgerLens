import json
import pytest
from ledgerlens.currency import resolve_currency,amount_minor,precision
from ledgerlens.international import canonical_label,financial_text
from ledgerlens.extraction import extract_structured,date_iso
from ledgerlens.classification import classify
from ledgerlens.aml import score

@pytest.mark.parametrize('raw,code',[('د.إ.','AED'),('درهم إماراتي','AED'),('US$','USD'),('USD','USD'),('₹','INR'),('€','EUR'),('AED','AED')])
def test_currency_codes_and_unambiguous_symbols(raw,code):assert resolve_currency(raw)==code

def test_ambiguous_dollar_needs_confirmation():
    with pytest.raises(ValueError):resolve_currency('$')
    assert resolve_currency('$','USD')=='USD'
    with pytest.raises(ValueError):resolve_currency('AED','USD')
    with pytest.raises(ValueError):resolve_currency('$','AED')

@pytest.mark.parametrize('raw,code,expected',[('د.إ. ١٬٢٣٤٫٥٦','AED',123456),('USD 1,234.56','USD',123456),('١٢٣٤٫٥٦','AED',123456),('1.234,56 €','EUR',123456),('1,23,456.78','INR',12345678),('(USD 50.25)','USD',-5025),('JPY 1234','JPY',1234),('KWD 1.234','KWD',1234)])
def test_source_currency_minor_units(raw,code,expected):assert amount_minor(raw,code)==expected

def test_currency_mismatch_and_fraction_errors():
    with pytest.raises(ValueError):amount_minor('USD 10.00','AED')
    with pytest.raises(ValueError):amount_minor('10.001','USD')

@pytest.mark.parametrize('text,key',[('التاريخ','date'),('الوصف','description'),('المدين','debit'),('الدائن','credit'),('الرصيد','balance'),('اسم صاحب الحساب','holder'),('الرصيد الافتتاحي','opening_balance')])
def test_arabic_headers_in_both_pdf_reading_orders(text,key):
    assert canonical_label(text)==key
    assert canonical_label(text[::-1])==key

def test_arabic_digits_dates_and_multilingual_concepts():
    assert date_iso('٠٣/٠٢/٢٠٢٤')=='2024-02-03'
    assert date_iso('٠٣/٠٢/٢٠٢٤','MDY')=='2024-03-02'
    assert 'salary' in financial_text('راتب شهري من الشركة')
    assert 'loan repayment' in financial_text('سداد قرض')

def test_arabic_aed_structured_pipeline(tmp_path):
    path=tmp_path/'arabic.json'
    account={'holder':'عميل تجريبي','account_number':'DEMO-AED','bank_name':'بنك تجريبي','currency':'د.إ.','country':'UAE','language':'ar','period_start':'2024-01-01','period_end':'2024-01-31','opening_balance':'١٬٠٠٠٫٠٠','closing_balance':'٥٬٥٠٠٫٠٠'}
    rows=[{'التاريخ':'٠١/٠١/٢٠٢٤','الوصف':'راتب شهري','مدين':'','دائن':'٥٬٠٠٠٫٠٠','الرصيد':'٦٬٠٠٠٫٠٠'},
          {'التاريخ':'٠٢/٠١/٢٠٢٤','الوصف':'إيجار شهري','مدين':'٥٠٠٫٠٠','دائن':'','الرصيد':'٥٬٥٠٠٫٠٠'}]
    path.write_text(json.dumps({'account':account,'transactions':rows},ensure_ascii=False))
    d=extract_structured(path,{})
    assert d['account']['currency']=='AED' and d['reconciliation']['status']=='passed'
    assert len(d['transactions'])==2 and d['transactions'][0]['credit_paise']==500000
    classify(d['transactions'],currency='AED',language='ar')
    assert d['transactions'][0]['category']=='salary'
    scores=score(d['transactions'],d['account'])
    assert scores[0]['input_evidence']['currency_code']=='AED'
    assert scores[0]['input_evidence']['receiver_country']=='UAE'
    assert scores[0]['input_evidence']['sender_country']=='__unknown__'

def test_usd_inference_is_supported_and_does_not_infer_country():
    tx={'id':'usd','date':'2024-01-01','description':'Credit card purchase','debit_paise':12345,'credit_paise':0}
    result=score([tx],{'currency':'USD','minor_unit':2,'schema_version':2})[0]
    assert result['input_evidence']['currency_code']=='USD'
    assert result['input_evidence']['sender_country']=='__unknown__'

def test_usd_symbol_confirmation_through_upload(tmp_path,monkeypatch):
    from ledgerlens import store
    from fastapi.testclient import TestClient
    from ledgerlens.api import app
    monkeypatch.setattr(store,'DB_PATH',str(tmp_path/'usd.db'));store.init()
    client=TestClient(app)
    payload={'account':{'holder':'Demo','account_number':'USD-DEMO','currency':'$',
        'period_start':'2024-01-01','period_end':'2024-01-31','opening_balance':'$100.00','closing_balance':'$125.50'},
        'transactions':[{'date':'2024-01-01','description':'Refund','debit':'','credit':'$25.50','balance':'$125.50'}]}
    files={'file':('usd.json',json.dumps(payload).encode(),'application/json')}
    assert client.post('/api/statements',files=files).status_code==422
    response=client.post('/api/statements',files=files,data={'currency':'USD'})
    assert response.status_code==200,response.text
    d=response.json()['statement']
    assert d['account']['currency']=='USD' and d['reconciliation']['status']=='passed'
    assert d['transactions'][0]['credit_paise']==2550
    assert d['aml_status']['scored_transactions']==1

def test_arabic_digital_and_scanned_uploads(tmp_path,monkeypatch):
    import shutil
    from pathlib import Path
    from ledgerlens.ocr import TESSDATA
    if not shutil.which('tesseract') or not (TESSDATA/'ara.traineddata').exists():
        pytest.skip('Local Tesseract and Arabic language pack required')
    from scripts.make_international_fixtures import create
    from ledgerlens import store
    monkeypatch.setattr(store,'DB_PATH',str(tmp_path/'incidents.db'));store.init()
    from fastapi.testclient import TestClient
    from ledgerlens.api import app
    client=TestClient(app)
    for kind,path in create(tmp_path/'fixtures').items():
        response=client.post('/api/statements',files={'file':(path.name,path.read_bytes(),'application/pdf')})
        assert response.status_code==200,response.text
        d=response.json()['statement']
        assert d['reconciliation']['status']=='passed',(kind,d['pages'])
        assert d['account']['holder']=='عميل تجريبي'
        assert d['account']['currency']=='AED'
        assert [t['description'] for t in d['transactions']]==['راتب شهري','إيجار شهري']
        assert d['transactions'][0]['category']=='salary'
        assert d['aml_status']['scored_transactions']==2
        assert d['analysis']['months'][0]['credits_paise']==500000
