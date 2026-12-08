import json
import pytest
from fastapi.testclient import TestClient
from ledgerlens import store
from ledgerlens.api import app

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'DB_PATH',str(tmp_path/'test.db'));store.init()
    return TestClient(app)

def upload(client):
    with open('data/samples/digital_type1_00001.pdf','rb') as f:
        r=client.post('/api/statements',files={'file':('statement.pdf',f,'application/pdf')})
    assert r.status_code==200,r.text
    return r.json()['statement']

def test_upload_deduplication_and_persisted_corrections(client):
    d=upload(client);sid=d['id'];original=d['transactions'][0]['original_category'];tid=d['transactions'][0]['id']
    assert d['aml_status']['status']=='scored'
    assert d['aml_status']['scored_transactions']==len(d['transactions'])
    assert all('aml' in t for t in d['transactions'])
    first=client.post(f'/api/statements/{sid}/transactions/{tid}/corrections',json={'category':'salary','reason':'Analyst confirmed employer payment'})
    assert first.status_code==200
    before=first.json()['analysis']['totals']['estimated_income_paise']
    second=client.post(f'/api/statements/{sid}/transactions/{tid}/corrections',json={'category':'internal_transfers','reason':'Confirmed own-account transfer'})
    assert second.status_code==200
    after=second.json()
    assert after['analysis']['totals']['estimated_income_paise']==before-d['transactions'][0]['credit_paise']
    assert after['transactions'][0]['original_category']==original
    assert len(after['corrections'])==2
    assert upload(client)['id']==sid
    assert len(client.get('/api/statements').json())==1
    incidents_before=client.get('/api/incidents').json()
    flagged={t['id'] for t in d['transactions'] if t['aml']['flagged']}
    assert {i['transaction_id'] for i in incidents_before if i['signal_type']=='potential_aml_risk'}==flagged
    rescore=client.post(f'/api/statements/{sid}/aml-score')
    assert rescore.status_code==200 and rescore.json()['aml_status']['status']=='scored'
    assert len(client.get('/api/incidents').json())==len(incidents_before)

def test_resolve_before_close_and_record_audit(client):
    d=upload(client);inc=client.get('/api/incidents').json()[0]
    r=client.post(f'/api/incidents/{inc["id"]}/transition',json={'status':'closed','note':'Should be rejected'})
    assert r.status_code==422
    for status in ['investigating','resolved','closed']:
        r=client.post(f'/api/incidents/{inc["id"]}/transition',json={'status':status,'note':'Source reviewed by test analyst'})
        assert r.status_code==200
    row=next(i for i in client.get('/api/incidents').json() if i['id']==inc['id'])
    assert row['status']=='closed' and len(row['events'])==3

def test_unknown_category_and_empty_upload_rejected(client):
    assert client.post('/api/statements',files={'file':('empty.pdf',b'','application/pdf')}).status_code==422
    assert client.get('/api/statements/not-found').status_code==404
