import json
import sqlite3
import pytest
from fastapi.testclient import TestClient
from ledgerlens import store
from ledgerlens.api import app

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'DB_PATH',str(tmp_path/'customers.db'));store.init()
    return TestClient(app)

def statement(month=1,currency='USD'):
    return json.dumps({'account':{'holder':'Synthetic customer','account_number':'DEMO-001','currency':currency,
        'period_start':f'2024-{month:02d}-01','period_end':f'2024-{month:02d}-28','opening_balance':'100.00','closing_balance':'125.00'},
        'transactions':[{'date':f'2024-{month:02d}-01','description':'Salary','credit':'25.00','debit':'','balance':'125.00'}]}).encode()

def batch(client,customer='CUST-001',files=None):
    files=files or [('files',('january.json',statement(1),'application/json')),('files',('february.json',statement(2),'application/json'))]
    return client.post('/api/statements/batch',data={'customer_id':customer,'account_holder_name':'Synthetic customer'},files=files)

def test_customer_batch_and_duplicate_isolation(client):
    result=batch(client);assert result.status_code==200,result.text
    assert result.json()['uploaded']==2 and result.json()['failed']==0
    customer=client.get('/api/customers').json()[0]
    assert customer=={'id':'CUST-001','statement_count':2,'transaction_count':2,'currencies':['USD']}
    assert {s['customer_id'] for s in client.get('/api/statements').json()}=={'CUST-001'}
    assert batch(client).json()['duplicates']==2
    assert batch(client,'CUST-002').json()['uploaded']==2
    assert len(client.get('/api/statements').json())==4
    records=[client.get('/api/statements/'+s['id']).json() for s in client.get('/api/statements').json()]
    assert len({tx['id'] for s in records for tx in s['transactions']})==4
    assert all(not s['overlapping_statement_ids'] for s in records)
    assert all(tx['statement_id']==s['id'] for s in records for tx in s['transactions'])

def test_batch_partial_failure_and_retry(client):
    files=[('files',('valid.json',statement(),'application/json')),('files',('bad.txt',b'not a statement','text/plain'))]
    result=batch(client,files=files).json()
    assert (result['uploaded'],result['failed'])==(1,1)
    assert result['results'][1]['status']=='failed' and result['results'][1]['error']
    assert len(client.get('/api/statements').json())==1
    retry=batch(client,files=files).json()
    assert (retry['duplicates'],retry['failed'])==(1,1)

def test_required_customer_and_batch_limit(client):
    assert batch(client,' ').status_code==422
    files=[('files',(f'{i}.json',statement(),'application/json')) for i in range(21)]
    assert batch(client,files=files).status_code==422
    assert client.get('/api/customers').json()==[]

def test_holder_name_required_and_saved(client):
    files=[('files',('statement.json',statement(),'application/json'))]
    for value in [None,'   ']:
        data={'customer_id':'CUST-001'}
        if value is not None:data['account_holder_name']=value
        assert client.post('/api/statements/batch',data=data,files=files).status_code==422
    r=client.post('/api/statements/batch',data={'customer_id':'CUST-001','account_holder_name':'  عميل تجريبي  '},files=files)
    assert r.status_code==200 and r.json()['uploaded']==1,r.text
    sid=r.json()['results'][0]['statement_id']
    saved=client.get('/api/statements/'+sid).json()
    assert saved['account']['entered_holder_name']=='عميل تجريبي'

def test_failed_model_does_not_save_partial_statement(client,monkeypatch):
    def fail(*args):raise RuntimeError('test inference failure')
    monkeypatch.setattr('ledgerlens.api.score_aml',fail)
    result=batch(client).json()
    assert result['failed']==2 and result['uploaded']==0
    assert client.get('/api/statements').json()==[]
    assert client.get('/api/incidents').json()==[]
    assert client.get('/api/customers').json()==[]

def test_existing_database_migrates_without_losing_records(tmp_path,monkeypatch):
    path=tmp_path/'legacy.db'
    with sqlite3.connect(path) as c:
        c.execute('CREATE TABLE statements(id TEXT PRIMARY KEY, filename TEXT NOT NULL, source_path TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)')
        c.execute('INSERT INTO statements(id,filename,source_path,payload) VALUES(?,?,?,?)',('legacy','demo.json','demo.json',json.dumps({'transactions':[],'account':{}})))
    monkeypatch.setattr(store,'DB_PATH',str(path));store.init();store.init()
    assert store.load('legacy')['customer_id']=='UNASSIGNED'
    with store.connect() as c:
        assert c.execute('SELECT count(*) FROM statements').fetchone()[0]==1
        assert c.execute('PRAGMA foreign_key_check').fetchall()==[]
