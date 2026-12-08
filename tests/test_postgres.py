"""Real PostgreSQL integration checks; pgserver is an optional test dependency."""
import json
from pathlib import Path
import tempfile
import uuid
import pytest
from fastapi.testclient import TestClient
from ledgerlens import store
from ledgerlens.api import app

@pytest.fixture(scope='module')
def postgres():
    pgserver=pytest.importorskip('pgserver')
    # pgserver 0.1.4 passes its socket path without shell quoting: avoid spaces.
    data=Path(tempfile.mkdtemp(prefix='ledgerlens_pg_',dir='/private/tmp'))
    server=pgserver.get_server(data,cleanup_mode='stop')
    try:yield server.get_uri()
    finally:server.cleanup()

@pytest.fixture
def client(postgres,tmp_path,monkeypatch):
    import psycopg
    from psycopg import sql
    schema='ledgerlens_test_'+uuid.uuid4().hex
    monkeypatch.setattr(store,'DATABASE_URL',postgres);monkeypatch.setattr(store,'DB_SCHEMA',schema)
    monkeypatch.setenv('LEDGERLENS_UPLOAD_DIR',str(tmp_path/'uploads'))
    monkeypatch.delenv('RENDER',raising=False)
    monkeypatch.delenv('LEDGERLENS_ACCESS_USER',raising=False);monkeypatch.delenv('LEDGERLENS_ACCESS_PASSWORD',raising=False)
    store.init();store.init()
    try:yield TestClient(app)
    finally:
        with psycopg.connect(postgres) as c:c.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))

def body(month=1):
    return json.dumps({'account':{'holder':'Synthetic customer','account_number':'DEMO','currency':'INR',
        'period_start':f'2024-{month:02d}-01','period_end':f'2024-{month:02d}-28','opening_balance':'100.00','closing_balance':'125.00'},
        'transactions':[{'date':f'2024-{month:02d}-01','description':'Salary','credit':'25.00','debit':'','balance':'125.00'}]}).encode()

def upload(client,customer='PG-DEMO'):
    return client.post('/api/statements/batch',data={'customer_id':customer,'account_holder_name':'Synthetic customer'},
        files=[('files',('january.json',body(1),'application/json')),('files',('february.json',body(2),'application/json'))])

def test_batch_duplicates_and_durable_sources(client):
    first=upload(client);assert first.status_code==200,first.text
    assert first.json()['uploaded']==2 and first.json()['failed']==0,first.text
    assert upload(client).json()['duplicates']==2
    assert upload(client,'PG-SECOND').json()['uploaded']==2
    assert len(client.get('/api/customers').json())==2
    sid=first.json()['results'][0]['statement_id']
    assert client.get(f'/api/statements/{sid}/source').content==body(1)
    with store.connect() as c:
        rows=c.execute('SELECT source_path FROM statements').fetchall()
        assert all(not Path(r['source_path']).exists() for r in rows)
    assert client.get('/api/health').json()['database']=='postgresql'

def test_corrections_and_incident_transitions(client):
    result=upload(client).json();assert result['failed']==0,result
    sid=result['results'][0]['statement_id'];d=client.get('/api/statements/'+sid).json();tid=d['transactions'][0]['id']
    corrected=client.post(f'/api/statements/{sid}/transactions/{tid}/corrections',json={'category':'internal_transfers','reason':'Confirmed own account transfer'})
    assert corrected.status_code==200 and corrected.json()['transactions'][0]['category']=='internal_transfers'
    incident=next(i for i in client.get('/api/incidents').json() if i['statement_id']==sid and i['signal_type']=='low_observed_balance')
    for status in ['investigating','resolved','closed']:
        r=client.post(f'/api/incidents/{incident["id"]}/transition',json={'status':status,'note':'Test review completed'})
        assert r.status_code==200,r.text
    assert client.post(f'/api/statements/{sid}/aml-score').status_code==200
    row=next(i for i in client.get('/api/incidents').json() if i['id']==incident['id'])
    assert row['status']=='closed' and len(row['events'])==3

def test_failed_scoring_is_not_partially_persisted(client,monkeypatch):
    def fail(*args):raise RuntimeError('Deliberate test failure')
    monkeypatch.setattr('ledgerlens.api.score_aml',fail)
    assert upload(client).json()['failed']==2
    assert client.get('/api/customers').json()==[]
    assert client.get('/api/statements').json()==[]

def test_schema_guard_prevents_public_schema_use(client,monkeypatch):
    monkeypatch.setattr(store,'DB_SCHEMA','public')
    with pytest.raises(ValueError):store.init()
