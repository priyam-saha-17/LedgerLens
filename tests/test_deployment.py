import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from ledgerlens import store
from ledgerlens.api import app

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'DATABASE_URL','');monkeypatch.setattr(store,'DB_PATH',str(tmp_path/'test.db'))
    monkeypatch.setenv('LEDGERLENS_UPLOAD_DIR',str(tmp_path/'uploads'))
    monkeypatch.delenv('RENDER',raising=False)
    monkeypatch.delenv('LEDGERLENS_PUBLIC_DEMO',raising=False)
    monkeypatch.delenv('LEDGERLENS_ACCESS_USER',raising=False);monkeypatch.delenv('LEDGERLENS_ACCESS_PASSWORD',raising=False)
    store.init();return TestClient(app)

def test_source_survives_local_file_loss(client):
    source=Path('data/samples/digital_type1_00001.pdf').read_bytes()
    r=client.post('/api/statements',files={'file':('statement.pdf',source,'application/pdf')})
    assert r.status_code==200,r.text
    sid=r.json()['statement']['id']
    with store.connect() as c:row=c.execute('SELECT source_path FROM statements WHERE id=?',(sid,)).fetchone()
    Path(row['source_path']).unlink()
    saved=client.get(f'/api/statements/{sid}/source')
    assert saved.status_code==200 and saved.content==source
    assert saved.headers['content-type']=='application/pdf'
    assert saved.headers['cache-control']=='no-store'

def test_hosted_demo_requires_configured_access(client,monkeypatch):
    monkeypatch.setenv('RENDER','true')
    assert client.get('/api/statements').status_code==503
    assert client.get('/api/health').status_code==200
    monkeypatch.setenv('LEDGERLENS_ACCESS_USER','demo');monkeypatch.setenv('LEDGERLENS_ACCESS_PASSWORD','test-secret')
    assert client.get('/api/statements').status_code==401
    assert client.get('/api/statements',headers={'Authorization':'Basic !!!'}).status_code==401
    assert client.get('/api/statements',auth=('demo','wrong')).status_code==401
    response=client.get('/api/statements',auth=('demo','test-secret'))
    assert response.status_code==200 and response.headers['cache-control']=='no-store'

def test_local_access_stays_compatible(client):
    assert client.get('/api/statements').status_code==200
    assert client.get('/api/health').json()['database']=='sqlite'

def test_public_demo_does_not_require_browser_login(client,monkeypatch):
    monkeypatch.setenv('RENDER','true')
    monkeypatch.setenv('LEDGERLENS_PUBLIC_DEMO','true')
    monkeypatch.setenv('LEDGERLENS_ACCESS_USER','previous-user')
    monkeypatch.setenv('LEDGERLENS_ACCESS_PASSWORD','previous-password')
    response=client.get('/api/customers')
    assert response.status_code==200
    assert 'www-authenticate' not in response.headers
    assert response.headers['cache-control']=='no-store'

def test_render_startup_requires_database(client,monkeypatch):
    monkeypatch.setenv('RENDER','true')
    with pytest.raises(RuntimeError,match='LEDGERLENS_DATABASE_URL'):store.init()

def test_only_catalogued_samples_can_be_downloaded(client):
    catalog=client.get('/api/samples').json()
    assert len(catalog)>=5
    name=catalog[0]['filename']
    response=client.get('/api/samples/'+name)
    assert response.status_code==200 and response.content==Path('data/samples',name).read_bytes()
    assert client.get('/api/samples/not-listed.pdf').status_code==404

def test_slow_upload_keeps_event_loop_responsive(monkeypatch):
    import asyncio
    import io
    import threading
    from fastapi import UploadFile
    from ledgerlens import api

    async def scenario():
        entered=asyncio.Event()
        release=threading.Event()
        loop=asyncio.get_running_loop()
        def slow_processing(*args):
            loop.call_soon_threadsafe(entered.set)
            release.wait(2)
            return {'duplicate':False}
        monkeypatch.setattr(api,'process_content',slow_processing)
        monkeypatch.setattr(api,'upload_processing',asyncio.Semaphore(1))
        task=asyncio.create_task(api.process_upload(UploadFile(filename='demo.pdf',file=io.BytesIO(b'demo')),'{}','','auto','','DEMO'))
        try:
            await asyncio.wait_for(entered.wait(),1)
            assert not task.done(), 'Synchronous OCR blocked the request event loop'
        finally:
            release.set()
            await task
    asyncio.run(scenario())
