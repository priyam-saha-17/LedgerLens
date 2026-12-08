import hashlib
import json
from pathlib import Path
import sqlite3
import unicodedata
import os
import base64
import secrets
import mimetypes
import asyncio
from urllib.parse import quote
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse,Response,JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from ledgerlens import store
from ledgerlens.extraction import extract_pdf,extract_structured
from ledgerlens.classification import CATEGORIES,classify
from ledgerlens.analysis import monthly_analysis,risk_signals
from ledgerlens.aml import score as score_aml
from ledgerlens.currency import resolve_currency

app=FastAPI(title='LedgerLens Level 1',version='0.1.0')
upload_processing=asyncio.Semaphore(1)
store.init()

@app.middleware('http')
async def deployment_access(request,call_next):
    user=os.environ.get('LEDGERLENS_ACCESS_USER','')
    password=os.environ.get('LEDGERLENS_ACCESS_PASSWORD','')
    if request.url.path=='/api/health':return await call_next(request)
    public_demo=os.environ.get('LEDGERLENS_PUBLIC_DEMO','').lower()=='true'
    if not public_demo and (user or password or os.environ.get('RENDER')=='true'):
        if not user or not password:
            return JSONResponse({'detail':'Deployment access credentials have not been configured'},status_code=503)
        try:
            scheme,token=request.headers.get('authorization','').split(' ',1)
            supplied_user,supplied_password=base64.b64decode(token,validate=True).decode().split(':',1)
            allowed=scheme.lower()=='basic' and secrets.compare_digest(supplied_user.encode(),user.encode()) and secrets.compare_digest(supplied_password.encode(),password.encode())
        except (ValueError,UnicodeError):allowed=False
        if not allowed:return JSONResponse({'detail':'Sign in to LedgerLens'},status_code=401,headers={'WWW-Authenticate':'Basic realm="LedgerLens", charset="UTF-8"'})
    response=await call_next(request)
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control']='no-store'
    return response

def analysed(sid):
    try: d=store.load(sid)
    except KeyError: raise HTTPException(404,'Statement not found')
    d['analysis']=monthly_analysis(d['transactions'],d['account'],d['reconciliation'])
    d['signals']=risk_signals(d['transactions'],d['reconciliation'],account=d['account'])
    assessments=store.load_aml(sid)
    for tx in d['transactions']:
        if tx['id'] in assessments:
            tx['aml']=assessments[tx['id']]
            if tx['aml']['flagged']:d['signals'].append({'transaction_id':tx['id'],'type':'potential_aml_risk','severity':'high','reason':f'Potential AML risk — analyst review required. Model score {tx["aml"]["model_score"]:.4f}; alert threshold {tx["aml"]["threshold"]:.4f}.'})
    d['aml_status']={'status':'scored' if len(assessments)==len(d['transactions']) and assessments else 'pending','declared_geography':d['account'].get('country','not stated'),'parsed_currency':d['account'].get('currency'),
        'scored_transactions':len(assessments),'flagged_transactions':sum(x['flagged'] for x in assessments.values()),
        'reason':f'Full-dataset SAML-D model uses {d["account"].get("currency")} source-currency inputs and recorded country metadata. Missing countries remain unknown for new records. Scores are review signals, not confirmed fraud.'}
    return d

@app.get('/api/health')
def health():
    with store.connect() as c:c.execute('SELECT 1')
    available=Path('models/classifier.joblib').exists() and Path('models/aml.joblib').exists()
    return JSONResponse({'status':'ok' if available else 'unavailable','classifier_available':Path('models/classifier.joblib').exists(),'aml_model_available':Path('models/aml.joblib').exists(),'database':store.backend(),'database_version':store.database_version(),'mode':'hosted demo' if os.environ.get('RENDER')=='true' else 'local prototype'},status_code=200 if available else 503)

@app.get('/api/samples')
def samples():
    catalog=Path('data/samples/catalog.json')
    return json.loads(catalog.read_text()) if catalog.exists() else []

@app.get('/api/samples/{filename}')
def sample_file(filename:str):
    if Path(filename).name!=filename or filename not in {s['filename'] for s in samples()}:
        raise HTTPException(404,'Sample not found')
    path=Path('data/samples')/filename
    if not path.is_file():raise HTTPException(404,'Sample not found')
    return FileResponse(path,filename=filename)

@app.get('/api/statements')
def statements():
    with store.connect() as c: rows=c.execute('SELECT id,filename,created_at,payload,customer_id FROM statements ORDER BY created_at DESC,id DESC').fetchall()
    return [{k:r[k] for k in ('id','filename','created_at')}|{'customer_id':r['customer_id'],'account':json.loads(r['payload'])['account']} for r in rows]

@app.get('/api/customers')
def customers():
    with store.connect() as c:
        records=c.execute('SELECT id,customer_id,payload FROM statements ORDER BY created_at DESC,id DESC').fetchall()
    grouped={}
    for record in records:
        customer=grouped.setdefault(record['customer_id'],{'id':record['customer_id'],'statement_count':0,'transaction_count':0,'currencies':set()})
        payload=json.loads(record['payload']);customer['statement_count']+=1
        customer['transaction_count']+=len(payload['transactions'])
        if payload['account'].get('currency'):customer['currencies'].add(payload['account']['currency'])
    return [{**v,'currencies':sorted(v['currencies'])} for v in grouped.values()]

def customer_key(value,required=False):
    value=unicodedata.normalize('NFC',value).strip()
    if not value:
        if required:raise HTTPException(422,'Customer ID is required')
        return 'UNASSIGNED'  # Compatibility for existing single-file API clients.
    if len(value)>100 or any(unicodedata.category(c).startswith('C') for c in value):
        raise HTTPException(422,'Customer ID must be at most 100 characters and contain no control characters')
    return value

def holder_name(value):
    name=unicodedata.normalize('NFC',value).strip()
    if not name or len(name)>200 or any(unicodedata.category(c)=='Cc' for c in name):
        raise HTTPException(422,"Account holder's name is required and must be at most 200 characters")
    return name

@app.post('/api/statements')
async def upload(file:UploadFile=File(...),account_json:str=Form('{}'),currency:str=Form(''),language:str=Form('auto'),country:str=Form(''),customer_id:str=Form('')):
    return await process_upload(file,account_json,currency,language,country,customer_key(customer_id))

@app.post('/api/statements/batch')
async def upload_batch(files:list[UploadFile]=File(...),customer_id:str=Form(...),account_holder_name:str=Form(...),account_json:str=Form('{}'),currency:str=Form(''),language:str=Form('auto'),country:str=Form('')):
    customer_id=customer_key(customer_id,required=True)
    account_holder_name=holder_name(account_holder_name)
    if not 1<=len(files)<=20:raise HTTPException(422,'Choose between 1 and 20 statements per upload')
    results=[]
    for file in files:
        try:
            result=await process_upload(file,account_json,currency,language,country,customer_id,account_holder_name)
            results.append({'filename':Path(file.filename or '').name,'status':'duplicate' if result['duplicate'] else 'uploaded','statement_id':result['statement']['id']})
        except HTTPException as e:
            results.append({'filename':Path(file.filename or '').name,'status':'failed','error':e.detail})
        except Exception:
            results.append({'filename':Path(file.filename or '').name,'status':'failed','error':'Statement processing failed; no statement was saved. Review the file and retry.'})
        finally:await file.close()
    return {'customer_id':customer_id,'results':results,'uploaded':sum(r['status']=='uploaded' for r in results),'duplicates':sum(r['status']=='duplicate' for r in results),'failed':sum(r['status']=='failed' for r in results)}

async def process_upload(file,account_json,currency,language,country,customer_id,account_holder_name=''):
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in ('.pdf','.csv','.xlsx','.json'): raise HTTPException(422,'Supported files: PDF, CSV, XLSX, JSON')
    body=await file.read(30*1024*1024+1)
    if len(body)>30*1024*1024: raise HTTPException(413,'Maximum upload size is 30 MB')
    if not body: raise HTTPException(422,'Empty file')
    # OCR is synchronous and can take minutes on a small hosted instance.
    # Keep the event loop available for health checks and serialize model/OCR work.
    async with upload_processing:
        return await run_in_threadpool(process_content,file.filename,body,account_json,currency,language,country,customer_id,account_holder_name)

def process_content(filename,body,account_json,currency,language,country,customer_id,account_holder_name=''):
    suffix=Path(filename).suffix.lower()
    content_hash=hashlib.sha256(body).hexdigest()
    digest=content_hash if customer_id=='UNASSIGNED' else hashlib.sha256((customer_id+'\0'+content_hash).encode()).hexdigest()
    directory=Path(os.environ.get('LEDGERLENS_UPLOAD_DIR','data/uploads')); directory.mkdir(parents=True,exist_ok=True)
    with store.connect() as c:
        if c.execute('SELECT id FROM statements WHERE id=?',(digest,)).fetchone(): return {'duplicate':True,'statement':analysed(digest)}
    target=directory/f'{digest}{suffix}'; target.write_bytes(body)
    try:
        metadata=json.loads(account_json)
        if account_holder_name:metadata['holder']=account_holder_name
        if currency.strip():metadata['currency']=currency.strip().upper()
        if country.strip():metadata['country']=country.strip()
        if language!='auto':metadata['language']=language
        metadata.setdefault('ocr_languages',{'ar':'ara+eng','en':'eng','hi':'hin+eng'}.get(language,'ara+eng'))
        d=extract_pdf(target,metadata) if suffix=='.pdf' else extract_structured(target,metadata)
    except Exception as e: raise HTTPException(422,f'Cannot process file: {type(e).__name__}: {e}')
    d['filename']=Path(filename).name;d['id']=digest;d['customer_id']=customer_id
    if account_holder_name:d['account']['entered_holder_name']=account_holder_name
    for tx in d['transactions']:
        if customer_id!='UNASSIGNED':tx['id']=hashlib.sha256((digest+'\0'+tx['id']).encode()).hexdigest()[:24]
        tx['statement_id']=digest
    classify(d['transactions'],currency=d['account']['currency'],minor_unit=d['account'].get('minor_unit',2),language=d['account'].get('language'))
    assessments=score_aml(d['transactions'],d['account'])
    # Preserve genuine repeated rows in the same statement. Compare full financial
    # fingerprints, with occurrence numbers, only against other statements of this account.
    overlaps=[]
    with store.connect() as c:
        other=c.execute('SELECT payload FROM statements WHERE customer_id=?',(customer_id,)).fetchall()
        for row in other:
            previous=json.loads(row['payload'])
            if d['account'].get('account_number') and previous['account'].get('account_number')==d['account']['account_number']:
                a,b=d['account'],previous['account']
                if all(a.get(k) and b.get(k) for k in ('period_start','period_end')) and max(a['period_start'],b['period_start'])<=min(a['period_end'],b['period_end']): overlaps.append(previous['id'])
        d['overlapping_statement_ids']=overlaps
        if overlaps: d['warnings'].append('Overlapping statement detected. Indicators are per statement; do not sum overlapping statements. Consolidation requires review.')
        c.execute('INSERT INTO customers(id) VALUES(?) ON CONFLICT DO NOTHING',(customer_id,))
        c.execute('INSERT INTO statements(id,filename,source_path,payload,customer_id) VALUES(?,?,?,?,?)',(digest,d['filename'],str(target),json.dumps(d),customer_id))
        store.save_source(digest,body,connection=c)
        for signal in risk_signals(d['transactions'],d['reconciliation'],account=d['account']):
            key=f'{digest}:{signal["type"]}:{signal["transaction_id"]}'
            c.execute('INSERT INTO incidents(statement_id,transaction_id,signal_key,signal_type,severity,reason) VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING',(digest,signal['transaction_id'],key,signal['type'],signal['severity'],signal['reason']))
        store.save_aml(digest,assessments,connection=c)
    if store.DATABASE_URL:target.unlink(missing_ok=True)
    return {'duplicate':False,'statement':analysed(digest)}

@app.post('/api/statements/{sid}/aml-score')
def aml_score(sid:str):
    try:d=store.load(sid)
    except KeyError:raise HTTPException(404,'Statement not found')
    store.save_aml(sid,score_aml(d['transactions'],d['account']))
    return analysed(sid)

@app.get('/api/statements/{sid}')
def statement(sid:str): return analysed(sid)

@app.get('/api/statements/{sid}/source')
def source(sid:str):
    with store.connect() as c: row=c.execute('SELECT source_path,filename FROM statements WHERE id=?',(sid,)).fetchone()
    if not row: raise HTTPException(404,'Not found')
    body=store.load_source(sid)
    if body is not None:
        media=mimetypes.guess_type(row['filename'])[0] or 'application/octet-stream'
        return Response(body,media_type=media,headers={'Content-Disposition':f"inline; filename*=UTF-8''{quote(row['filename'],safe='')}",'Cache-Control':'no-store'})
    if not Path(row['source_path']).is_file():raise HTTPException(404,'Original source file is unavailable')
    return FileResponse(row['source_path'],filename=row['filename'],content_disposition_type='inline')

class Correction(BaseModel):
    category:str
    reason:str=Field(min_length=3,max_length=1000)
    actor:str=Field(default='Local analyst',min_length=1,max_length=100)

@app.post('/api/statements/{sid}/transactions/{tid}/corrections')
def correct(sid:str,tid:str,body:Correction):
    d=analysed(sid); tx=next((t for t in d['transactions'] if t['id']==tid),None)
    if not tx: raise HTTPException(404,'Transaction not found')
    if body.category not in CATEGORIES: raise HTTPException(422,'Unknown category')
    with store.connect() as c: c.execute('INSERT INTO corrections(statement_id,transaction_id,old_category,new_category,reason,actor) VALUES(?,?,?,?,?,?)',(sid,tid,tx['category'],body.category,body.reason,body.actor))
    return analysed(sid)

@app.get('/api/incidents')
def incidents():
    with store.connect() as c:
        rows=c.execute('SELECT incidents.*,statements.customer_id FROM incidents JOIN statements ON statements.id=incidents.statement_id ORDER BY incidents.id DESC').fetchall()
        events=c.execute('SELECT * FROM incident_events ORDER BY id').fetchall()
    return [dict(r)|{'events':[dict(e) for e in events if e['incident_id']==r['id']]} for r in rows]

class Transition(BaseModel):
    status:str
    note:str=Field(min_length=3,max_length=2000)
    actor:str=Field(default='Local analyst',min_length=1,max_length=100)

@app.post('/api/incidents/{iid}/transition')
def transition(iid:int,body:Transition):
    allowed={'open':{'investigating','resolved'},'investigating':{'resolved','open'},'resolved':{'closed','investigating'},'closed':{'open'}}
    with store.connect() as c:
        row=c.execute('SELECT * FROM incidents WHERE id=?',(iid,)).fetchone()
        if not row: raise HTTPException(404,'Incident not found')
        if body.status not in allowed[row['status']]: raise HTTPException(422,'Invalid transition; resolve before closing')
        c.execute('UPDATE incidents SET status=?,resolution=?,updated_at=CURRENT_TIMESTAMP WHERE id=?',(body.status,body.note,iid))
        c.execute('INSERT INTO incident_events(incident_id,old_status,new_status,note,actor) VALUES(?,?,?,?,?)',(iid,row['status'],body.status,body.note,body.actor))
    return {'id':iid,'status':body.status}

@app.get('/api/metrics')
def metrics():
    result={name:json.loads(p.read_text()) if p.exists() else None for name,p in [('classification',Path('reports/classification-metrics.json')),('aml',Path('reports/aml-metrics.json')),('extraction',Path('reports/extraction-metrics.json'))]}
    if result['aml'] and Path('reports/aml-india-domain.json').exists():result['aml']['india_scope']=json.loads(Path('reports/aml-india-domain.json').read_text())
    return result

if Path('web/dist').exists(): app.mount('/',StaticFiles(directory='web/dist',html=True),name='dashboard')
