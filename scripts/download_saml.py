"""Resumable ranged download of the full public Kaggle archive, then CRC check.
No training data is accepted until every byte and ZIP member passes validation.
"""
import concurrent.futures
import json
import time
import urllib.request
import zipfile
from pathlib import Path

URL='https://www.kaggle.com/api/v1/datasets/download/berkanoztas/synthetic-transaction-monitoring-dataset-aml'
TOTAL=202528964
CHUNK=8*1024*1024
ROOT=Path('data/saml-download');ROOT.mkdir(parents=True,exist_ok=True)

def download(index):
    start=index*CHUNK;end=min(TOTAL,start+CHUNK)-1;path=ROOT/f'{index:03d}.part'
    for attempt in range(8):
        have=path.stat().st_size if path.exists() else 0
        if have==end-start+1:return index
        if have>end-start+1:raise ValueError('Oversized download part')
        req=urllib.request.Request(URL,headers={'Range':f'bytes={start+have}-{end}','User-Agent':'LedgerLens educational prototype'})
        try:
            with urllib.request.urlopen(req,timeout=45) as response:
                expected=f'bytes {start+have}-{end}/{TOTAL}'
                if response.status!=206 or response.headers.get('Content-Range')!=expected:
                    raise ValueError(f'Server did not honour byte range: status={response.status}, content-range={response.headers.get("Content-Range")}')
                with path.open('ab') as output:
                    while block:=response.read(128*1024):output.write(block)
            if path.stat().st_size==end-start+1:return index
        except Exception as e:
            print(f'Part {index} attempt {attempt+1}: {type(e).__name__}: {e}',flush=True)
            time.sleep(min(10,attempt+1))
    raise RuntimeError(f'Part {index} could not finish')

def main():
    count=(TOTAL+CHUNK-1)//CHUNK
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures=[pool.submit(download,i) for i in range(count)]
        for f in concurrent.futures.as_completed(futures):print(f'Complete part {f.result()+1}/{count}',flush=True)
    target=Path('data/saml-full.zip')
    with target.open('wb') as output:
        for i in range(count):
            with (ROOT/f'{i:03d}.part').open('rb') as source:
                while block:=source.read(1024*1024):output.write(block)
    if target.stat().st_size!=TOTAL:raise ValueError('Archive size mismatch')
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:raise ValueError('Archive CRC check failed')
        member=archive.getinfo('SAML-D.csv')
        with archive.open(member) as source,Path('data/SAML-D.csv').open('wb') as output:
            while block:=source.read(1024*1024):output.write(block)
    Path('reports/saml-download.json').write_text(json.dumps({'url':URL,'archive_bytes':TOTAL,'crc_verified':True,'csv_bytes':member.file_size},indent=2))
    print('Full archive downloaded, CRC verified, and CSV extracted.',flush=True)

if __name__=='__main__':main()
