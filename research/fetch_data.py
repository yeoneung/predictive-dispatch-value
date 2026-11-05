"""Download a public research source, validating ranges, size and ZIP CRC."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import time
import zipfile
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip'

def main():
    folder = ROOT/'data/raw'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'electricityloaddiagrams20112014.zip'
    if not target.exists():
        r = requests.get(URL,headers={'Range':'bytes=0-0'},timeout=(15,60))
        r.raise_for_status()
        if r.status_code == 200:
            size = int(r.headers.get('Content-Length',len(r.content)))
            assert 100_000_000 < size < 300_000_000 and len(r.content) == size
            with target.open('xb') as output:
                output.write(r.content)
            print('Server supplied complete bounded archive',size,flush=True)
            return main()
        if r.status_code != 206:
            raise RuntimeError('Expected full archive or valid range response')
        size = int(r.headers['Content-Range'].split('/')[-1])
        etag = r.headers.get('ETag')
        stride = 4*1024*1024
        parts = folder/'uci_parts'
        parts.mkdir(exist_ok=True)
        def one(i):
            a,b = i*stride,min((i+1)*stride,size)-1
            path = parts/f'{i:04d}.part'
            if path.exists() and path.stat().st_size == b-a+1:
                return
            for retry in range(4):
                try:
                    response = requests.get(URL,headers={'Range':f'bytes={a}-{b}'},timeout=(15,90))
                    response.raise_for_status()
                    assert response.status_code == 206
                    assert response.headers['Content-Range'] == f'bytes {a}-{b}/{size}'
                    assert response.headers.get('ETag') == etag
                    assert len(response.content) == b-a+1
                    path.write_bytes(response.content)
                    return
                except Exception:
                    if retry == 3:
                        raise
                    time.sleep(retry+1)
        n = (size+stride-1)//stride
        with ThreadPoolExecutor(max_workers=8) as pool:
            for k,job in enumerate(as_completed([pool.submit(one,i) for i in range(n)]),1):
                job.result()
                if k%5 == 0 or k == n:
                    print(f'UCI verified ranges {k}/{n}',flush=True)
        with target.open('xb') as output:
            for i in range(n):
                with (parts/f'{i:04d}.part').open('rb') as source:
                    while block := source.read(1024*1024):
                        output.write(block)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        members = [{k:getattr(info,k) for k in ['filename','file_size','CRC']} for info in archive.infolist()]
    metadata = dict(url=URL,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),members=members)
    metapath = folder/'uci_source.json'
    if not metapath.exists():
        with metapath.open('x',encoding='utf-8') as f:
            json.dump(metadata,f,indent=2)
    print('UCI verified',members,flush=True)

if __name__ == '__main__':
    main()
