"""Build CodeRM empirical panels from archived metadata, without executing code."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import sys
import tarfile
import urllib.request
import numpy as np

SOURCES=json.loads(Path(__file__).with_name('code_sources.json').read_text())
MEMBER=re.compile(r'^output/([^/]+)/(.+?)_sol_(.+?)_ut/details/100_sol_100_ut_result.jsonl$')
ROW=re.compile(rb'^\{"task_id": "([^"]+)", "sol_id": ([0-9]+), "ut_id": ([0-9]+), "result": "([^"]+)"')

def compact(source,root,fetch=False):
    meta=SOURCES['labels'][source]
    if fetch:
        url='https://raw.githubusercontent.com/{}/{}/{}'.format(SOURCES['repo'],SOURCES['ref'],meta['path'])
        with urllib.request.urlopen(url,timeout=300) as fh:
            data=fh.read()
        sha=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        if sha!=meta['sha']:
            raise ValueError('Git blob ID mismatch for '+source)
        key='result' if source.startswith('livecodebench_') else 'plus_status'
        labels=[]
        for line in data.splitlines():
            if not line.strip(): continue
            row=json.loads(line)
            labels.append([str(row['task_id']),''.join('1' if x[key]=='pass' else '0' for x in row['solutions'][:100])])
        d=dict(sha=sha,path=meta['path'],labels=labels)
        (root/(source+'.json')).write_text(json.dumps(d,separators=(',',':')))
    d=json.loads((root/(source+'.json')).read_text())
    assert d['sha']==meta['sha'] and d['path']==meta['path']
    compact_bytes=json.dumps(d['labels'],separators=(',',':')).encode()
    assert hashlib.sha256(compact_bytes).hexdigest()==meta['label_sha256']
    Q=[str(x[0]) for x in d['labels']]
    assert len(Q)==len(set(Q))==meta['n']
    y=np.array([list(x[1]) for x in d['labels']],dtype='uint8')
    assert y.shape==(len(Q),100) and y.max()<=1
    return Q,y

def scores(stream,Q):
    # Keep a slot even for missing test executions, as in the original evaluator.
    order={v.encode():j*10000 for j,v in enumerate(Q)}
    value=bytearray(10000*len(order))
    n=duplicates=slow=0
    outcomes={}
    for row in stream:
        match=ROW.match(row)
        if match:
            task,s,u,result=match.groups()
        else:
            x=json.loads(row)
            task,s,u,result=str(x['task_id']).encode(),x['sol_id'],x['ut_id'],x['result'].encode()
            slow+=1
        i=int(s)
        j=int(u)
        assert 0<=i<100 and 0<=j<100
        ix=order[task]+i*100+j
        if value[ix]: duplicates+=1
        value[ix]=2 if result==b'pass' else 1
        outcomes[result]=outcomes.get(result,0)+1
        n+=1
    raw=np.frombuffer(value,dtype=np.uint8).reshape(len(Q),100,100)
    missing=(raw==0).sum(axis=(1,2))
    assert n-duplicates+missing.sum()==len(value)
    print('  records',n,'duplicates',duplicates,'missing',int(missing.sum()),'missing_rows',int((missing>0).sum()),
          'json_fallback',slow,'outcomes',outcomes)
    return (raw==2).sum(axis=2,dtype='uint8'),missing,duplicates

def panels(root,output):
    archive=root/'coderm.tar.gz'
    with archive.open('rb') as fh:
        assert hashlib.file_digest(fh,'sha256').hexdigest()==SOURCES['archive_sha256']
    labels={z:compact(z,root/'coderm-labels') for z in SOURCES['labels']}
    seen=set()
    with gzip.open(archive,'rb') as fh,tarfile.open(mode='r|',fileobj=fh,bufsize=1<<17) as tar:
        for m in tar:
            match=MEMBER.match(m.name)
            if not match or not m.isfile(): continue
            bench,sol,ut=match.groups()
            assert ut in {'coderm-8b','llama3.1-70b'}
            tag=bench+'_'+sol+'_'+ut
            assert tag not in seen
            seen.add(tag)
            Q,y=labels[bench+'_'+sol]
            print('CODE_PANEL',tag,'q',len(Q),'bytes',m.size)
            with tar.extractfile(m) as rows:
                s,missing,duplicates=scores(rows,Q)
            np.savez_compressed(output/(tag+'.npz'),q=np.array(Q),y=y,s=s,missing=missing)
            yield dict(benchmark=bench,generator=sol,scorer=ut,cell=tag,n=len(y),complete=int((missing==0).sum()),
                       missing=int(missing.sum()),duplicates=duplicates,
                       label_hash=hashlib.sha256(y.tobytes()).hexdigest(),score_hash=hashlib.sha256(s.tobytes()).hexdigest())
    assert len(seen)==24

if __name__=='__main__':
    folder=Path(sys.argv[1])/'coderm-labels'
    folder.mkdir(parents=True,exist_ok=True)
    for source in SOURCES['labels']:
        print('Checking',source)
        compact(source,folder,fetch=not (folder/(source+'.json')).exists())
