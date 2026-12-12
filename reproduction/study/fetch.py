"""Acquire only metadata, labels and scores from pinned public Weaver pools.
Read Parquet chunks except the text samples using HTTP byte ranges.  The
archived LFS hashes are for full files. We separately record hashes of each
range and numeric array so a full-file download can independently audit them.
No credentials or original solution text are used.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import numpy as np
import pyarrow.parquet as pq
from logging_api import events

HERE=Path(__file__).resolve().parent
OUT=Path('out')
OUT.mkdir(exist_ok=True)
PANELS=json.loads((HERE/'sources.json').read_text())

def sha(b): return hashlib.sha256(b).hexdigest()

def byte_range(url,a,b,size):
    for attempt in range(5):
        try:
            req=urllib.request.Request(url,headers={'Range':'bytes=%d-%d'%(a,b-1),'Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=90) as f:
                if f.status!=206 or f.headers['Content-Range']!='bytes %d-%d/%d'%(a,b-1,size):
                    raise ValueError('Server did not return the requested byte range')
                d=f.read(b-a+1)
                if len(d)!=b-a: raise ValueError('Incorrect range size')
                return d
        except Exception as ex:
            if attempt==4: raise
            print('range retry',type(ex).__name__,attempt+1)
            time.sleep(2**attempt)

def fetch(item):
    repo,v=item
    assert len(v['files'])==1 and v['license']=='mit'
    name=repo.split('/')[1].replace('_with_Llama_3.1','').replace('_Instruct_v1','')
    size=v['size']
    url='https://huggingface.co/datasets/'+repo+'/resolve/'+v['rev']+'/'+v['files'][0]['rfilename']
    footer=byte_range(url,size-100000,size,size)
    meta=pq.read_metadata(io.BytesIO(footer))
    assert meta.num_row_groups==1 and meta.serialized_size<99992
    group=meta.row_group(0)
    samples=[group.column(i) for i in range(group.num_columns) if group.column(i).path_in_schema.startswith('samples.')]
    assert len(samples)==1
    c=samples[0]
    start=c.dictionary_page_offset or c.data_page_offset
    end=start+c.total_compressed_size
    assert 0<start<end<size-100000
    first=byte_range(url,0,start,size)
    last=byte_range(url,end,size-100000,size)+footer
    b=io.BytesIO(first)
    b.seek(end)
    b.write(last)
    b.seek(0)
    fields=[key for key in meta.schema.to_arrow_schema().names if key.endswith(('_scores','_verdicts')) and key!='weaver_scores']
    cols=['instruction','answer_correct','answer','extracted_answers']+fields
    t=pq.ParquetFile(b).read(columns=cols,use_threads=False)
    assert set(t.column_names)==set(cols)
    n=t.num_rows
    info=dict(repo=repo,rev=v['rev'],n=n,available=len(fields),byte_ranges=[[0,start,sha(first)],[end,size,sha(last)]],bytes_read=start+size-end,
              label_check=None,skip={},score_hashes={})
    qids=t.column('instruction').to_pylist()
    assert all(isinstance(q,str) and q.strip() for q in qids)
    q=np.array([sha(' '.join(x.split()).encode()) for x in qids])
    info['unique_prompts']=len(set(q))
    y=np.array(t.column('answer_correct').to_pylist(),dtype=float)
    assert y.shape==(n,100) and set(np.unique(y))<={0.0,1.0}
    y=y.astype('uint8')
    info['label_hash']=sha(y.tobytes())
    # Exploratory field-consistency audit only; all estimands use the stored labels.
    ans=np.array([str(x).strip() for x in t.column('answer').to_pylist()])
    ext=np.array([[str(x).strip() for x in v0] for v0 in t.column('extracted_answers').to_pylist()])
    if ext.shape==y.shape:
        info['label_check']={'literal_match_discrepancies':int(((ans[:,None]==ext)!=y).sum()),
                             'ambiguous_extractions':sum(any(len(set(yy[xx==x]))>1 for x in set(xx)) for xx,yy in zip(ext,y))}
    # Precommitted exclusion rule. Keep even constant and negatively associated scorers.
    arrays={}
    for col in sorted(fields):
        try: a=np.array(t.column(col).to_pylist(),dtype='<f8')
        except (ValueError,TypeError):
            info['skip'][col]='non-numeric or ragged'
            continue
        if a.shape!=y.shape or not np.isfinite(a).all():
            info['skip'][col]='bad shape or missing entries'
            continue
        arrays[col]=a
        info['score_hashes'][col]=sha(a.tobytes())
    assert arrays
    info['duplicates']=[(a,b) for a in arrays for b in arrays if a<b and np.array_equal(arrays[a],arrays[b])]
    info['keep']=len(arrays)
    info['ties']={key:int(((a==a.max(1,keepdims=True)).sum(1)>1).sum()) for key,a in arrays.items()}
    np.savez_compressed(OUT/(name+'.npz'),y=y,q=q,names=np.array(list(arrays)),scores=np.stack(list(arrays.values())))
    return name,info

if __name__=='__main__':
    run=events.progress(phase='setup',total=1,unit='manifest',interval=0)
    print('python',sys.version.split()[0],'numpy',np.__version__,'source panels',len(PANELS))
    run.step(1)
    details={}
    with run.phase('extract',total=len(PANELS),unit='panels') as progress,ThreadPoolExecutor(3) as ex:
        for j,(name,info) in enumerate(ex.map(fetch,PANELS.items()),1):
            details[name]=info
            print('Panel',name,json.dumps({k:v for k,v in info.items() if k not in ('score_hashes','ties','byte_ranges')}))
            progress.row('studies',model=name,questions=info['n'],scorers=info['keep'])
            progress.step(j,scorers=info['keep'])
    with run.phase('verify',total=1,unit='index') as progress:
        (OUT/'manifest.json').write_text(json.dumps(details,indent=2,sort_keys=True))
        same=set.intersection(*(set(v['score_hashes']) for v in details.values()))
        print('Common complete fields',len(same),sorted(same))
        print('Totals',len(details),'panels',sum(v['n'] for v in details.values()),'questions',
              sum(v['keep'] for v in details.values()),'scorer-panel cells',
              sum(v['n']*v['keep']*100 for v in details.values()),'candidate scores',
              sum(v['bytes_read'] for v in details.values()),'bytes read')
        print('manifest',sha((OUT/'manifest.json').read_bytes()))
        progress.step(1)
