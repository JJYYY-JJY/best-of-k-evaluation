"""Held-out code study and analytical checks for repeated scores."""
import json
import sys
from pathlib import Path
import numpy as np
import code_data
import pools as pl
import depth
import paired
import ties
from logging_api import events

def evaluate(y,s,base,record,rows,checks,mcseed=None):
    Y=pl.by_rank(y,s)
    v=Y.mean(0)
    for L in [8,4,16,32]:
        r=dict(**record,nq=len(y),K=2*L)
        stats=paired.stats(Y,L)
        t=300
        r.update(paired.record(stats,t))
        ts=ties.quantities(Y,s,L)
        r.update(ties.control(ts,t))
        if L==8:
            if mcseed is not None:
                z=ties.simulate(y,s,L,ts,mcseed)
                checks.append(dict(cell=record['cell'],max_z=z))
            d=depth.fresh(v,Y,L,t)
            a=pl.evaluate(v,base)
            assert abs(a['delta']-r['delta'])<1e-11 and abs(a['future']-pl.score_means(y,s))<1e-11
            assert abs(d['mse_pair']-r['pair_mse'])<1e-11
            r.update({k:d[k] for k in ('mse_K','mse_D','err_K','err_D','loss_K','loss_D')})
            r.update({k:a[k] for k in ('base','future','guaranteed','up_loss','half_loss','adjacent_loss','quadratic_loss','signed_loss','signed_wrong')})
        rows.append(r)
    return rows[-4]

def report(rows,code):
    records=[]
    for subset in (['full','complete','humaneval+','mbpp+','livecodebench'] if code else ['choice','math','all']):
        for k in [16,8,32,64]:
            rr=[r for r in rows if r['K']==k and ((r['set']=='full' and r['benchmark']==subset) or r['set']==subset or subset=='all')]
            if not rr:continue
            r=dict(subset=subset,K=k,**paired.summarize(rr),**ties.aggregate(rr))
            if k==16:
                r.update(positive=sum(x['delta']>1e-13 for x in rr),negative=sum(x['delta']< -1e-13 for x in rr),
                         guaranteed_cells=sum(x['guaranteed'] for x in rr),max_abs=max(abs(x['delta']) for x in rr))
                for key in ['mse_K','mse_D','err_K','err_D','loss_K','loss_D','base','future','delta','up_loss','half_loss',
                            'adjacent_loss','quadratic_loss','signed_loss','signed_wrong']:
                    r[key]=float(np.mean([x[key] for x in rr]))
                print('PRIMARY',r)
            elif subset in ['full','choice']:
                print('TRANSFER',subset,k,r['better'],'improve of',len(rr),'ratio',r['ratio'],'cap',r['cap_ratio'],'same',r['same_ratio'])
            records.append(r)
    return records

def main(root,wroot,designs):
    progress=events.progress(phase='archive',total=24,unit='panels',interval=0)
    out=Path('out')
    manifest=[]
    for info in code_data.panels(root,out):
        manifest.append(info)
        progress.step(len(manifest))
    pl.write_csv(out/'code_manifest.csv',manifest)
    print('CODE_FILES',len(manifest),'rows',sum(r['n'] for r in manifest),'complete',sum(r['complete'] for r in manifest),
          'missing',sum(r['missing'] for r in manifest),'duplicates',sum(r['duplicates'] for r in manifest))
    panels,common,grid=pl.inputs(wroot,designs)
    base,=[z for z in grid if tuple(z[k] for k in ('m','L','K','n'))==(8,8,16,500)]
    rows=[];checks=[];done=set()
    with progress.phase('transfer',total=24,unit='panels') as phase:
        for i,info in enumerate(manifest,1):
            cell=info['cell']
            d=np.load(out/(cell+'.npz'),allow_pickle=False)
            y,s,keep=d['y'],d['s'],d['missing']==0
            b=info['benchmark']
            r=evaluate(y,s,base,dict(cell=cell,benchmark=b,set='full'),rows,checks,270013+i if b not in done else None)
            done.add(b)
            if keep.any():
                evaluate(y[keep],s[keep],base,dict(cell=cell,benchmark=b,set='complete'),rows,checks)
            ratio=r['rank_mse']/r['pair_mse']
            print('CELL',cell,'delta',r['delta'],'ratio',ratio,'ties vs split',r['signed_cap_mse']/r['split_cap_mse'])
            phase.row('panels',model=cell,relative=ratio)
            phase.step(i,relative=ratio)
    pl.write_csv(out/'code_cells.csv',rows)
    reports=report(rows,True)
    pl.write_csv(out/'code_summary.csv',reports)
    rows=[]
    with progress.phase('controls',total=7,unit='panels') as phase:
        for i,(panel,meta) in enumerate(panels.items(),1):
            y,q,names,S=pl.verify_one(wroot,panel,meta)
            for name,s in zip(names,S):
                split=('math' if panel.startswith('MATH') else 'choice') if name in common else 'extra'
                evaluate(y,s,base,dict(cell=panel+'_'+name,benchmark=panel,set=split),rows,checks)
            phase.step(i)
    pl.write_csv(out/'tie_cells.csv',rows)
    pl.write_csv(out/'tie_summary.csv',report(rows,False))
    pl.write_csv(out/'code_checks.csv',checks)
    print('SIMULATED',checks)
    assert len(checks)==3 and max(x['max_z'] for x in checks)<5.
    print('END',reports[0]['ratio'],'checks passed')

if __name__=='__main__': main(*map(Path,sys.argv[1:]))
