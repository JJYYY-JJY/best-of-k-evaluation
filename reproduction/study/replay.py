"""Predeclared finite-law replay. No model inference, tuning, or pseudo-replication tests."""
from pathlib import Path
import sys,json
import numpy as np
from pools import (inputs,verify_one,by_rank,curve_weights,score_means,evaluate,
                   write_csv,subset,means)
from logging_api import events

out=Path('out')
root,designs=map(Path,sys.argv[1:])
run=events.progress(phase='setup',total=1,unit='ledger',interval=0)
panels,common,grid=inputs(root,designs)
print('Source audit',len(panels),'panels',len(common),'common fields',len(grid),'designs')
assert len(grid)==117 and len(common)==19
run.step(1)
data=[];profiles=[];rows=[];sensitivity=[]
primary=(8,8,16,500)
methods=['signed','adjacent','half','quadratic','shallow','up','stay','direct']

def which(row):return tuple(row[k] for k in ['m','L','K','n'])
def avg(r,k):return np.mean([z[k] for z in r]) if r else np.nan
def summarize(label,r):
    if not r: return None
    true=np.array([z['delta'] for z in r])
    m,L,K,n=which(r[0])
    assert all(which(z)==(m,L,K,n) for z in r)
    item=dict(subset=label,m=m,L=L,K=K,n=n,cells=len(r),harm=int(sum(true<0)),
              flat=int(sum(true==0)),improve=int(sum(true>0)),guaranteed=sum(z['guaranteed'] for z in r),
              margin=r[0]['margin'],mean=true.mean(),median_abs=np.median(abs(true)),max_abs=abs(true).max(),
              min=true.min(),max=true.max(),wrong_limit=sum(z['signed_mean']*z['delta']<0 for z in r))
    for name in methods:
        item[name+'_loss']=avg(r,name+'_loss')
        item[name+'_worst']=max(y[name+'_loss'] for y in r)
        item[name+'_wrong']=avg([z for z in r if z['delta']!=0],name+'_wrong')
    return item
def short(a):
    print('RESULT',a['subset'],*[f'{k}={a[k]}' for k in ('m','L','K','n','cells','harm','flat','improve','guaranteed','wrong_limit')],
          'margin, signed mean change, median absolute change, max absolute change (pp)',
          *[round(100*a[k],6) for k in ['margin','mean','median_abs','max_abs']],
          'opportunity loss (pp)',*[f"{k}={100*a[k+'_loss']:.6f}" for k in methods])

with run.phase('replay',total=len(panels),unit='panels') as p:
    for i,(panel,meta) in enumerate(panels.items(),1):
        y,q,names,S=verify_one(root,panel,meta)
        _,uid=np.unique(q,return_index=True)
        panel_rows=[]
        for name,s in zip(names,S):
            split=('math' if panel.startswith('MATH') else 'choice') if name in common else 'extra'
            tag=dict(panel=panel,scorer=name,split=split)
            sorted_y=by_rank(y,s)
            v=sorted_y.mean(0)
            vu=sorted_y[uid].mean(0)
            assert abs(v@curve_weights(100,16)-score_means(y,s))<1e-11
            profiles.append([v,vu])
            cell=dict(**tag,rows=len(y),unique=len(uid),ties=meta['ties'][name])
            for k in [1,2,4,8,12,16,24,32,48,64,96,128]:
                cell['A'+str(k)]=v@curve_weights(100,k)
                if k<=100:cell['S'+str(k)]=v@subset(100,k)
            data.append(cell)
            for d in grid:
                r=dict(**tag,**evaluate(v,d))
                rows.append(r)
                if which(r)==primary:
                    if name in common:panel_rows.append(r)
                    sensitivity.append(dict(**tag,**evaluate(vu,d)))
        summary=summarize(panel,panel_rows)
        short(summary)
        p.row('panelresults',panel=panel,cells=len(panel_rows),harm=summary['harm'],loss=100*summary['signed_loss'])
        p.step(i,loss=100*summary['signed_loss'])
    write_csv(out/'cells.csv',data)
    write_csv(out/'decisions.csv',rows)
    write_csv(out/'dedup.csv',sensitivity)
    np.savez_compressed(out/'profiles.npz',Y=np.array(profiles),panel=[z['panel'] for z in data],scorer=[z['scorer'] for z in data],split=[z['split'] for z in data])
with run.phase('summarize',total=1,unit='report') as p:
    total=[]
    for d in grid:
        key=which(d)
        rr=[r for r in rows if which(r)==key]
        assert len(rr)==182
        a=[r for r in rr if r['split']=='choice']
        b=[r for r in rr if r['split']=='math']
        assert len(a)==95 and len(b)==38
        slices={'primary':a,'math':b,'all':rr,'harm':[r for r in a if r['delta']<0],
                'benefit':[r for r in a if r['delta']>0],
                **{panel:[r for r in a+b if r['panel']==panel] for panel in panels}}
        if key==primary:slices['dedup']=[r for r in sensitivity if r['split']=='choice']
        for tag,sub in slices.items():
            if not sub:continue
            z=summarize(tag,sub)
            total.append(z)
            if (key==primary and tag not in panels) or (tag=='primary' and d['L']==d['m']):
                short(z)
            if key==primary and tag in ['primary','harm','benefit','all','math']:
                print('DETAIL',tag,json.dumps({k:(v if isinstance(v,str) else float(v)) for k,v in z.items()}))
        if key==primary:
            for r in sorted(a,key=lambda x:x['delta'])[:4]+sorted(a,key=lambda x:-x['delta'])[:4]:
                print('EXTREME',r['panel'],r['scorer'],r['base'],r['future'],r['delta'],r['signed_wrong'])
    write_csv(out/'summary.csv',total)
    for tag in ['choice','math','extra','all']:
        sel=[r for r in data if tag=='all' or r['split']==tag]
        for L,K in [(8,16),(8,32),(8,64),(16,32),(32,64)]:
            a=np.array([r[f'A{K}']-r[f'A{L}'] for r in sel])
            b=np.array([r[f'S{K}']-r[f'S{L}'] for r in sel])
            earlier=np.array([r[f'A{L}']-r[f'A{L//2}'] for r in sel])
            print('SENSITIVITY',tag,L,K,'n',len(a),'with decreases',int((a<0).sum()),
                  'without decreases',int((b<0).sum()),'sign changes',int((a*b<0).sum()),
                  'mean absolute drift',np.mean(abs(a-b)),'log trend conflicts',int((a*earlier<0).sum()))
    print('All checks passed for',len(rows),'design by panel by scorer decisions')
    p.step(1)
