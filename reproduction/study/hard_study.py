"""Compare capped protocols on the two independently sourced collections."""
from pathlib import Path
import csv,sys
import numpy as np
import pools as pl
import hard
import capcheck
import rawcheck
import ties
from logging_api import events

def code_panels(root):
    ledger=root/'code_manifest.csv'
    assert pl.digest(ledger.read_bytes())=='c127f9e95f446b061761c5a932d74527f05267909ed22bd72e40044fc8964143'
    seen=set()
    for info in csv.DictReader(ledger.open()):
        cell=info['cell']
        a=np.load(root/(cell+'.npz'),allow_pickle=False)
        y,s,keep=a['y'],a['s'],a['missing']==0
        assert pl.digest(y.tobytes())==info['label_hash'] and pl.digest(s.tobytes())==info['score_hash']
        assert keep.sum()==int(info['complete'])
        b=info['benchmark']
        yield y,s,dict(panel=b,scorer=cell,split='code'),b not in seen
        seen.add(b)
        if keep.any(): yield y[keep],s[keep],dict(panel=b,scorer=cell,split='complete'),False

def all_panels(root,designs):
    panels,common,grid=pl.inputs(root,designs)
    for panel,meta in panels.items():
        y,q,names,S=pl.verify_one(root,panel,meta)
        for name,s in zip(names,S):
            split=('math' if panel.startswith('MATH') else 'choice') if name in common else 'extra'
            yield y,s,dict(panel=panel,scorer=name,split=split),(panel,name) in rawcheck.CELLS and split=='choice'

def simulate(y,s,meta,rr,h,seed,count=4096):
    samples=capcheck.simulate(y,s,8,np.random.default_rng(seed),count=count,t=300,h=h)
    out=[]
    r,=[r for r in rr if r['K']==16 and r['h']==h]
    delta=r['delta']
    for name,X in samples.items():
        ex=X[:,0];cost=X[:,1]*2
        assert cost.max()<=2*h
        err=np.where(ex==0,.5,(ex*np.sign(delta)<0).astype(float))
        values=np.array([ex,(ex-delta)**2,err,cost])
        expected=np.array([delta,r[name+'_mse'],r[name+'_wrong'],r[name+'_labels']])
        se=values.std(1,ddof=1)/np.sqrt(count)
        # The realized cost can have zero sample variance near a binding cap.
        z=np.abs(values.mean(1)-expected)/np.maximum(se,[1e-12,1e-12,1e-6,2/count])
        print('SIM',meta['panel'],name,h,'observed',values.mean(1).tolist(),'expected',expected.tolist(),'z',z.tolist())
        out.append(dict(**meta,method=name,h=h,count=count,zmax=z.max(),zavg=z.mean()))
    return out

def summary(rr):
    avg=lambda k:float(np.mean([x[k] for x in rr]))
    z=dict(count=len(rr),positive=sum(x['delta']>1e-13 for x in rr),delta=avg('delta'))
    for key in ['mse','wrong','loss','labels','cond_mse','cond_labels']:
        x,y=['split_'+key,'signed_'+key]
        z.update({x:avg(x),y:avg(y),key+'_wins':sum(int(r[y]<r[x]-1e-13) for r in rr)})
        if 'mse' in key:
            ratio=[r[y]/r[x] for r in rr if r[x]>1e-15]
            z.update({key+'_ratio':avg(y)/avg(x),key+'_min':min(ratio),key+'_max':max(ratio)})
    z['cond_v_plain']=z['signed_cond_mse']/z['split_mse']
    return z

def main(croot,wroot,designs):
    out=Path('out')
    job=events.progress(phase='cells',total=230,unit='configurations',interval=0)
    data=[];checks=[];panel_stats={}
    cases=list(code_panels(croot))+list(all_panels(wroot,designs))
    assert len(cases)==230
    for i,(y,s,meta,check) in enumerate(cases,1):
        panel=hard.Panel(y,s)
        rows=[]
        for L in (8,4,16,32):
            rr,r0,r1=hard.compare(panel,L,2*L,300,[150,30,75,200,300])
            if L==8:
                # Compare to an independently generated joint order-statistic calculation.
                delta,C,r,rp,q,qp=ties.quantities(panel.Y,s,L)
                assert abs(r-rr[0]['split_r'])<1e-11 and abs(q/2-rr[0]['split_v'])<1e-11
                assert abs(delta-rr[0]['delta'])<1e-11
                panel_stats['c'+str(i)]=np.array([r0,r1])
            rows.extend(rr)
        if check:
            for h in (150,30):
                checks+=simulate(y,s,meta,rows,h,808173+1000*i+h)
        z=rows[0]
        ratio=z['signed_mse']/z['split_mse']
        print('HCELL',i,meta['split'],meta['panel'],meta['scorer'],'change',z['delta'],'ratio',ratio,
              'both_cond',z['signed_cond_mse']/z['split_cond_mse'],'losses',z['split_loss'],z['signed_loss'])
        data.extend(dict(index=i,**meta,**r) for r in rows)
        job.step(i,relative=ratio)
    pl.write_csv(out/'capped_cells.csv',data)
    np.savez_compressed(out/'case_stats.npz',**panel_stats)
    pl.write_csv(out/'capped_checks.csv',checks)
    with job.phase('summary',total=1,unit='report') as phase:
        agg=[]
        for subset in ['choice','code','complete','math','extra']+sorted(set(r['panel'] for r in data if r['split'] in ('choice','code'))):
            sub=[r for r in data if r['split']==subset or (r['panel']==subset and r['split'] in ('choice','code'))]
            for k in (16,8,32,64):
                for h in (150,30,75,200,300):
                    rr=[r for r in sub if r['K']==k and r['h']==h]
                    a=dict(subset=subset,K=k,h=h,**summary(rr))
                    agg.append(a)
                    if k==16 and h==150:
                        print('MAIN',a)
                        phase.row('groups',subset=subset,ratio=a['mse_ratio'])
                    elif subset in ['choice','code'] and (k==16 or h==150):
                        print('OTHER',subset,'K',k,'h',h,'ratio',a['mse_ratio'],'loss',a['split_loss'],a['signed_loss'],
                            'both_cond',a['cond_mse_ratio'],'cond_v_plain',a['cond_v_plain'])
        pl.write_csv(out/'capped_summary.csv',agg)
        print('VERIFIED',len(data),'comparisons including sensitivity sets.',len(checks),
              'Monte Carlo arms, max absolute standard errors',max(z['zmax'] for z in checks),'episodes',sum(z['count'] for z in checks))
        assert len(checks)==24 and max(z['zmax'] for z in checks)<6
        phase.step(1,ratio=agg[0]['mse_ratio'])
if __name__=='__main__': main(*map(Path,sys.argv[1:]))
