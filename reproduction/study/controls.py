"""Conditioning, decisions and deployment at two reward thresholds."""
import csv
from decimal import Decimal
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
import numpy as np
import balanced
import conditional
import frontier as f
from logging_api import events
import pools as pl
import utility
from verify_blocks import groups

L, K, G, H = 8, 16, 4800, 150
DEPTHS = [16,24]
FILTERS = ['raw', 'fallback', 'uniform', 'prefix', 'hybrid']


def report(m, result=None):
    """Hard-capped estimators and the analytic mixed design at doubling."""
    if result is None:
        result = conditional.from_moments(m, G, H)
    r = utility.analyze(m, G=G, h=H)
    c, v, delta = m['c'], m['v'], m['delta']
    n = G//m['d']
    count = min(H,n)
    spare = min(count,n-count)
    single, paired = 2*spare, count-spare
    # The harmonic mean rule is designed from the worst-case variances.
    t = single/c**2 + paired/(.25*c)
    mix = ((single*(c*c-delta**2)/c**4+paired*(v-delta**2)/(.25*c)**2)/t**2)
    assert mix <= 1/t+1e-12
    return (dict(depth=m['d'], hybrid_mse=mix, hybrid_labels=single+paired*2*m['r'],
                 hybrid_bound=1/t, paired_bound=.25*c/count) | result | r)


def summaries(rows, kind, out, columns):
    part = [r for r in rows if r['domain']==kind]
    agg = []
    for d in DEPTHS:
        block = [r for r in part if r['depth']==d]
        row = dict(domain=kind, depth=d, cells=len(block))
        for col in columns:
            row[col] = np.mean([t[col] for t in block])
        row['positive_0'] = sum(t['delta']>0 for t in block)
        row['positive_05'] = sum(t['delta']>.005 for t in block)
        row['mle_prefix_vs_raw'] = sum(t['prefix_mse']<t['raw_mse']-1e-14 for t in block)
        row['uniform_worse_than_raw'] = sum(t['uniform_mse']>t['raw_mse']+1e-14 for t in block)
        print('CAP',kind,d,'n',len(block),*[f"{k}={row[k+'_mse']*1e5:.7f}/{row[k+'_labels']:.3f}" for k in FILTERS])
        print('NET',kind,d,*[f'{col}={v}' for col,v in row.items()
                             if col.startswith(('positive','certify','abstain','zero_','cost_','mle','uniform_worse'))])
        agg.append(row)
    print('RATIOS',kind,*[f"{k}={agg[1][k+'_mse']/agg[0][k+'_mse']:.6f}" for k in FILTERS])
    return agg


def brackets(source):
    cert = json.loads((source/'vote_certificates.json').read_text())
    checks = []
    for typ,d in cert.items():
        m,L0,K0,n,E = (d[k] for k in ('m','L','K','n','E'))
        a,b = f.coin_bounds(n,E-1)
        c,e = f.coin_bounds(n,E)
        assert Decimal(a) > Decimal('.05') >= Decimal(e)
        w = [d['C'],d['runs']]
        if typ == 'signed':
            low, high, _, _ = f.certify(m,L0,K0,E,*w)
            low *= Q(E-1,2*E)
            high /= 2
        else:
            low,high,_ = balanced.check(m,L0,K0,E,typ=='ordered',*w)
        assert low <= high
        print('CORRECTED',typ,float(low),float(high),'gap',float(high-low),'tails',a,e)
        checks.append(dict(rule=typ,n=n,E=E,lower=str(low),upper=str(high),
                           left=float(low),right=float(high),tail_left=a,tail_right=e))
        d.update(lower=float(low),upper=float(high),gap=float(high-low))
    pl.write_csv(Path('out/vote_brackets.csv'),checks)
    Path('out/certified_votes.json').write_text(json.dumps(cert,indent=2))


def main(code, pool, design, capped, diagnostic):
    job = events.progress(phase='audit',total=1,unit='certification',interval=0)
    brackets(diagnostic)
    conditional.test_enumeration()
    print('PREFIX independent tiny exact checks passed')
    panels, common, _ = pl.inputs(pool, design)
    ref = {(r['split'],r['panel'],r['scorer']):r for r in csv.DictReader((capped/'capped_cells.csv').open())
           if int(r['K'])==K and int(r['h'])==H and r['split'] in ('choice','code')}
    assert len(ref)==119
    job.step(1)
    rows = []
    checks = []
    with job.phase('policies',total=8,unit='panels') as stage:
        for i,(kind,panel,ids,fields) in enumerate(groups(code,pool,panels,common),1):
            for name,y,s,full in fields:
                old = ref[kind,panel,name]
                for d in DEPTHS:
                    ctrl = conditional.row(y,s,L,K,d,G,H)
                    m = dict(d=d,c=(K-L)/d,**{t:ctrl[t] for t in ['r','v','delta']})
                    entry = report(m, ctrl)
                    pref = 'split_' if d == K else 'signed_'
                    for a,b in [('raw_mse','mse'), ('fallback_mse','cond_mse'),
                                ('raw_labels','labels'),('fallback_labels','cond_labels'),('zero_loss','loss')]:
                        checks.append(abs(entry[a]-float(old[pref+b])))
                    rows.append(dict(domain=kind,panel=panel,scorer=name)|entry)
            print('PANEL',kind,panel,len(fields))
            stage.step(i)
        print('CAP_CHECKS',len(checks),'max_abs',max(checks))
        assert max(checks) < 1e-8
        pl.write_csv(Path('out/enhanced_cells.csv'),rows)
    with job.phase('summary', total=2, unit='domains') as stage:
        columns = [k for k in rows[0] if k not in ('domain','panel','scorer','depth')]
        allrows = []
        for i,kind in enumerate(('choice','code'),1):
            agg = summaries(rows,kind,Path('out'),columns)
            allrows.extend(agg)
            for rule in FILTERS:
                for a in agg:
                    stage.row('risks',population=kind+' '+str(a['depth'])+' '+rule,
                              mse=a[rule+'_mse']*1e5, labels=a[rule+'_labels'])
            stage.step(i)
        pl.write_csv(Path('out/enhanced_summary.csv'),allrows)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
