"""Model-free validation of the two central theorems and test designs."""
from pathlib import Path
import csv, json, platform, sys, unittest
from decimal import Decimal
from fractions import Fraction
import numpy as np
import scipy
import frontier as f
from ordered_exact import check
from logging_api import events

out=Path('out')
run=events.progress(phase='setup',total=1,unit='suite',interval=0)
print('Versions',sys.version.split()[0],np.__version__,scipy.__version__,platform.machine())
suite=unittest.defaultTestLoader.loadTestsFromName('test_ordered_exact')
if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():raise RuntimeError('Exact fixture tests failed')
for n in [500,2000,8000]:
    E=f.coin_eps(n)
    err=f.coin_bounds(n,E)
    prev=f.coin_bounds(n,E-1)
    assert Decimal(err[1])<=Decimal('.05')<Decimal(prev[0])
    assert abs(f.err(n,E/f.EPS)-float(err[1]))<1e-12
    print('Coin cutoff',n,E,'/',f.EPS,'error',err,'previous',prev)
run.step(1)
with run.phase('identities',total=12,unit='depths') as p:
    checks=[]
    for m in range(1,13):
        row=check(m)
        assert f.width(m,m+1)==Fraction(m+1,4**m)
        checks.append(row)
        p.step(m,words=row['words'])
        print('Exact',json.dumps(row))
    (out/'words.json').write_text(json.dumps(checks,indent=1))
    print('TOTAL words',sum(c['words'] for c in checks),'odd products',sum(c['odd_products'] for c in checks))
    for m in [2,4,8,16,32]:
        for K in sorted({m+1,2*m,4*m,8*m,16*m,m*m,2*m*m}):
            w=float(f.width(m,K))
            x=np.cos(np.arange(1,m+1)*np.pi/(2*(m+1)))**(2*K)
            assert abs(w-(1+2*np.sum((-1.)**np.arange(1,m+1)*x)))<2e-12
            print('WIDTH',m,K,'gap',f'{w:.12g}','low/high',.5-.5*w,.5+.5*w)
grid=list(f.specs())
with run.phase('design',total=len(grid),unit='designs') as p:
    designs=[]
    for i,(m,L,K,n) in enumerate(grid,1):
        r=f.solve(m,L,K,n)
        designs.append(r)
        print('TEST',' '.join(f'{k}={z:.10g}' for k,z in r.items() if k not in ('runs','C','grid','denom','eps_denom')))
        tag=f'{m}:{L}:{K}:{n}'
        if n==2000 and L==m:
            p.row('frontiers',design=tag,margin=r['upper'],gap=r['gap'])
        p.step(i,margin=r['upper'],gap=r['gap'])
        if m in (8,16) and L==m and K in (2*m,4*m) and n in (500,2000):
            print('COEFFICIENTS',tag,np.round(np.array(r['C'])/f.COEF,7).tolist())
    print('DESIGNS',len(grid),'max gap',max(r['gap'] for r in designs),'max amplification',max(r['amp'] for r in designs))
    (out/'frontiers.json').write_text(json.dumps(designs,indent=1))
    with (out/'frontiers.csv').open('w') as h:
        cols=[k for k in designs[0] if k not in ('runs','C','grid','denom','eps_denom')]
        w=csv.DictWriter(h,fieldnames=cols,extrasaction='ignore')
        w.writeheader()
        w.writerows(designs)
    print('DONE: full dual step functions and integer coefficient witnesses exported.')
