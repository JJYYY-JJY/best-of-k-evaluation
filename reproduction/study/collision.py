"""How sensitive are reversals to disclosure of raw scores and candidate IDs?"""
import json
import math
import sys
from pathlib import Path
from functools import lru_cache
from itertools import product
from fractions import Fraction as F

import numpy as np
import pools
from logging_api import events
from verify_blocks import groups
from ranked_mean import value
from word_search import rank_arrays
from rowmenu import menu

H, M, K = 100, 8, 64
SIZES = (100, 500, 2000)
ERR = F(2,5)
MARGIN = F(1,200)


@lru_cache(None)
def detection(q, n, b, h=H, m=M):
    """Numerator of seeing the center and at least one leaf in all visits to one row."""
    assert 0 <= b < h
    avoid = lambda t: ((q-1)*h**m+(h-t)**m)**n
    return avoid(0)-avoid(1)-avoid(b)+avoid(1+b)


@lru_cache(None)
def fixed(q,n,R,h=H,m=M):
    """Numerator of avoiding R moved centers on R different rows."""
    return ((q-R)*h**m+R*(h-1)**m)**n


@lru_cache(None)
def limits(q,n):
    den = fixed(q,n,0)
    lo,hi = 0,q+1
    while hi-lo>1:
        k = (lo+hi)//2
        if 5*fixed(q,n,k) >= 4*den:
            lo = k
        else:
            hi = k
    loss = [detection(q,n,b)/den for b in range(H)]
    assert all(a <= b for a,b in zip(loss,loss[1:]))
    return lo, np.asarray(loss)


def tiny():
    # Repeated visits to a question, including when the center and leaf
    # are seen on separate visits and when different IDs get repeated.
    for q,n,h,m,b in [(2,2,4,2,1),(2,3,3,1,2),(1,2,3,3,2)]:
        yes = none = 0
        possible = list(product(range(q),product(range(h), repeat=m)))
        for seq in product(possible, repeat=n):
            seen = {i for x,j in seq if x == 0 for i in j}
            yes += int(0 in seen and bool(seen & set(range(1,b+1))))
            none += int(all(0 not in j for x,j in seq))
        assert yes == detection(q,n,b,h,m) and none == fixed(q,n,q,h,m)
    print('Brute-force exposure and discordance checks passed')


def select(gain, q, n):
    """Search, not a proof of optimality. First use literal fixed arrays."""
    limit, cost = limits(q,n)
    r = np.arange(q)
    top = np.argmax(gain, axis=1)
    margin = gain[r,top]
    exact = np.zeros(q,dtype=int)
    order = np.argsort(-margin,kind='stable')[:limit]
    exact[order] = top[order]
    # Unknown increasing calibration. Fractional knapsack via a Lagrange
    # price per detection probability, then integer choices with greedy fill.
    c = .2-1.e-12
    lb,ub = 0.,2./cost[1]
    picked = np.zeros(q,dtype=int)
    if cost[top].sum() <= c:
        picked = top.copy()
    else:
        for t in range(35):
            x = (lb+ub)/2
            a = np.argmax(gain - x*cost, axis=1)
            if cost[a].sum() > c:
                lb = x
            else:
                picked,ub = a,x
        # Optional extra movement in each row within the remaining slack.
        while True:
            budget = c-cost[picked].sum()
            possible = cost[None,:] <= (budget+cost[picked])[:,None]
            dt = np.where(possible, gain-gain[r,picked,None], 0.)
            i,j = np.unravel_index(np.argmax(dt),dt.shape)
            if dt[i,j] < 1e-14:
                break
            picked[i] = j
    # A fixed-table lower bound applies to the composite problem too.
    if gain[r,picked].sum() < gain[r,exact].sum():
        picked = exact.copy()
    return dict(fixed=exact, calibrated_unknown=picked)


def contrast(y, scores):
    z,e = rank_arrays(y,scores)
    a = value(z,e,M)
    return value(z,e,K)-a, a


def recheck(y,s,plan,n,mode):
    """Reconstruct each permutation and every changed pair using integer ranks."""
    q = len(y)
    changed = set()
    dest = np.empty(s.shape, int)
    for row in range(q):
        dest[row] = 2*np.unique(s[row],return_inverse=True)[1]
    reference = dest.copy()
    edges = 0
    d = 0
    for row,pos,target,b in plan:
        assert row not in changed and 0<=row<q and 0<=pos<H
        changed.add(row)
        old = reference[row]
        assert -1 <= target <= int(old.max())+1
        dest[row,pos] = target
        comp = np.sign(old[pos]-old) != np.sign(target-dest[row])
        assert b == int(comp.sum()) and 1<=b<H
        edges += b
        d += detection(q,n,b)
    z, a = contrast(y,reference)
    alt, a_alt = contrast(y,dest)
    assert z != 0
    den = fixed(q,n,0)
    minimum = fixed(q,n,len(plan))
    if mode=='calibrated_unknown':
        minimum = max(minimum,den-d)
    assert 5*minimum >= 4*den
    return dict(changed=len(plan), discordances=edges, original=float(z),
                alternate=float(alt), move=float(abs(z-alt)), shift8=float(a_alt-a),
                reversal=int(z*alt<0), robust=int(z*alt<0 and min(abs(z),abs(alt))>=MARGIN),
                risk=minimum/(2*den))


def evaluate(y,s,key,output):
    q = len(y)
    delta,_ = contrast(y,s)
    sign = 1 if delta>0 else -1
    gain, idx, tgt = menu(y,s,sign)
    assert gain.shape==idx.shape==tgt.shape==(q,H)
    assert np.isfinite(gain).all() and gain.min() >= -1.e-12
    out, plans = [], {}
    for n in SIZES:
        for mode,p in select(gain,q,n).items():
            plan = [[int(i),int(idx[i,p[i]]),int(tgt[i,p[i]]),int(p[i])] for i in np.flatnonzero(p)]
            expected = sum(gain[i,j] for i,j in enumerate(p))/q
            row = recheck(y,s,plan,n,mode)
            assert abs(row['original']-float(delta)) < 1e-13
            assert abs(sign*(row['original']-row['alternate'])-expected) < 1e-11
            out.append(dict(key=key,q=q,mode=mode,nlogs=n,**row))
            plans[mode+'_'+str(n)] = plan
    (output/(key+'.json')).write_text(json.dumps(plans,separators=(',',':')))
    return out


def compare_pooled(cells, wordroot, root):
    """Validate the reference point of the information ladder, offline."""
    import check_word
    kind,panel,name,y,s = cells[0]
    assert (kind,panel,name) == ('choice','GPQA_8B','ArmorRM_scores')
    z,e = rank_arrays(y,s)
    rows = lambda t: [''.join(map(str,row)) for row in t.astype(int)]
    plan = json.loads((wordroot/'witnesses/w001.json').read_bytes())['exact']['plan']
    dump = dict(y=rows(z),ends=rows(e),plan=plan)
    (root/'witness.json').write_text(json.dumps(dump,separators=(',',':'))+'\n')
    result = check_word.verify(dump,include_words=True)
    print('CHECKED REFERENCE', result['matched_words'], result['variants'], result['display_rounded'])
    (root/'witness_proof.json').write_text(json.dumps(result,indent=2)+'\n')


def main(code, pool, design, wordroot):
    job = events.progress(phase='setup',total=1,unit='input verification',interval=0)
    tiny()
    panels,common,_ = pools.inputs(pool,design)
    cells = [(kind,panel,name,y,s) for kind,panel,_,fields in groups(code,pool,panels,common)
             for name,y,s,_ in fields]
    assert len(cells)==119
    root=Path('out')
    path=root/'single_changes'
    path.mkdir(exist_ok=True)
    compare_pooled(cells,wordroot,root)
    job.step(1)
    allrows,summary=[],[]
    with job.phase('search',total=len(cells),unit='configurations') as stage:
        for i,(kind,panel,name,y,s) in enumerate(cells,1):
            rows = evaluate(y,s,'w%03d'%i,path)
            print('SCORES',kind,panel,name,'initial',rows[0]['original'],
                  'alternatives',*[r['alternate'] for r in rows])
            allrows.extend([dict(domain=kind,panel=panel,scorer=name)|r for r in rows])
            stage.step(i)
    pools.write_csv(root/'collision_cells.csv',allrows)
    with job.phase('results',total=2,unit='domains') as stage:
        for i,kind in enumerate(['choice','code'],1):
            for mode in ['fixed','calibrated_unknown']:
                for n in SIZES:
                    x = [r for r in allrows if r['domain']==kind and r['mode']==mode and r['nlogs']==n]
                    active = [r for r in x if r['reversal']]
                    item = dict(domain=kind,mode=mode,nlogs=n,cells=len(x),reversal=len(active),
                                robust=sum(r['robust'] for r in x),max_shift=max(r['move'] for r in x),
                                median_shift=float(np.median([r['move'] for r in x])),
                                median_changed=float(np.median([r['changed'] for r in x])),
                                max_changed=max(r['changed'] for r in x),
                                worst_risk=min([r['risk'] for r in active],default=None))
                    print('RAW',item)
                    summary.append(item)
                    stage.row('ambiguities',setting=kind+' '+mode+' '+str(n),
                              reversals=len(active),substantial=item['robust'])
            stage.step(i)
    pools.write_csv(root/'collision_summary.csv',summary)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
