"""Prompt identity sensitivity and independent verification of every pooled word witness."""
import csv
import json
import time
from math import comb
from fractions import Fraction as Q
from pathlib import Path
import sys
import numpy as np
from logging_api import events
import crossword
import known_prompt as kp
import pools as pl
import word_certificate as wc
from word_search import wordlaw, rank_arrays, weights
from verify_blocks import groups

def check_witnesses(label, score, name, meta, archive):
    y, e = rank_arrays(label, score)
    p = crossword.compute(y, e)
    assert np.array_equal(p, wordlaw(y, e))
    total = len(y)
    saving = archive/'witnesses'/(name+'.json')
    claim = lambda z: int(meta[z])
    if not saving.is_file():
        assert not any(claim(k) for k in ['robust','finite','exact','exact_robust'])
        return [], total, None
    checks = []
    curve = None
    for typ, w in json.loads(saving.read_bytes()).items():
        plan = w['plan']
        z, rows, u = wc.unpack(y, e, plan)
        alt = crossword.compute(z, e[rows])
        assert np.array_equal(alt, wordlaw(z, e[rows]))
        total += len(rows)
        # Recheck every matrix product bounding an implicit inverse using
        # Python arbitrary-size integers in place of the original C++ check.
        d = wc.verify(label, score, plan, k=kp.K, nlogs=500, strict=True, keep_extra=True)
        assert d['opposite'] > 0
        assert (typ == 'exact') == bool(plan['basis'])
        assert abs(float(d['initial'])-float(meta['initial'])) < 1e-12
        assert abs(d['opposite']-Q(w['bounds']['opposite'])) < Q(1, 10**10)
        if typ == 'exact':
            assert d['minimax_lower'] == Q(1, 2) and d['shift8'] == 0
        tight = d['minimax_lower'] >= kp.MIN_ERR
        solid = min(abs(d['initial']),d['opposite']) >= kp.TARGET
        checks.append(dict(key=name, mode=typ, certified=int(tight), robust=int(solid and tight),
                           participants=len(set(rows)), variants=len(rows),
                           **{k:float(v) for k,v in d.items()}))
        if name == 'w001' and typ == 'exact':
            curve = []
            for k in range(1, 65):
                m = weights(e, k)
                a = (m*y).sum(1)
                b = (m[rows]*z).sum(1)
                q = np.asarray(u)/wc.DEN
                v = a.mean()
                target = v+q@(b-a[rows])/len(y)
                rad = float(len(plan['basis'])*d['weight_radius']/len(y))
                # Corrected mixture matches all short means by construction.
                if k <= 8:
                    assert abs(target-v) <= rad+1e-12
                    target = v
                curve.append(dict(K=k,reference=v,alternative=target,correction=rad))
            print('ILLUSTRATION',meta['panel'],meta['scorer'],[curve[k-1] for k in (1,8,16,32,64)])
    for key, mode, fld in [('exact','exact','certified'),('exact_robust','exact','robust'),
                           ('finite',None,'certified'), ('robust',None,'robust')]:
        assert claim(key) == int(any(c[fld] and (not mode or c['mode']==mode) for c in checks))
    return checks, total, curve


def main(code, pool, design, wordroot):
    job = events.progress(phase='setup', total=1, unit='independent engine', interval=0)
    crossword._self_test()
    panels, common, _ = pl.inputs(pool, design)
    cases = [(kind, panel, name, y, s) for kind, panel, _, fields in groups(code, pool, panels, common)
             for name, y, s, _ in fields]
    ref = list(csv.DictReader((wordroot/'word_cells.csv').open()))
    out = Path('out')
    (out/'deterministic').mkdir(exist_ok=True)
    exact_rows, allrows, summaries = [], [], []
    assert len(cases) == len(ref) == 119
    job.step(1)
    configs = 0
    with job.phase('audit', total=119, unit='configurations') as stage:
        for i, ((kind, panel, name, y, s), meta) in enumerate(zip(cases, ref), 1):
            key = meta['key']
            assert [kind,panel,name] == [meta['domain'],meta['panel'],meta['scorer']]
            checks, n, curve = check_witnesses(y, s, key, meta, wordroot)
            if curve is not None:
                pl.write_csv(out/'exact_example.csv', curve)
            exact_rows.extend([dict(domain=kind, panel=panel, scorer=name) | r for r in checks])
            configs += n
            stage.step(i, checked=configs)
        assert (out/'exact_example.csv').is_file()
        pl.write_csv(out/'witness_check.csv', exact_rows)
        print('RECHECKED',len(cases), 'configurations', len(exact_rows), 'witnesses',
              configs, 'rows', configs*256, 'integer word counts')
    with job.phase('identity', total=119, unit='configurations') as stage:
        hits = 0
        for i, ((kind, panel, name, y, s), meta) in enumerate(zip(cases, ref), 1):
            t = time.monotonic()
            key = meta['key']
            cells, plans = kp.cell(y, s)
            assert abs(float(meta['initial'])-cells[0]['initial']) < 1e-11
            (out/'deterministic'/(key+'.json')).write_text(json.dumps(plans, separators=(',', ':')))
            allrows.extend([dict(domain=kind, panel=panel, scorer=name, key=key) | r for r in cells])
            print('OBSERVE',key, panel, name, 'secs', time.monotonic()-t,
                  'changes', cells[0]['initial'],cells[0]['alternate'],
                  'opposites', [c['opposite'] for c in cells], 'error_floor',cells[0]['risk'])
            hits += cells[0]['reversal']
            stage.step(i, identity_count=hits)
        pl.write_csv(out/'observed_cells.csv', allrows)
    with job.phase('results', total=2, unit='domains') as stage:
        for i, kind in enumerate(['choice', 'code'], 1):
            for m in kp.SIZES:
                rows = [c for c in allrows if c['nlogs'] == m and c['domain'] == kind]
                for group in ['all']+sorted(set(c['panel'] for c in rows)):
                    r = [c for c in rows if group == 'all' or c['panel']==group]
                    vals = [c for c in r if c['reversal']]
                    median = lambda a: np.median(a) if len(a) else None
                    d = dict(domain=kind,panel=group,nlogs=m,cells=len(r),
                             reversal=len(vals),robust=sum(c['robust'] for c in r),
                             census=sum(c['census'] for c in r),
                             worst_error=min([c['risk'] for c in vals],default=None),
                             median_gap=median([abs(c['initial'])+c['opposite'] for c in vals]),
                             median_changed=median([c['changed']/c['q'] for c in vals]),
                             min_opp=min([c['opposite'] for c in vals],default=None))
                    print('KNOWN',d)
                    summaries.append(d)
                    if group=='all':
                        stage.row('directions', setting=kind+' '+str(m), reversals=len(vals), robust=d['robust'])
            stage.step(i)
        pl.write_csv(out/'observed_summary.csv', summaries)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
