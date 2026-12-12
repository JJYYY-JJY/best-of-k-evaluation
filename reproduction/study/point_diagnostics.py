"""Evaluate per-population ambiguity, level-invariant tests and witness accuracy."""
import json
from math import lcm
from pathlib import Path
from fractions import Fraction as Q
import sys
import numpy as np
from logging_api import events
import pointwise as pw
import pools as pl
import frontier as f
from verify_blocks import groups
import balanced

TARGETS = [12, 16, 32, 64]
M, L, K, N = 8, 8, 16, 500


def exact_means(y, s, targets):
    n, size = y.shape
    o = np.argsort(s, axis=1, kind='stable')
    ss = np.take_along_axis(s, o, axis=1)
    labels = np.take_along_axis(y, o, axis=1).astype(np.int64)
    start = np.flatnonzero(np.column_stack([np.ones(n, bool), np.diff(ss, axis=1) != 0]))
    counts = np.add.reduceat(labels.ravel(), start)
    lengths = np.diff(np.r_[start, n*size])
    left = start % size
    table = np.zeros((size+1, size+1), dtype=np.int64)
    np.add.at(table, (left, lengths), counts)
    denom = lcm(*range(1, size+1))
    nz = [(int(i), int(i+w), int(table[i, w])*(denom//int(w)))
          for i, w in zip(*np.nonzero(table))]
    return {k: Q(sum(c*(b**k-a**k) for a, b, c in nz), n*denom*size**k) for k in targets}


def envelope(values):
    A = [values[j] for j in range(1, M+1)]
    roots = [pw.switches(A, high) for high in (False, True)]
    rows = []
    for k in TARGETS:
        a, b = pw.evaluate(roots[0], False, k)
        c, d = pw.evaluate(roots[1], True, k)
        base, truth = values[L], values[k]
        width = f.width(M, k)
        assert b < truth < c and c-b <= width and b <= c
        # Ensure that every sign classification is decided by the brackets.
        assert (a > base or b < base) and (c > base or d < base)
        sign = 1 if a > base else (-1 if d < base else 0)
        rows.append(dict(K=k, A8=float(base), truth=float(truth-base),
                         lo=float(a-base), hi=float(d-base), identified=sign,
                         width=float(d-a), max_width=float(width), relative=float((d-a)/width),
                         certified_error=float(max(b-a, d-c)),
                         fractional=(float((truth-a)/(d-a)))))
    return rows, dict(A=[str(x) for x in A], switches=roots,
                      targets={str(k): str(values[k]) for k in TARGETS})


def votes(z, delta, rules):
    rows = []
    for rule, c in rules.items():
        s = np.abs(c).sum()
        mean = (2*z-1)@c/s
        err = float(f.err(N, mean*np.sign(delta)))
        loss = abs(delta)*err
        rows.append(dict(rule=rule, delta=delta, vote=mean, biased=int(mean*delta < 0),
                         wrong=err, loss=loss))
    return rows


def main(code, pool, design):
    job = events.progress(phase='setup', total=1, unit='design set', interval=0)
    panels, common, grid = pl.inputs(pool, design)
    tests = dict(signed=next(w for w in grid if (w['m'], w['L'], w['K'], w['n']) == (M, L, K, N)))
    for key, upward in [('invariant', False), ('ordered', True)]:
        tests[key] = balanced.fit(M, L, K, N, upward)
    output = Path('out')
    (output/'vote_certificates.json').write_text(json.dumps(tests, indent=2))
    rules = {k: np.array(t['C'])/t['denom'] for k, t in tests.items()}
    for k, w in tests.items():
        print('TEST', k, 'interval', w['lower'], w['upper'], 'shift', rules[k].sum(),
              'C', w['C'], 'residual_half', w['bias'])
    for f0 in (.3, .7):
        z = f0+.2*np.arange(1., M+1)/(M+1)
        print('LINEAR', f0, votes(z, .2*(K/(K+1)-L/(L+1)), rules))
    # Known extremal flat case, including asymmetric even and odd dimensions.
    for m in range(1, 13):
        case = pw.interval([Q(1, 2)]*m, [m+1, 2*m, 64])
        for k, ((a, b), (c, d)) in case.items():
            w = f.width(m, k)
            assert a <= (1-w)/2 <= b <= c <= (1+w)/2 <= d
    job.step(1)
    cases, polarities, witnesses = [], [], []
    with job.phase('curves', total=8, unit='panels') as stage:
        for i, (kind, panel, keys, fields) in enumerate(groups(code, pool, panels, common), 1):
            for name, y, s, _ in fields:
                cell = dict(domain=kind, panel=panel, scorer=name)
                data = exact_means(y, s, list(range(1, M+1))+TARGETS)
                v = pl.by_rank(y, s).mean(axis=0)
                for k, a in data.items():
                    assert abs(float(a)-v@pl.curve_weights(len(v), k)) < 1e-12
                rows, evidence = envelope(data)
                cases.extend([cell | r for r in rows])
                witnesses.append(cell | evidence)
                vrows = votes(pl.means(v, M), float(data[K]-data[L]), rules)
                polarities.extend([cell | r for r in vrows])
            print('PROCESSED', kind, panel, len(fields), len(keys))
            stage.step(i)
        assert len(witnesses) == 119
        pl.write_csv(output/'pointwise.csv', cases)
        pl.write_csv(output/'ballots.csv', polarities)
        (output/'curve_certificates.json').write_text(json.dumps(dict(bits=pw.BITS, cells=witnesses)))
    with job.phase('results', total=2, unit='domains') as stage:
        summaries, votesumm = [], []
        for i, kind in enumerate(('choice', 'code'), 1):
            for k in TARGETS:
                r = [x for x in cases if x['domain'] == kind and x['K'] == k]
                z = np.array([x['identified'] for x in r])
                t = np.array([x['truth'] for x in r])
                w = np.array([x['width'] for x in r])
                rel = np.array([x['relative'] for x in r])
                frac = np.array([x['fractional'] for x in r])
                assert np.all(z*t >= 0)
                d = dict(domain=kind, K=k, cells=len(r), pos=sum(t > 0), neg=sum(t < 0),
                         up=sum(z > 0), down=sum(z < 0), ambiguous=sum(z == 0),
                         median_width=np.median(w), worst_width=r[0]['max_width'],
                         relative=np.median(rel), min_relative=min(rel), max_relative=max(rel),
                         median_location=np.median(frac), max_error=max(x['certified_error'] for x in r))
                print('BOUNDS', *[str(key)+'='+str(value) for key, value in d.items()])
                summaries.append(d)
                stage.row('bounds', setting=kind+' '+str(k), resolved=float(np.mean(z != 0)),
                          size=d['median_width'])
            for rule in rules:
                r = [x for x in polarities if x['domain'] == kind and x['rule'] == rule]
                d = dict(domain=kind, rule=rule, cells=len(r), misdirected=sum(a['biased'] for a in r),
                         wrong=np.mean([a['wrong'] for a in r]), loss=np.mean([a['loss'] for a in r]))
                print('VOTES', *[str(key)+'='+str(value) for key, value in d.items()])
                votesumm.append(d)
            stage.step(i, resolved=sum(x['up']+x['down'] for x in summaries if x['K'] == 16)
                       /sum(x['cells'] for x in summaries if x['K'] == 16))
        pl.write_csv(output/'pointwise_summary.csv', summaries)
        pl.write_csv(output/'ballot_summary.csv', votesumm)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
