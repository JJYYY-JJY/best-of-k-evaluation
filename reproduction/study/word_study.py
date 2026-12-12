"""Run a fixed, certificate-first search on 119 empirical populations."""
import json
from pathlib import Path
import sys
import time
from fractions import Fraction as Q
import numpy as np
from logging_api import events
import pools as pl
from verify_blocks import groups
from word_search import Library
from word_certificate import propose, verify

K, NL, FLOOR, TARGET = 64, 500, Q(1, 200), Q(2, 5)


def screen(y, s, out, key):
    lib = Library(y, s)
    lib.prepare()
    details, x = lib.optimize(K)
    result = dict(rank=lib.rank, mutable=int(sum(lib.sizes > 0)), proposals=len(lib.row),
                  initial=float(details['initial']), solved=int(x is not None),
                  opt=details['alternative'], exact=0, finite=0, robust=0, exact_robust=0,
                  opposite=None, error_floor=None, weight_rad=None, retained=None,
                  depth32_joint=0, shift8=None, approx_attempt=0, mode='none')
    name = None
    options = {}
    def add(x, exact):
        if x is None or not np.any(x > 1e-8):
            return
        try:
            proposal = propose(lib, x, exact=exact)
            a = verify(y, s, proposal, k=K, nlogs=NL, keep_extra=True)
        except (ArithmeticError, np.linalg.LinAlgError) as error:
            print('DIAGNOSIS', key, repr(error))
            return
        assert abs(float(a['initial'])-details['initial']) < 1e-11
        if a['opposite'] <= 0:
            return
        typ = 'exact' if exact else 'finite'
        if typ in options:
            key_fn = lambda b: (b['minimax_lower'] >= TARGET, b['opposite'] >= FLOOR, b['minimax_lower'])
            if key_fn(a) <= key_fn(options[typ][0]):
                return
        options[typ] = [a, proposal]
        print('CHECKED', key, typ, 'opposite', float(a['opposite']),
              'risk_bound', float(a['minimax_lower']), 'correction', float(a['weight_radius']),
              'shift8', float(a['shift8']), 'also32', float(a['32_opposite']))
        if a['minimax_lower'] >= TARGET:
            result['finite'] = 1
            robust = int(min(abs(a['initial']), a['opposite']) >= FLOOR)
            result['robust'] = max(result['robust'], robust)
            if exact:
                result.update(exact=1, exact_robust=robust, depth32_joint=int(a['32_opposite'] > 0))
    if details['opposite']:
        add(x, True)
        if not result['exact']:
            add(x, False)
    if not result['finite'] or (not result['robust'] and abs(result['initial']) >= float(FLOOR)):
        result['approx_attempt'] = 1
        add(lib.approximate(K, margin=.00501), False)
    if options:
        name = 'exact' if 'exact' in options else 'finite'
        a, proposal = options[name]
        result.update(mode=name, opposite=float(a['opposite']), error_floor=float(a['minimax_lower']),
                      weight_rad=float(a['weight_radius']), retained=len(proposal['components']),
                      shift8=float(a['shift8']))
        # Save dyadic masses and permutations, no texts, raw scores or labels.
        witnesses = {m: dict(plan=v, bounds={k: str(x) for k, x in t.items()}) for m, (t, v) in options.items()}
        (out/(key+'.json')).write_text(json.dumps(witnesses, separators=(',', ':')))
    return result


def main(code, pool, design):
    start = time.monotonic()
    job = events.progress(phase='setup', total=1, unit='library', interval=0)
    panels, common, _ = pl.inputs(pool, design)
    out = Path('out')
    (out/'witnesses').mkdir(exist_ok=True)
    cases = [(kind, panel, name, y, s) for kind, panel, _, fields in groups(code, pool, panels, common)
             for name, y, s, _ in fields]
    assert len(cases) == 119
    job.step(1)
    rows = []
    with job.phase('comparisons', total=len(cases), unit='configurations') as stage:
        for ix, (kind, panel, name, y, s) in enumerate(cases, 1):
            key = 'w%03d' % ix
            started = time.monotonic()
            print('BEGIN', key, kind, panel, name)
            r = screen(y, s, out/'witnesses', key)
            rows.append(dict(domain=kind, panel=panel, scorer=name, key=key, n=len(y),
                             elapsed=time.monotonic()-started) | r)
            pl.write_csv(out/'word_cells.csv', rows)
            print('RESULT', key, json.dumps(rows[-1]))
            stage.step(ix, exact_count=sum(x['exact'] for x in rows),
                       finite_count=sum(x['finite'] for x in rows))
    with job.phase('results', total=2, unit='domains') as stage:
        summaries = []
        for i, kind in enumerate(['choice', 'code'], 1):
            sub = [r for r in rows if r['domain'] == kind]
            exact = [r for r in sub if r['exact']]
            d = dict(domain=kind, cells=len(sub),
                     **{key: sum(r[key] for r in sub) for key in
                        ('solved', 'exact', 'finite', 'robust', 'exact_robust', 'depth32_joint', 'approx_attempt')},
                     median_exact_span=np.median([abs(r['initial'])+r['opposite'] for r in exact]) if exact else None,
                     max_correction=max([r['weight_rad'] for r in exact], default=0.))
            summaries.append(d)
            print('DOMAIN', d)
            stage.row('counts', domain=kind, exact_count=d['exact'], finite_count=d['finite'], robust=d['robust'])
            stage.step(i)
        pl.write_csv(out/'word_summary.csv', summaries)
    print('END', len(rows), 'seconds', time.monotonic()-start)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
