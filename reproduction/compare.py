"""Compare standalone replay against the numerical supplement. Standard library."""
from __future__ import annotations
import argparse
import csv
from itertools import zip_longest
import json
from hashlib import sha256
import math
from pathlib import Path
import re
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
STAGES = ('replay','depth','paired','hard','blocks','sharp','point','controls',
          'identity','collision','fresh','grouped','matched','visits','finite','affine',
          'mixed','disclosure','likelihood','prefix',
          'mixeval','merged','cancel','skip','top','shrink','third')
FROM_INPUTS = {'point':'point', 'controls':'controls', 'identity':'identity',
               'collision':'collision', 'fresh':'logits'}
INTEGER = re.compile(r'[+-]?\d+\Z')
NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z')


def close(a,b):
    if a==b:
        return True
    if not all(NUMBER.fullmatch(t) for t in (a,b)):
        return False
    if all(INTEGER.fullmatch(t) for t in (a,b)):
        return False
    v,w=float(a),float(b)
    return (math.isfinite(v) and math.isfinite(w)
            and math.isclose(v,w,rel_tol=1.e-10,abs_tol=1.e-13))


def table(a,b):
    count=0
    with a.open(newline='') as left, b.open(newline='') as right:
        for i,(x,y) in enumerate(zip_longest(csv.reader(left),csv.reader(right))):
            if x is None or y is None or len(x)!=len(y):
                raise ValueError(f'{b}: row count or field count mismatch near line {i+1}')
            if i==0:
                header=x
                if x!=y:
                    raise ValueError(f'{b}: header mismatch')
                continue
            count+=1
            if x==y:
                continue
            for col,v,w in zip(header,x,y):
                if not close(v,w):
                    raise ValueError(f'{b}:{i+1}:{col} expected {v!r}, got {w!r}')
    return count


def check_stage(name, out):
    ref=HERE/'inputs'/FROM_INPUTS[name] if name in FROM_INPUTS else HERE/'tables'/name
    def products(path):
        return {p.relative_to(path) for p in path.rglob('*')
                if p.is_file() and p.suffix in {'.csv','.json','.npz'}}
    aux=json.loads((HERE/'tables/auxiliary.json').read_bytes()).get(name,{})
    want=products(ref) | {Path(k) for k in aux}
    got=products(out)
    if not want or want!=got:
        raise ValueError(f'{name}: missing {want-got}, unexpected {got-want}')
    nfiles=ntables=nrows=identical=0
    for relative in sorted(want):
        a,b=ref/relative,out/relative
        if relative.as_posix() in aux:
            record=aux[relative.as_posix()]
            if sha256(b.read_bytes()).hexdigest()==record['sha256']:
                identical+=1
            else:
                with ZipFile(b) as z:
                    members={f:sha256(z.read(f)).hexdigest() for f in z.namelist()}
                    if len(z.namelist())!=len(members) or members!=record['npy']:
                        raise ValueError(f'Non-matching auxiliary arrays in {b}')
            nfiles+=1
            continue
        same=a.read_bytes()==b.read_bytes()
        if a.suffix=='.csv':
            nrows+=table(a,b)
            ntables+=1
        elif not same:
            if a.suffix!='.json' or json.loads(a.read_bytes())!=json.loads(b.read_bytes()):
                raise ValueError(f'Non-matching certificate, proposal or array {b}')
        identical+=same
        nfiles+=1
    return dict(files=nfiles,csv=ntables,rows=nrows,identical=identical)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stages',nargs='*',help='default is all twenty-seven bundled CPU stages')
    args=p.parse_args()
    total={}
    for name in args.stages or STAGES:
        if name not in STAGES:
            p.error('expected a member of '+', '.join(STAGES))
        values=check_stage(name,args.work/name/'out')
        print(name,values)
        for k,v in values.items():
            total[k]=total.get(k,0)+v
    print('PASS',total)


if __name__=='__main__':
    main()
