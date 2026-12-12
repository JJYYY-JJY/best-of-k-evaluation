"""Convert original, verified scores to compact per-row weak orders.

Usage: python compact.py ORIGINAL_PANEL_DIR NEW_PANEL_DIR
The rank conversion changes file bytes. The original file digests remain
attached to the new ledger; scores themselves are omitted. No source text.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


RAW = "15c47e692a66adb74391a5b2e66addbef84a39c421f69837ddaa2e891ba67556"


def process(source, out):
    raw = (source/'manifest.json').read_bytes()
    if sha256(raw).hexdigest() != RAW:
        raise ValueError("Unexpected original manifest digest")
    panels=json.loads(raw)
    out.mkdir(parents=True,exist_ok=False)
    for key,row in panels.items():
        with np.load(source/(key+'.npz'),allow_pickle=False) as rec:
            y,names,ids,scores = (rec[j] for j in ('y','names','q','scores'))
        assert y.shape == (row['n'],100)
        assert sha256(y.tobytes()).hexdigest() == row['label_hash']
        assert scores.shape == (len(names),*y.shape)
        assert sorted(map(str,names)) == sorted(row['score_hashes'])
        assert all(len(s)==64 and all(c in '0123456789abcdef' for c in s) for s in ids)
        ranks = np.empty(scores.shape, np.uint8)
        original = row.pop("score_hashes")
        row['original_score_hashes'] = original
        row['encoding'] = 'zero-based dense ranks within each row'
        row['question_hash'] = sha256(ids.tobytes()).hexdigest()
        row['score_hashes'] = {}
        for j,(name,s) in enumerate(zip(names,scores)):
            assert np.isfinite(s).all()
            assert sha256(s.tobytes()).hexdigest() == original[str(name)]
            order = np.argsort(s,kind="stable",axis=1)
            u = np.take_along_axis(s,order,axis=1)
            increasing = u[:,1:] > u[:,:-1]
            z = np.cumsum(np.c_[np.zeros(len(s),bool),increasing],axis=1,dtype=np.uint8)
            np.put_along_axis(ranks[j],order,z,axis=1)
            # Check rank by original position as well as tie boundaries.
            b = np.argsort(ranks[j],kind="stable",axis=1)
            assert np.array_equal(b,order)
            t = np.take_along_axis(ranks[j],b,axis=1)
            assert np.array_equal(increasing,t[:,1:]!=t[:,:-1])
            row['score_hashes'][str(name)] = sha256(ranks[j].tobytes()).hexdigest()
        np.savez_compressed(out/(key+'.npz'),y=y,q=ids,names=names,scores=ranks)
        print(key,len(ids),len(names),'score order and all tie boundaries verified')
    data=json.dumps(panels,indent=2).encode()+b'\n'
    (out/'manifest.json').write_bytes(data)
    print(sha256(data).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    process(a.source,a.out)
