"""Validate the supplement and independent certificates with Python 3.11+."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def verify_index():
    seen=set()
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        file=ROOT/name
        if name in seen or not file.resolve().is_relative_to(ROOT) or not file.is_file():
            raise ValueError(f'Invalid or missing path {name!r}')
        with file.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError(f'Incorrect checksum for {name}')
        seen.add(name)
    if not seen:
        raise ValueError('Empty checksum index')
    print('PASS checksums',len(seen),'files')
    return len(seen)


def command(*argv,cwd=ROOT):
    p=subprocess.run([sys.executable,'-E','-B',*argv],cwd=cwd,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,text=True)
    if p.returncode:
        raise ValueError(f'Failed {argv}\n{p.stdout[-3200:]}')
    return p.stdout


def suite():
    print(command('-m','unittest','-q','test_evaluator','test_sdk_laws','test_mixed_design').strip())
    print(command('-m','unittest','-q','test_ordered_exact',cwd=ROOT/'study').strip())
    ordered=command('study/ordered_exact.py','--max-m','12')
    rows=[json.loads(s) for s in ordered.splitlines()]
    if rows!=json.loads((ROOT/'inputs/designs/words.json').read_bytes()):
        raise ValueError('Exact cancellation mismatch')
    print('PASS',sum(r['words'] for r in rows),'ranked binary strings')
    command('study/check_word.py','--self-test')
    witness=json.loads(command('study/check_word.py','inputs/collision/witness.json','--words'))
    witness.pop('input_sha256')
    if witness!=json.loads((ROOT/'inputs/collision/witness_proof.json').read_bytes()):
        raise ValueError('Reference example proof mismatch')
    print('PASS pooled example',witness['matched_words'],'probabilities',witness['display_rounded'])
    output=command('check_curves.py','inputs/point/curve_certificates.json',
                   '--csv','inputs/point/pointwise.csv')
    print(output.strip().splitlines()[-1])
    command('check_votes.py','--self-test')
    print(command('check_votes.py','--input','inputs/controls/certified_votes.json').strip().replace('error(', 'binomial tail (bias '))
    command('check_depths.py','--self-test')
    print(command('check_depths.py','tables/finite/common_certificates.json',
                  '--csv','tables/finite/common_depth.csv').strip())
    command('check_affine.py','--self-test')
    print(command('check_factor.py').strip())
    command('check_direction.py','--self-test')
    print(command('check_direction.py').strip())
    print(command('check_affine.py','tables/affine/affine_certificates.json',
                  '--csv','tables/affine/affine.csv').strip())
    for check in ('check_mixture.py', 'check_price.py', 'check_likelihood.py', 'check_adaptive.py',
                  'check_balance.py', 'check_omission.py'):
        command(check, '--self-test')
    print(command('check_adaptive.py','tables/affine/affine_certificates.json',
                  'tables/skip/skip_certificate.json').strip())
    print(command('check_balance.py','tables/cancel/balanced.json').strip())
    print(command('check_omission.py','tables/top/top_certificate.json').strip())
    print(command('check_once.py','--self-test').strip())
    print(command('allocation.py','--self-test').strip())
    print(command('check_rates.py','--self-test').strip())
    print(command('check_third.py').strip())
    print(command('check_mixture.py').strip())
    print(command('check_price.py','tables/mixed/mixed_certificates.json',
                  '--csv','tables/mixed/mixed.csv').strip())
    print(command('check_unrestricted.py','tables/mixed/mixed_certificates.json').strip())
    print(command('check_likelihood.py','tables/likelihood/likelihood.json').strip())
    controls=json.loads(command('study/check_conditional.py'))['summary']
    print('PASS conditional enumeration',controls)
    print('PASS all standard-library checks')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hashes-only',action='store_true')
    args=p.parse_args()
    if sys.version_info<(3,11):
        p.error('Python 3.11 or newer is required')
    verify_index()
    if not args.hashes_only:
        suite()
