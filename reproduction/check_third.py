"""Small independent rational check of the sufficient margin and 246 votes."""
from csv import DictReader
from fractions import Fraction as Q
from pathlib import Path
from check_mixture import worst_tail, density_sum


def main():
    root = Path(__file__).resolve().parent
    with (root/'tables/third/third.csv').open(newline='') as f:
        table = list(DictReader(f))
    groups = {}
    for row in table:
        d,j,n = [int(row[k]) for k in ('depth','rank','slates')]
        size, z = groups.setdefault(d,(n,[None]*d))
        if not (0 < j <= d and n == size and n > 0 and z[j-1] is None):
            raise ArithmeticError('rank or size mismatch')
        z[j-1] = Q(row['z'])
    N = sum(n for n,z in groups.values())
    G = sum(d*n for d,(n,z) in groups.items())
    if (N,G) != (246,4784) or sorted(groups)!=list(range(10,25)):
        raise ArithmeticError('incorrect caps')
    coeff = [Q(0)]*24
    for d,(n,z) in groups.items():
        if sum(map(abs,z))/(2*n) != Q(1,3*N):
            raise ArithmeticError('unequal votes')
        for i, v in enumerate(density_sum(z)):
            coeff[i] += v
    coeff[7] += 8
    coeff[15] -= 16
    if any(coeff):
        raise ArithmeticError('polynomial check failed')
    gamma = Q(349,10000)
    error, maximum, ties, cases = worst_tail(N, (1+3*gamma)/2)
    stored = [Q(r['abs_error_bound']) for r in table if r['abs_error_bound']]
    if (stored != [error] or error >= Q(1,20) or maximum != (0,N,0)
            or ties != 1 or cases != 15096
            or any(Q(r['margin']) != gamma or int(r['cases'])!=cases for r in table)):
        raise ArithmeticError('probability certificate')
    print('PASS monomial and count checks for 246 votes, 4784 scores')
    print('Independent-sign upper bound for 3.49 pp', float(error),
          'over', cases, 'extreme cases, including fair ties')


if __name__=='__main__':
    main()
