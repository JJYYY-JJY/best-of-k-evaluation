"""Small exact fixtures. Execute separately in the tracked check."""
import io
import itertools
import json
import unittest

from ordered_exact import check, cyclotomic, word_numerators


def enumerate_draws(m, r):
    """Direct enumeration with replacement. No occupancy DP or division.

    Each of r named draws independently chooses one of N intervals.
    Multiply the corresponding four-term Laurent polynomials by expansion,
    and group these named-draw contributions by the sorted label string.
    """
    N = m+1
    size = 2*N
    sums = {format(i, f"0{r}b"): [0]*size for i in range(1 << r)}
    for draw in itertools.product(range(N), repeat=r):
        w = ''.join('10'[j % 2] for j in sorted(draw))
        choices = [[(j, 1), (-j, 1), (j+1, -1), (-j-1, -1)] for j in draw]
        for terms in itertools.product(*choices):
            exp, sign = 0, 1
            for e, c in terms:
                exp += e
                sign *= c
            sums[w][exp % size] += sign
    return sums


class ExactTests(unittest.TestCase):
    def test_cyclotomic(self):
        for n, p in [(1, (-1, 1)), (4, (1, 0, 1)), (6, (1, -1, 1)),
                     (8, (1, 0, 0, 0, 1)), (10, (1, -1, 1, -1, 1)),
                     (12, (1, 0, -1, 0, 1)), (24, (1, 0, 0, 0, -1, 0, 0, 0, 1)),
                     (26, (1, -1)*6+(1,))]:
            self.assertEqual(cyclotomic(n), p)

    def test_rational_cases_and_sort_direction(self):
        # m=1 gives labels 10 with lengths 1/2, 1/2.
        self.assertEqual(word_numerators(1), {'0': (2, 0), '1': (2, 0)})
        self.assertEqual(word_numerators(1, 2),
                         {'00': (4, 0), '01': (0, 0), '10': (8, 0), '11': (4, 0)})
        # m=2 gives labels 101 with lengths 1/4, 1/2, 1/4.
        expected = [8, 12, 0, 6, 12, 12, 6, 8]
        self.assertEqual(word_numerators(2, 3),
                         {format(w, '03b'): (v, 0) for w, v in enumerate(expected)})

    def test_irrational_case(self):
        # m=3, r=4. Only one draw in each interval gives the word 1010.
        # 4^4 P(1010) = 24 (2-sqrt(2))^2 * 2 = 288 - 192 (z-z^3).
        p = word_numerators(3, 4)
        self.assertEqual(p['1010'], (288, -192, 0, 192))
        self.assertEqual(p['0101'], (0, 0, 0, 0))

    def test_small_exact_certificates(self):
        for m in range(1, 5):
            stream = io.StringIO()
            result = check(m, lambda record: stream.write(json.dumps(record)+'\n'))
            rows = list(map(json.loads, stream.getvalue().splitlines()))
            oracle = {r: enumerate_draws(m, r) for r in range(1, m+1)}
            expected = {(r, w) for r, probs in oracle.items() for w in probs}
            self.assertEqual({(row['r'], row['word']) for row in rows}, expected)
            self.assertEqual(len(rows), len(expected))
            self.assertEqual(result['words'], len(expected))
            self.assertEqual(result['odd_products'], len(expected)//2)
            for row in rows:
                r, w = row['r'], row['word']
                wc = w.translate(str.maketrans('01', '10'))
                self.assertEqual(row['plus'], oracle[r][w])
                self.assertEqual(row['minus'], oracle[r][wc])
                self.assertEqual(tuple(row['phi']), cyclotomic(2*m+2))
                recon = row['minus'].copy()
                for i, a in enumerate(row['quotient']):
                    for j, b in enumerate(row['phi']):
                        recon[i+j] += a*b
                self.assertEqual(recon, row['plus'])

    def test_domain(self):
        for m in (0, -1, 2.25):
            with self.assertRaises(ValueError):
                check(m)
        with self.assertRaises(ValueError):
            word_numerators(1, 0)


if __name__ == '__main__':
    unittest.main()
