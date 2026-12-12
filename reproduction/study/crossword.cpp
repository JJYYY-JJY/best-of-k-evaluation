// Standalone depth-eight checker. Build in the directory containing this file:
// mkdir -p out
// c++ -std=c++17 -O3 -march=native -fPIC -shared crossword.cpp -o out/crossword.so
//
// Inputs: 100 ascending-score positions per row, binary labels, and an
// inclusive end flag on the final position of every score group.
// Output: unnormalized masses in order 00000000,...,11111111, low score first.
// Divide each entry by 100^8 for its probability.
#include <cstdint>
#include <cstddef>

namespace {
using Count = std::int64_t;
constexpr int depth = 8;
constexpr int width = 1 << depth;
constexpr int atoms = 100;

struct alignas(64) Distribution {
    // The active part of mass[k] has length 2^k.
    Count mass[depth + 1][width];
};

constexpr int factorial(int k) {
    return k < 2 ? 1 : k * factorial(k-1);
}

// A score group has one-letter mass vector v = (zero,one). In the
// noncommutative exponential generating series F = sum F_j / j!, adding
// a LOWER group is left multiplication by exp(v). Evaluate coefficient
// K using a Horner chain, starting U_0 = 1 and successively forming
//
//    U_j = binom(K,j) F_j + v tensor U_{j-1}.
//
// No table of group words, no traversal of word suffix lengths. The two
// halves of each multiply correspond to prepending 0 and 1, respectively.
// At stage j, total mass <= binom(K,j) * 100^j: expand U_j and use
// binom(K,i) <= binom(K,j)*binom(j,i) for i <= j. All terms fit int64.
template<int K, int J>
inline void advance(Distribution& f, Count zero, Count one,
                    Count* prev, Count* next) {
    constexpr int half = 1 << (J-1);
    constexpr Count coeff = factorial(K) / (factorial(J) * factorial(K-J));
    const Count* original = f.mass[J];
    Count* dst = (J == K) ? f.mass[K] : next;
    for (int b = 0; b < half; ++b) {
        dst[b]        = coeff * original[b]        + zero * prev[b];
        dst[b + half] = coeff * original[b + half] + one  * prev[b];
    }
    if constexpr (J < K) {
        advance<K,J+1>(f, zero, one, next, prev);
    }
}

template<int K>
inline void prepend(Distribution& f, Count zero, Count one) {
    alignas(64) Count u[width/2], v[width/2];
    u[0] = 1;
    advance<K,1>(f, zero, one, u, v);
    // Lower degrees must retain their old values until K is finished.
    if constexpr (K > 1) prepend<K-1>(f, zero, one);
}

void evaluate(const std::uint8_t* y, const std::uint8_t* end, Count* result) {
    Distribution f;
    for (int k = 1; k <= depth; ++k)
        for (int i = 0; i < (1 << k); ++i) f.mass[k][i] = 0;

    int right = atoms;
    int pending = 0, correct = 0;
    while (right > 0) {
        int left = right, successes = 0;
        do {
            successes += y[--left];
        } while (left > 0 && !end[left-1]);
        const int size = right - left;

        // Collinear adjacent group vectors commute, so their exponentials
        // combine exactly. This includes runs of same-label singleton scores.
        if (correct * size != successes * pending) {
            prepend<depth>(f, pending - correct, correct);
            pending = 0;
            correct = 0;
        }
        pending += size;
        correct += successes;
        right = left;
    }
    prepend<depth>(f, pending - correct, correct);
    for (int i = 0; i < width; ++i) result[i] = f.mass[depth][i];
}
} // namespace

extern "C" void checkwords(int n, const std::uint8_t* labels,
                           const std::uint8_t* ends, std::int64_t* out) {
    for (int i = 0; i < n; ++i) {
        evaluate(labels, ends, out);
        labels += atoms;
        ends += atoms;
        out += width;
    }
}
