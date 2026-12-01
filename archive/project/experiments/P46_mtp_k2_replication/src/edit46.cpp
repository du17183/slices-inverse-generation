// Exact sequence edit distances using the multiword bit-vector recurrence.
#include <array>
#include <cstdint>
#include <climits>
#include <unordered_map>

namespace {
constexpr int WORDS = 8;
using Bits = std::array<uint64_t, WORDS>;
using Masks = std::unordered_map<int, Bits>;

Masks pattern(const int* a, int n) {
    Masks out;
    out.reserve(n);
    for (int i = 0; i < n; ++i) out[a[i]][i / 64] |= 1ULL << (i % 64);
    return out;
}

int distance(const Masks& masks, int n, const int* b, int m) {
    if (!n) return m;
    const int words = (n + 63) / 64;
    const uint64_t high = 1ULL << ((n - 1) % 64);
    const Bits absent{};
    Bits vp, vn{};
    vp.fill(UINT64_MAX);
    int score = n;
    for (int j = 0; j < m; ++j) {
        auto lookup = masks.find(b[j]);
        const Bits& eq = lookup == masks.end() ? absent : lookup->second;
        uint64_t sum_carry = 0, ph_carry = 1, mh_carry = 0;
        for (int w = 0; w < words; ++w) {
            const uint64_t xv = eq[w] | vn[w];
            const uint64_t term = eq[w] & vp[w];
            const uint64_t first = term + vp[w];
            const uint64_t sum = first + sum_carry;
            sum_carry = (first < term) || (sum < first);
            const uint64_t xh = (sum ^ vp[w]) | eq[w];
            uint64_t ph = vn[w] | ~(xh | vp[w]);
            uint64_t mh = vp[w] & xh;
            if (w == words - 1) {
                score += (ph & high) != 0;
                score -= (mh & high) != 0;
            }
            const uint64_t ph_shifted = (ph << 1) | ph_carry;
            const uint64_t mh_shifted = (mh << 1) | mh_carry;
            ph_carry = ph >> 63;
            mh_carry = mh >> 63;
            vp[w] = mh_shifted | ~(xv | ph_shifted);
            vn[w] = ph_shifted & xv;
        }
    }
    return score;
}
}

extern "C" int edit_distance(const int* a, int n, const int* b, int m) {
    if (n > WORDS * 64 || n < 0 || m < 0) return -1;
    return distance(pattern(a,n),n,b,m);
}

extern "C" int nearest_edit(const int* a, int n, const int* references,
                            const int* offsets, int count, int* best_distance) {
    if (n > WORDS * 64 || n <= 0 || count <= 0) return -1;
    const Masks masks = pattern(a,n);
    int best = -1, denominator = 1, minimum = INT_MAX;
    for (int r = 0; r < count; ++r) {
        const int m = offsets[r+1] - offsets[r];
        const int d = n > m ? n : m;
        const int lower_bound = n > m ? n-m : m-n;
        if (best >= 0 && lower_bound * denominator >= minimum * d) continue;
        const int raw = distance(masks,n,references + offsets[r],m);
        if (best < 0 || raw * denominator < minimum * d) {
            best = r;
            minimum = raw;
            denominator = d;
            if (raw == 0) break;
        }
    }
    *best_distance=minimum;
    return best;
}
