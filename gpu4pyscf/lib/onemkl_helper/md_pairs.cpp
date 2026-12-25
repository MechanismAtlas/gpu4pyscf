// Licensed under the Apache License, Version 2.0.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdint>
#include <cstring>
#include <vector>

namespace md_pairs {
struct Entry {
    uint32_t value;
    uint32_t index;
};

// Map finite IEEE-754 values to unsigned keys ordered like the bounds.
// Treat the two zeros equally, preserving the original bits at output.
inline uint32_t key(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    if (!(bits & 0x7fffffffu)) bits = 0u;
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}
constexpr int bits = 11;
constexpr int buckets = 1 << bits;
constexpr int mask = buckets - 1;
} // namespace md_pairs

// Match argsort(bounds, kind='stable')[::-1] within an angular class.
// The same pair order is used for offsets, shell bounds and contractions.
extern "C" int md_order_pairs(const uint32_t *pairs, const float *bounds, uint32_t *ids, float *q,
                              int n) {
    using namespace md_pairs;
    if (n < 1 || !pairs || !bounds || !ids || !q) return 1;
    try {
        size_t hist[3][buckets] = {};
        const size_t size = static_cast<size_t>(n);
        std::vector<Entry> a(size), b(size);
        for (size_t i = 0; i < size; ++i) {
            uint32_t u = key(bounds[i]);
            if (u > 0xff800000u || u < 0x007fffffu) return 2;
            a[i] = {u, static_cast<uint32_t>(i)};
            ++hist[0][u & mask];
            ++hist[1][(u >> bits) & mask];
            ++hist[2][u >> (2 * bits)];
        }
        for (int t = 0; t < 3; ++t) {
            size_t acc = 0;
            size_t *next = hist[t];
            for (int i = 0; i < buckets; ++i) {
                size_t z = next[i];
                next[i] = acc;
                acc += z;
            }
            for (auto v : a)
                b[next[(v.value >> (bits * t)) & mask]++] = v;
            a.swap(b);
        }
        for (size_t i = 0; i < size; ++i) {
            uint32_t j = a[size - 1 - i].index;
            ids[i] = pairs[j];
            q[i] = bounds[j];
        }
    } catch (...) {
        return 3;
    }
    return 0;
}

// Compact the mask independently in each (li,lj) class. Use its constant
// Hermite width to construct the prefix sums without three boolean gathers.
// ids has room for one extra item, overwritten by every discarded pair.
extern "C" int md_compact_pairs(const uint32_t *list, const uint8_t *keep, const int *ranges, int n,
                                int classes, int chunk, int active, int capacity, int *ids,
                                int *offsets, int *loc, double *cdf) {
    if (!list || !keep || !ranges || !ids || !offsets || !loc || !cdf || n < 1 || active < 1 ||
        active > n || classes < 1 || chunk < 1 || capacity < 1)
        return -1;
    int count = 0, blocks = 0, prior = 0;
    int64_t pos = 0;
    double weight = 0.;
    loc[0] = offsets[0] = 0;
    for (int i = 0; i < classes; ++i) {
        int start = ranges[i * 3], end = ranges[i * 3 + 1], l = ranges[i * 3 + 2];
        if (start != prior || end <= start || end > n || l < 0 || l > 16) return -2;
        prior = end;
        int lo = count;
        for (int j = start; j < end; ++j) {
            if (count > active) return -3;
            ids[count] = static_cast<int>(list[j]);
            count += keep[j] != 0;
        }
        if (count > active) return -3;
        int width = (l + 1) * (l + 2) * (l + 3) / 6;
        if (pos + int64_t(count - lo) * width > INT32_MAX) return -4;
        for (int j = lo; j < count; ++j)
            loc[j + 1] = int(pos) + width * (j + 1 - lo);
        pos += int64_t(count - lo) * width;
        for (int j = lo; j < count;) {
            if (blocks >= capacity) return -5;
            int hi = chunk < count - j ? j + chunk : count;
            weight += double(width) * (hi - j) * (1 + l);
            cdf[blocks] = weight;
            offsets[++blocks] = hi;
            j = hi;
        }
    }
    return count == active && prior == n ? blocks : -6;
}

namespace sparse_rows {
using Word = uint64_t;
static constexpr Word bit(int x) {
    return Word(1) << (x & 63);
}

// Build the symmetric row pattern of a sparse AO tensor. Rows with the
// same set of columns share one gather of the occupied coefficients.
// Capacities (in int32 entries) are 2*pairs + 15*n, 2*pairs, 4*n and 2.
// The two counts are the gather length and the total padded row size.
static int plan(const int *addr, int pairs, int n, int *gather, int *loc, int *meta,
                int *counts) {
    const int words = (n + 63) / 64;
    std::vector<Word> mask(n * words), pending(n * words);
    for (int a = 0; a < pairs; ++a) {
        int k = addr[a];
        if (k < 0 || k >= n * n) return 0;
        int i = k / n, j = k % n;
        int row = i * words + (j >> 6), col = j * words + (i >> 6);
        if (pending[row] & bit(j)) return 0; // duplicate directed input
        pending[row] |= bit(j);
        mask[row] |= bit(j);
        mask[col] |= bit(i);
    }
    // Compare at the first different column. This is the same ordering
    // as lexicographically sorting np.packbits rows, including padding.
    std::vector<int> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](int i, int j) {
        for (int w = 0; w < words; ++w) {
            Word a = mask[i * words + w], diff = a ^ mask[j * words + w];
            if (diff) return !(a & (diff & -diff));
        }
        return false;
    });
    int offset = 0, last = -1, length = 0;
    std::vector<uint16_t> prefix(n * words);
    for (int i : indices) {
        const Word *row = mask.data() + i * words;
        if (last >= 0 && std::equal(row, row + words, mask.data() + last * words)) {
            std::copy_n(prefix.data() + last * words, words, prefix.data() + i * words);
        } else {
            offset += length;
            length = 0;
            for (int w = 0; w < words; ++w) {
                prefix[i * words + w] = length;
                for (Word bits = row[w]; bits; bits &= bits - 1)
                    gather[offset + length++] = w * 64 + __builtin_ctzll(bits);
            }
            while (length % 16) gather[offset + length++] = -1;
            last = i;
        }
        meta[4 * i] = i;
        meta[4 * i + 1] = offset;
        meta[4 * i + 3] = length;
    }
    int size = 0;
    for (int i = 0; i < n; ++i) {
        meta[4 * i + 2] = size;
        size += meta[4 * i + 3];
    }
    auto position = [&](int row, int i, int j) {
        return meta[4 * i + 2] + prefix[row] + __builtin_popcountll(mask[row] & (bit(j) - 1));
    };
    for (int a = 0; a < pairs; ++a) {
        int i = addr[a] / n, j = addr[a] % n;
        int row = i * words + (j >> 6), col = j * words + (i >> 6);
        // The first stored orientation owns both slots. Do not write
        // the diagonal twice, even if the tensor is quantized.
        if (pending[row] & bit(j)) {
            pending[col] &= ~bit(i);
            loc[2 * a] = position(row, i, j);
            loc[2 * a + 1] = i == j ? -1 : position(col, j, i);
        } else {
            loc[2 * a] = loc[2 * a + 1] = -1;
        }
    }
    counts[0] = offset + length;
    counts[1] = size;
    return 1;
}
} // namespace sparse_rows

extern "C" int exchange_rows(const int *addr, int pairs, int n, int *gather, int *loc, int *meta,
                             int *counts) {
    if (!addr || !gather || !loc || !meta || !counts || n < 1 || n > 6144 || pairs < 1 ||
        pairs > n * n)
        return 0;
    try {
        return sparse_rows::plan(addr, pairs, n, gather, loc, meta, counts);
    } catch (...) {
        return 0;
    }
}

// The gradient has one job per populated (j, i/32) block. Allocate
// up to min(pairs, n*ceil(n/32)) jobs of 2 indices and 32 slots each.
template <class T>
static int gradient_rows(const T *addr, int pairs, int n, int *jobs, int *slots) {
    if (!addr || !jobs || !slots || n < 1 || n > 8192 || pairs < 1 || pairs > n * n) return 0;
    try {
        int blocks = (n + 31) / 32;
        std::vector<int> offsets(n * blocks, -1);
        for (int a = 0; a < pairs; ++a) {
            T k = addr[a];
            if (k < 0 || k >= n * n) return 0;
            offsets[k % n * blocks + (k / n) / 32] = 0;
        }
        int count = 0;
        for (int j = 0; j < n; ++j) {
            for (int b = 0; b < blocks; ++b) {
                int &off = offsets[j * blocks + b];
                if (off < 0) continue;
                jobs[2 * count] = b * 32;
                jobs[2 * count + 1] = j;
                off = 32 * count++;
            }
        }
        std::fill_n(slots, 32 * count, -1);
        for (int a = 0; a < pairs; ++a) {
            int i = addr[a] / n, j = addr[a] % n;
            int &slot = slots[offsets[j * blocks + i / 32] + i % 32];
            if (slot >= 0) return 0;
            slot = a;
        }
        return count;
    } catch (...) {
        return 0;
    }
}

extern "C" int exchange_gradient_rows(const int *addr, int pairs, int n, int *jobs, int *slots) {
    return gradient_rows(addr, pairs, n, jobs, slots);
}

extern "C" int exchange_gradient_rows64(const int64_t *addr, int pairs, int n, int *jobs,
                                        int *slots) {
    return gradient_rows(addr, pairs, n, jobs, slots);
}

// Keep only the first instance of an unordered pair for dense unpack.
// The input is a private copy of the original flattened AO-pair indices.
extern "C" int exchange_first(int *addr, int pairs, int n) {
    if (!addr || n < 1 || n > 8192 || pairs < 1 || pairs > n * n) return 0;
    try {
        std::vector<uint64_t> seen((n * n + 63) / 64);
        for (int a = 0; a < pairs; ++a) {
            int k = addr[a];
            if (k < 0 || k >= n * n) return 0;
        }
        for (int a = 0; a < pairs; ++a) {
            int i = addr[a] / n, j = addr[a] % n;
            int k = std::min(i, j) * n + std::max(i, j);
            auto &word = seen[k / 64];
            if (word & sparse_rows::bit(k)) addr[a] = -1;
            word |= sparse_rows::bit(k);
        }
        return 1;
    } catch (...) {
        return 0;
    }
}
