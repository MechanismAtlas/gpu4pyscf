// Licensed under the Apache License, Version 2.0.
#include <cmath>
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
