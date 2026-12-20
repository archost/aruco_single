// Specialized rewrite of pmarques-dev/ArucoLite (BSD-2-Clause, see LICENSE).
#include "aruco_single.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace aruco_single {
namespace {
constexpr int stride = Detector::width;
constexpr int contrast = 32;

// Generate the rotated dictionary at compile time. Keep the 36-bit key in
// two native-sized parts so no 64-bit shifts are needed on the S3 per bit.
constexpr uint64_t codes[] = {
#include "codes.inc"
};
static_assert(sizeof(codes) / sizeof(*codes) == 100);

constexpr uint64_t rotate(uint64_t code)
{
    uint64_t out = 0;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 6; ++x)
            out = (out << 1) | ((code >> (x * 6 + 5 - y)) & 1);
    return out;
}

// Some camera modules deliver a reflected image. Reverse the six rows
// once at compile time, so neither the frame nor the samples need flipping.
constexpr uint64_t reflect(uint64_t code)
{
    uint64_t out = 0;
    for (int i = 0; i < 6; ++i, code >>= 6)
        out = (out << 6) | (code & 63);
    return out;
}

struct Dictionary {
    struct Entry {
        uint32_t first;
        uint8_t last, label; // label = ID + 1, zero for empty
    };
    static constexpr unsigned bits = 11;
    static constexpr unsigned mask = (1u << bits) - 1;
    Entry slots[1u << bits]{};

    static constexpr unsigned hash(uint32_t first)
    {
        return (first * 2654435769u) >> (32 - bits);
    }

    constexpr void add(uint64_t code, int id)
    {
        const auto first = uint32_t(code >> 4);
        unsigned i = hash(first);
        while (slots[i].label) i = (i + 1) & mask;
        slots[i] = {first, uint8_t(code & 15), uint8_t(id + 1)};
    }

    constexpr Dictionary()
    {
        for (int id = 0; id < 100; ++id) {
            uint64_t code = codes[id];
            for (int r = 0; r < 4; ++r, code = rotate(code)) {
                add(code, id);
                add(reflect(code), id);
            }
        }
    }

    int lookup(uint32_t first, unsigned last) const
    {
        for (unsigned i = hash(first); slots[i].label; i = (i + 1) & mask) {
            if (slots[i].first == first && slots[i].last == last)
                return slots[i].label - 1;
        }
        return Detector::none;
    }
};
constexpr Dictionary dictionary;

struct Point {
    float x, y;
    Point operator+(Point b) const { return {x + b.x, y + b.y}; }
    Point operator-(Point b) const { return {x - b.x, y - b.y}; }
    Point operator*(float s) const { return {x * s, y * s}; }
    float cross(Point b) const { return x * b.y - y * b.x; }
};

// Refit each edge in the original image, using short probes normal to its
// dominant axis. Use y = m*x + b or x = m*y + b to avoid steep slopes.
struct Line {
    Point origin, direction;

    bool fit(const uint8_t *gray, Point a, Point b)
    {
        const Point d = b - a;
        const bool horizontal = std::abs(d.x) >= std::abs(d.y);
        const int inward = (horizontal ? d.x > 0 : d.y < 0) ? 1 : -1;
        const int step = inward * (horizontal ? stride : 1);
        int n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int k = 1; k <= 9; ++k) {
            const Point p = a + d * (k * 0.1f);
            const int x = int(p.x + 0.5f), y = int(p.y + 0.5f);
            const int u = horizontal ? x : y, v = horizontal ? y : x;
            if (v < 5 || v + 5 >= (horizontal ? Detector::height : stride)) continue;
            const auto *center = gray + y * stride + x;
            int best = contrast / 2, pos = 0;
            for (int j = -5; j < 5; ++j) {
                const int drop = center[j * step] - center[(j + 1) * step];
                if (drop > best) {
                    best = drop;
                    pos = j;
                }
            }
            if (best == contrast / 2) continue;
            const int edge = v + inward * pos;
            ++n;
            sx += u;
            sy += edge;
            sxx += u * u;
            sxy += u * edge;
        }
        if (n < 5) return false;
        const int var = n * sxx - sx * sx;
        if (!var) return false;
        const float m = float(n * sxy - sx * sy) / var;
        const float c = (sy - m * sx) / n + 0.5f * inward;
        origin = horizontal ? Point{0, c} : Point{c, 0};
        direction = horizontal ? Point{1, m} : Point{m, 1};
        return true;
    }

    bool intersect(const Line &other, Point &p) const
    {
        const float det = direction.cross(other.direction);
        if (std::abs(det) < 0.25f) return false;
        p = origin + direction * ((other.origin - origin).cross(other.direction) / det);
        return p.x >= 0 && p.x < stride - 1 && p.y >= 0 && p.y < Detector::height - 1;
    }
};

// Unit square -> quadrilateral. Store only offsets for the 8x8 cell centers.
// The grid includes the black border. Each offset starts a 2x2 sample.
bool make_grid(const uint8_t *gray, Point corner[4], uint32_t *offset, Pixel &center)
{
    Line side[4];
    for (int i = 0; i < 4; ++i) {
        const auto d = corner[(i + 1) & 3] - corner[i];
        if (d.x*d.x + d.y*d.y < 20*20 ||
            !side[i].fit(gray, corner[i], corner[(i + 1) & 3])) return false;
    }
    for (int i = 0; i < 4; ++i)
        if (!side[(i + 3) & 3].intersect(side[i], corner[i])) return false;

    for (int i = 0; i < 4; ++i) {
        const auto edge = corner[(i + 1) & 3] - corner[i];
        const auto next = corner[(i + 2) & 3] - corner[(i + 1) & 3];
        if (edge.cross(next) < 200.f) return false;
    }
    const auto a = corner[0], b = corner[1], c = corner[2], d = corner[3];
    const auto diff = (a - b) + (c - d);
    const float det = (b - c).cross(d - c);
    if (std::abs(det) < 200) return false;
    const float g = diff.cross(d - c) / det;
    const float h = (b - c).cross(diff) / det;
    if (1 + std::min(g, 0.f) + std::min(h, 0.f) < 0.2f) return false;
    const Point dx = b * (1 + g) - a, dy = d * (1 + h) - a;
    const Point mid = (a * 2.f + dx + dy) * (1.f / (2.f + g + h));
    center = {mid.x, mid.y};
    for (int j = 0; j < 8; ++j) {
        const float v = (j + 0.5f) / 8;
        for (int i = 0; i < 8; ++i) {
            const float u = (i + 0.5f) / 8;
            const Point p = (a + dx * u + dy * v) * (1.f / (1 + g*u + h*v));
            const int x = int(p.x), y = int(p.y);
            if (unsigned(x) >= stride - 1 || unsigned(y) >= Detector::height - 1)
                return false;
            *offset++ = y * stride + x;
        }
    }
    return true;
}
} // namespace

int Detector::decode(const uint8_t *gray) const
{
    uint8_t cell[64];
    int darkest = 255, brightest = 0;
    for (int i = 0; i < 64; ++i) {
        const auto *p = gray + samples_[i];
        const int level = (p[0] + p[1] + p[stride] + p[stride + 1]) >> 2;
        cell[i] = uint8_t(level);
        brightest = std::max(brightest, level);
        darkest = std::min(darkest, level);
    }
    if (brightest - darkest < contrast) return none;
    const int mid = (brightest + darkest) / 2;
    for (int i = 0; i < 8; ++i)
        if (cell[i] > mid || cell[56+i] > mid || cell[i*8] > mid || cell[i*8+7] > mid)
            return none;

    uint32_t first = 0;
    for (int y = 1; y <= 5; ++y)
        for (int x = 1; x <= 6; ++x)
            first = (first << 1) | (cell[y*8+x] > mid);
    first = (first << 2) | ((cell[49] > mid) << 1) | (cell[50] > mid);
    unsigned last = 0;
    for (int i = 51; i <= 54; ++i) last = (last << 1) | (cell[i] > mid);
    return dictionary.lookup(first, last);
}

// As in ArucoLite, threshold locally, then join dark horizontal runs.
// Read alternate pixels from alternate rows on a full search.
void Detector::threshold(const uint8_t *gray)
{
    static_assert(cols <= 32 && w % tile == 0 && h % tile == 0);
    struct Range { uint8_t lo, hi; };
    Range ranges[rows][cols];
    for (int by = 0; by < rows; ++by) {
        active_[by] = 0;
        for (int bx = 0; bx < cols; ++bx) {
            uint8_t lo = 255, hi = 0;
            for (int k = 0; k < tile; ++k) {
                const int y = by * tile + k, x = bx * tile;
                const auto *src = gray + 2 * (y * stride + x);
                auto *dst = mask_ + (y + 1) * pitch + x + 1;
                for (int i = 0; i < tile; ++i) {
                    const uint8_t v = src[2*i];
                    dst[i] = v;
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
            ranges[by][bx] = {lo, hi};
        }
    }

    for (int by = 0; by < rows; ++by) {
        for (int bx = 0; bx < cols; ++bx) {
            uint8_t lo = 255, hi = 0;
            for (int y = std::max(0, by-1); y <= std::min(rows-1, by+1); ++y)
                for (int x = std::max(0, bx-1); x <= std::min(cols-1, bx+1); ++x) {
                    lo = std::min(lo, ranges[y][x].lo);
                    hi = std::max(hi, ranges[y][x].hi);
                }
            auto *base = mask_ + (by * tile + 1) * pitch + bx * tile + 1;
            if (hi - lo < contrast) {
                for (int k = 0; k < tile; ++k) std::memset(base + k * pitch, 0, tile);
                continue;
            }
            active_[by] |= 1u << bx;
            const int cut = (hi + lo + 1) >> 1;
            for (int k = 0; k < tile; ++k) {
                auto *dst = base + k * pitch;
                for (int i = 0; i < tile; ++i) dst[i] = dst[i] < cut;
            }
        }
    }
}

int Detector::component(int x, int y, const uint8_t *gray)
{
    // The raster scan guarantees y is the first row in this component.
    int bottom = y - 1, xmin = w, xmax = 0, area = 0, count = 0;
    static_assert((h + 2) * pitch <= 65536 && w <= 256);
    pending_[count++] = uint16_t((y + 1) * pitch + x + 1);
    while (count) {
        const int seed = pending_[--count];
        if (!mask_[seed]) continue;
        int l = seed, r = seed;
        while (mask_[l-1]) --l;
        while (mask_[r+1]) ++r;
        const int row = seed / pitch - 1;
        const int left = l - (row + 1) * pitch - 1, right = left + r - l;
        area += r - l + 1;
        if (row > bottom) {
            bottom = row;
            left_[row] = uint8_t(left);
            right_[row] = uint8_t(right);
        } else {
            if (left < left_[row]) left_[row] = uint8_t(left);
            if (right > right_[row]) right_[row] = uint8_t(right);
        }
        xmin = std::min(xmin, left);
        xmax = std::max(xmax, right);

        // Each push consumes a distinct vertical adjacency. There are
        // only w*(h-1) such edges even if several seeds reach one run.
        bool above = false, below = false;
        for (int i = l; i <= r; ++i) {
            mask_[i] = 0;
            if (!above && mask_[i-pitch]) pending_[count++] = uint16_t(i-pitch);
            if (!below && mask_[i+pitch]) pending_[count++] = uint16_t(i+pitch);
            above = mask_[i-pitch];
            below = mask_[i+pitch];
        }
    }

    const int dx = xmax - xmin, dy = bottom - y;
    if (area < 64 || dx < 11 || dy < 11 || dx > 3*dy || dy > 3*dx ||
        xmin == 0 || xmax == w-1 || y == 0 || bottom == h-1) return none;

    // Find one diagonal via two farthest-point sweeps over row extrema.
    // The other corners maximize signed distance on each side of it.
    struct GridPoint { int x, y; };
    auto farthest = [&](GridPoint p) {
        GridPoint best = p;
        int max_dist = 0;
        for (int j = y; j <= bottom; ++j) {
            const int i = p.x * 2 < left_[j] + right_[j] ? right_[j] : left_[j];
            const int dist = (i-p.x)*(i-p.x) + (j-p.y)*(j-p.y);
            if (dist > max_dist) {
                max_dist = dist;
                best = {i, j};
            }
        }
        return best;
    };
    const GridPoint a = farthest({left_[y], y}), c = farthest(a);
    GridPoint b{}, d{};
    int low = 0, high = 0;
    for (int j = y; j <= bottom; ++j) {
        for (int i : {left_[j], right_[j]}) {
            const int cross = (c.x-a.x)*(j-a.y) - (c.y-a.y)*(i-a.x);
            if (cross < low) { low = cross; b = {i, j}; }
            if (cross > high) { high = cross; d = {i, j}; }
        }
    }
    if (low > -60 || high < 60 || high - low < dx * dy * 3 / 5) return none;
    auto full = [](GridPoint p) { return Pixel{2.f * p.x, 2.f * p.y}; };
    const Pixel seed[] = {full(a), full(b), full(c), full(d)};
    return refine(gray, seed);
}

int Detector::refine(const uint8_t *gray, const Pixel seed[4])
{
    Point corners[4];
    for (int i = 0; i < 4; ++i) corners[i] = {seed[i].x, seed[i].y};
    Detection result;
    if (!make_grid(gray, corners, samples_, result.center)) return none;
    result.id = decode(gray);
    if (result.id == none) return none;
    for (int i = 0; i < 4; ++i) result.corners[i] = {corners[i].x, corners[i].y};
    last_ = result;
    return result.id;
}

Detection Detector::track(const uint8_t *gray)
{
    cache_hit_ = gray && have_grid_ && refine(gray, last_.corners) != none;
    if (!cache_hit_) search(gray);
    return last_;
}

int Detector::detect(const uint8_t *gray)
{
    cache_hit_ = false;
    if (gray && have_grid_) {
        // Re-read all cells including the border. Never reuse an old ID.
        const int id = decode(gray);
        if (id != none) {
            cache_hit_ = true;
            return id;
        }
    }
    return search(gray);
}

int Detector::search(const uint8_t *gray)
{
    have_grid_ = false;
    last_ = {};
    if (!gray) return none;
    threshold(gray);
    for (int y = 0; y < h; ++y) {
        const auto *row = mask_ + (y + 1) * pitch + 1;
        uint32_t active = active_[y / tile];
        for (int base = 0; active; base += tile, active >>= 1) {
            if (!(active & 1)) continue;
            for (int x = base; x < base + tile; ++x) {
                if (!row[x]) continue;
                const int id = component(x, y, gray);
                if (id != none) {
                    have_grid_ = true;
                    return id;
                }
            }
        }
    }
    return none;
}
} // namespace aruco_single
