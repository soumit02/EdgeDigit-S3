// ======================================================================
// digit_preproc.h  (version 2)
// Camera ROI (8-bit grayscale)  ->  28x28 MNIST-style digit image.
// Pure C++ (no ESP-IDF headers), so it can be tested on a PC.
//
// Steps: flatten uneven light -> contrast check -> ink bright -> Otsu
//        -> thicken pen lines -> remove stray marks (connected parts)
//        -> shape checks (not a digit?) -> bounding box -> longest side
//        20 px -> centre by centre-of-mass inside 28x28 (like MNIST).
// ======================================================================
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace digit {

constexpr int kMaxRoi = 256;          // largest supported ROI side (pixels)
constexpr int kDefaultMinContrast = 60;  // paper-vs-ink contrast needed (0..255 scale)
constexpr int kBorder = 3;            // ignore this many pixels at the ROI border
constexpr int kMinPartPct = 12;       // a part smaller than 12% of the biggest part is a stray mark
constexpr int kMaxFillPct = 65;       // pen strokes are thin: a "solid" shape is not a digit
constexpr int kMaxAspectPct = 130;    // width/height above 130% is not a digit
constexpr int kMaxBoxPct = 70;        // a digit box bigger than 70% in BOTH directions is a blob, not a digit
constexpr int kTooBigPct = 92;        // taller than 92% of the ROI = too close to the camera

struct Result {
    bool ok = false;
    const char* reason = "";
    int lo = 0, hi = 0, otsu = 0;  // ink level, paper level, Otsu threshold
    int fg_pixels = 0;             // ink pixels before thickening
    int bbox_w = 0, bbox_h = 0;    // digit bounding box (ROI pixels)
    int fill_pct = 0;              // how much of the box is ink (after thickening)
    int parts_removed = 0;         // stray marks removed
};

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// 3x3 maximum filter (thickens bright strokes by about 1 px on each side)
inline void dilate3x3(const uint8_t* src, uint8_t* dst, int size) {
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            uint8_t m = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = y + dy;
                if (yy < 0 || yy >= size) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx;
                    if (xx < 0 || xx >= size) continue;
                    const uint8_t v = src[yy * size + xx];
                    if (v > m) m = v;
                }
            }
            dst[y * size + x] = m;
        }
    }
}

inline int uf_find(uint8_t* parent, int x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

// Keeps only the parts of the mask that are big enough compared with the biggest part.
// m: 0/255 mask (modified in place), lab: scratch buffer of the same size.
// Returns false if the picture is too noisy (more than 255 separate parts).
inline bool clean_parts(uint8_t* m, uint8_t* lab, int size, int min_pct, int* kept, int* removed) {
    const int n = size * size;
    memset(lab, 0, (size_t)n);
    uint8_t parent[256];
    int next = 1;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const int i = y * size + x;
            if (!m[i]) continue;
            int l[4];
            int c = 0;
            if (x > 0 && lab[i - 1]) l[c++] = lab[i - 1];
            if (y > 0) {
                if (x > 0 && lab[i - size - 1]) l[c++] = lab[i - size - 1];
                if (lab[i - size]) l[c++] = lab[i - size];
                if (x < size - 1 && lab[i - size + 1]) l[c++] = lab[i - size + 1];
            }
            if (c == 0) {
                if (next > 255) return false;
                parent[next] = (uint8_t)next;
                lab[i] = (uint8_t)next;
                ++next;
            } else {
                int root = uf_find(parent, l[0]);
                for (int k = 1; k < c; ++k) {
                    const int r = uf_find(parent, l[k]);
                    if (r < root) { parent[root] = (uint8_t)r; root = r; }
                    else if (r > root) { parent[r] = (uint8_t)root; }
                }
                lab[i] = (uint8_t)root;
            }
        }
    }
    int area[256];
    memset(area, 0, sizeof(area));
    for (int i = 0; i < n; ++i)
        if (lab[i]) area[uf_find(parent, lab[i])]++;
    int biggest = 0;
    for (int r = 1; r < next; ++r) if (area[r] > biggest) biggest = area[r];
    bool keep_label[256];
    memset(keep_label, 0, sizeof(keep_label));
    int parts = 0, parts_kept = 0;
    for (int r = 1; r < next; ++r) {
        if (area[r] > 0) ++parts;
        if (area[r] > 0 && area[r] * 100 >= biggest * min_pct) { ++parts_kept; }
    }
    for (int l2 = 1; l2 < next; ++l2) {
        const int r = uf_find(parent, l2);
        keep_label[l2] = area[r] > 0 && area[r] * 100 >= biggest * min_pct;
    }
    int k = 0;
    for (int i = 0; i < n; ++i) {
        if (!m[i]) continue;
        if (keep_label[lab[i]]) ++k;
        else m[i] = 0;
    }
    *kept = k;
    *removed = parts - parts_kept;
    return true;
}

// gray : size*size input (camera ROI)        work, tmp : size*size scratch buffers
// out28: 28*28 output (ink bright = 255, background = 0)
inline bool preprocess(const uint8_t* gray, int size, uint8_t* work, uint8_t* tmp, uint8_t* out28,
                       bool ink_is_dark, int dilate_iter, int min_contrast, Result* r) {
    *r = Result();
    memset(out28, 0, 28 * 28);
    if (size > kMaxRoi || size < 32) { r->reason = "bad ROI size"; return false; }
    const int n = size * size;

    // 1) paper bright / ink dark (flip if the ink is light)
    for (int i = 0; i < n; ++i) work[i] = ink_is_dark ? gray[i] : (uint8_t)(255 - gray[i]);

    // 2) flatten uneven lighting: estimate the paper brightness on a coarse 10x10 grid
    //    (mean of the brightest 10% in each block), smooth it, interpolate per pixel,
    //    then shift every pixel so that the paper becomes ~255 everywhere.
    constexpr int G = 10;
    float bg[G][G];
    for (int by = 0; by < G; ++by) {
        for (int bx = 0; bx < G; ++bx) {
            const int ya = by * size / G, yb = (by + 1) * size / G;
            const int xa = bx * size / G, xb = (bx + 1) * size / G;
            int bh[256];
            memset(bh, 0, sizeof(bh));
            for (int y = ya; y < yb; ++y)
                for (int x = xa; x < xb; ++x) bh[work[y * size + x]]++;
            const int total = (yb - ya) * (xb - xa);
            int need = total / 10;
            if (need < 1) need = 1;
            int taken = 0;
            float acc = 0;
            for (int v = 255; v >= 0 && taken < need; --v) {
                const int c = bh[v] < (need - taken) ? bh[v] : (need - taken);
                acc += (float)c * v;
                taken += c;
            }
            bg[by][bx] = acc / (float)taken;
        }
    }
    float bs[G][G];
    for (int by = 0; by < G; ++by)
        for (int bx = 0; bx < G; ++bx) {
            float a = 0;
            int c = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int yy = by + dy, xx = bx + dx;
                    if (yy < 0 || yy >= G || xx < 0 || xx >= G) continue;
                    a += bg[yy][xx];
                    ++c;
                }
            bs[by][bx] = a / (float)c;
        }
    for (int y = 0; y < size; ++y) {
        float gy = ((float)y + 0.5f) * G / (float)size - 0.5f;
        if (gy < 0) gy = 0;
        if (gy > G - 1) gy = (float)(G - 1);
        const int y0g = (int)gy;
        const int y1g = y0g + 1 < G ? y0g + 1 : y0g;
        const float fy = gy - (float)y0g;
        for (int x = 0; x < size; ++x) {
            float gx = ((float)x + 0.5f) * G / (float)size - 0.5f;
            if (gx < 0) gx = 0;
            if (gx > G - 1) gx = (float)(G - 1);
            const int x0g = (int)gx;
            const int x1g = x0g + 1 < G ? x0g + 1 : x0g;
            const float fx = gx - (float)x0g;
            const float top = bs[y0g][x0g] * (1 - fx) + bs[y0g][x1g] * fx;
            const float bot = bs[y1g][x0g] * (1 - fx) + bs[y1g][x1g] * fx;
            const float b = top * (1 - fy) + bot * fy;
            const int v = (int)lroundf((float)work[y * size + x] + 255.0f - b);
            work[y * size + x] = (uint8_t)clampi(v, 0, 255);
        }
    }

    // 3) contrast check: paper level (median) versus the darkest 0.3% (ink)
    int hist[256];
    memset(hist, 0, sizeof(hist));
    for (int i = 0; i < n; ++i) hist[work[i]]++;
    int ink_lvl = 0, paper_lvl = 255, acc2 = 0;
    for (int v = 0; v < 256; ++v) { acc2 += hist[v]; if (acc2 > n * 3 / 1000) { ink_lvl = v; break; } }
    acc2 = 0;
    for (int v = 0; v < 256; ++v) { acc2 += hist[v]; if (acc2 >= n / 2) { paper_lvl = v; break; } }
    r->lo = ink_lvl; r->hi = paper_lvl;
    if (paper_lvl - ink_lvl < min_contrast) { r->reason = "low contrast / no ink"; return false; }

    // 4) normalise so that ink = bright (255) and paper = dark (0)
    const int range = paper_lvl - ink_lvl;
    for (int i = 0; i < n; ++i) {
        const int v = (paper_lvl - (int)work[i]) * 255 / range;
        work[i] = (uint8_t)clampi(v, 0, 255);
    }

    // 5) Otsu threshold
    int h2[256];
    memset(h2, 0, sizeof(h2));
    for (int i = 0; i < n; ++i) h2[work[i]]++;
    float sum = 0;
    for (int t = 0; t < 256; ++t) sum += (float)t * h2[t];
    float sumB = 0, best = -1.0f;
    int wB = 0, thr = 128;
    for (int t = 0; t < 256; ++t) {
        wB += h2[t];
        if (wB == 0) continue;
        const int wF = n - wB;
        if (wF == 0) break;
        sumB += (float)t * h2[t];
        const float mB = sumB / wB, mF = (sum - sumB) / wF;
        const float var = (float)wB * (float)wF * (mB - mF) * (mB - mF);
        if (var > best) { best = var; thr = t; }
    }
    r->otsu = thr;

    // 6) binary ink mask (ignore the border band: shadows, page edge)
    int fg = 0;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const bool border = (y < kBorder || y >= size - kBorder || x < kBorder || x >= size - kBorder);
            const bool ink = !border && work[y * size + x] > thr;
            work[y * size + x] = ink ? 255 : 0;
            fg += ink ? 1 : 0;
        }
    }
    r->fg_pixels = fg;
    if (fg < n / 300) { r->reason = "too little ink"; return false; }
    if (fg > n * 40 / 100) { r->reason = "too much dark area (shadow?)"; return false; }

    // 7) thicken strokes (pen lines are thinner than MNIST strokes)
    uint8_t* a = work;
    uint8_t* b = tmp;
    for (int it = 0; it < dilate_iter; ++it) {
        dilate3x3(a, b, size);
        uint8_t* t = a; a = b; b = t;
    }
    uint8_t* m = a;

    // 8) remove stray marks: keep only parts that are big compared with the biggest part
    int kept = 0, removed = 0;
    if (!clean_parts(m, b, size, kMinPartPct, &kept, &removed)) { r->reason = "too many small marks"; return false; }
    r->parts_removed = removed;

    // 9) bounding box from row/column projections (ignores single specks)
    int rows[kMaxRoi], cols[kMaxRoi];
    memset(rows, 0, sizeof(int) * size);
    memset(cols, 0, sizeof(int) * size);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x)
            if (m[y * size + x]) { rows[y]++; cols[x]++; }
    int x0 = -1, x1 = -1, y0 = -1, y1 = -1;
    for (int i = 0; i < size; ++i) {
        if (rows[i] >= 2) { if (y0 < 0) y0 = i; y1 = i; }
        if (cols[i] >= 2) { if (x0 < 0) x0 = i; x1 = i; }
    }
    if (x0 < 0 || y0 < 0) { r->reason = "no blob"; return false; }
    const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    r->bbox_w = bw; r->bbox_h = bh;
    const int longest = bw > bh ? bw : bh;
    if (longest < size / 6) { r->reason = "blob too small"; return false; }
    if (bw > size * 9 / 10 && bh > size * 9 / 10) { r->reason = "blob fills ROI (noise or shadow)"; return false; }

    // 10) "is this a digit?" checks (pen strokes are thin, digits are taller than wide)
    r->fill_pct = kept * 100 / (bw * bh);
    if (bh * 100 > size * kTooBigPct) { r->reason = "digit too big: move the camera back"; return false; }
    if (bw * 100 > size * kMaxBoxPct && bh * 100 > size * kMaxBoxPct) { r->reason = "shape too big and wide for a digit"; return false; }
    if (bw * 100 > bh * kMaxAspectPct) { r->reason = "shape too wide for a digit"; return false; }
    if (r->fill_pct > kMaxFillPct) { r->reason = "shape too solid (not pen strokes)"; return false; }

    // 11) scale the longest side to 20 px (area averaging keeps soft edges)
    const float s = 20.0f / (float)longest;
    int dw = (int)lroundf(bw * s), dh = (int)lroundf(bh * s);
    dw = clampi(dw, 1, 20); dh = clampi(dh, 1, 20);
    uint8_t img[28 * 28];
    memset(img, 0, sizeof(img));
    const int ox = (28 - dw) / 2, oy = (28 - dh) / 2;
    for (int dy = 0; dy < dh; ++dy) {
        int sy0 = y0 + dy * bh / dh, sy1 = y0 + (dy + 1) * bh / dh;
        if (sy1 <= sy0) sy1 = sy0 + 1;
        for (int dx = 0; dx < dw; ++dx) {
            int sx0 = x0 + dx * bw / dw, sx1 = x0 + (dx + 1) * bw / dw;
            if (sx1 <= sx0) sx1 = sx0 + 1;
            int total = 0, cnt = 0;
            for (int yy = sy0; yy < sy1; ++yy)
                for (int xx = sx0; xx < sx1; ++xx) { total += m[yy * size + xx]; ++cnt; }
            img[(oy + dy) * 28 + (ox + dx)] = (uint8_t)(total / cnt);
        }
    }

    // 12) make the strongest pixel 255, then centre by centre of mass
    int maxv = 0;
    for (int i = 0; i < 784; ++i) if (img[i] > maxv) maxv = img[i];
    if (maxv == 0) { r->reason = "empty after scaling"; return false; }
    for (int i = 0; i < 784; ++i) img[i] = (uint8_t)(img[i] * 255 / maxv);
    float mass = 0, cx = 0, cy = 0;
    for (int y = 0; y < 28; ++y)
        for (int x = 0; x < 28; ++x) {
            const float v = img[y * 28 + x];
            mass += v; cx += v * x; cy += v * y;
        }
    cx /= mass; cy /= mass;
    const int shx = (int)lroundf(13.5f - cx), shy = (int)lroundf(13.5f - cy);
    for (int y = 0; y < 28; ++y)
        for (int x = 0; x < 28; ++x) {
            const int nx = x + shx, ny = y + shy;
            if (nx >= 0 && nx < 28 && ny >= 0 && ny < 28) out28[ny * 28 + nx] = img[y * 28 + x];
        }
    r->ok = true;
    return true;
}

}  // namespace digit
