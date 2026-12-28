// ======================================================================
// ui_helpers.h  -  small pure-C++ helpers for the web page (no ESP-IDF code,
// so they can be tested on a PC).
//   * State            : everything the web page shows
//   * build_state_json : State -> JSON text sent to the browser
//   * rotate_inplace   : rotate a square gray image by 90/180/270 degrees
// ======================================================================
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace ui {

struct State {
    int ok = 0;                      // 1 = a digit was found and classified
    char reason[48] = "starting";    // why there is no digit
    int pred = -1, conf = 0;         // predicted digit, confidence in percent
    int probs[10] = {0};             // percent for each digit 0..9
    int ink = 0, bw = 0, bh = 0;     // ink level (per 1000), digit box size
    int fps = 0, cap_ms = 0, pre_ms = 0, inf_ms = 0;
    int roi = 160, rot = 0, hm = 0, vf = 0, dil = 2, dark = 1;  // current settings
    int minc = 60, fast = 0;         // contrast needed, half-resolution speed mode
    int stable = 0;                  // how many frames in a row gave the same answer
    int fw = 320, fh = 240;          // camera frame size
    uint8_t d28[784] = {0};          // the 28x28 image given to the model
};

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Rotate a square n x n image 90 degrees clockwise, in place.
inline void rotate90cw_inplace(uint8_t* a, int n) {
    for (int i = 0; i < n / 2; ++i) {
        for (int j = i; j < n - 1 - i; ++j) {
            const uint8_t t = a[i * n + j];
            a[i * n + j] = a[(n - 1 - j) * n + i];
            a[(n - 1 - j) * n + i] = a[(n - 1 - i) * n + (n - 1 - j)];
            a[(n - 1 - i) * n + (n - 1 - j)] = a[j * n + (n - 1 - i)];
            a[j * n + (n - 1 - i)] = t;
        }
    }
}

// times = 0..3 (number of 90-degree clockwise turns)
inline void rotate_inplace(uint8_t* a, int n, int times) {
    for (int t = 0; t < (times & 3); ++t) rotate90cw_inplace(a, n);
}

// Halve a square gray image (n x n -> n/2 x n/2) in place by averaging 2x2 blocks.
// The result is stored at the start of the same buffer (safe: we only read ahead of where we write).
inline void downscale2x_inplace(uint8_t* a, int n) {
    const int h = n / 2;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < h; ++x) {
            const int s = a[(2 * y) * n + 2 * x] + a[(2 * y) * n + 2 * x + 1] +
                          a[(2 * y + 1) * n + 2 * x] + a[(2 * y + 1) * n + 2 * x + 1];
            a[y * h + x] = (uint8_t)((s + 2) / 4);
        }
    }
}

// Writes the JSON text into out. Returns its length, or -1 if cap is too small.
inline int build_state_json(char* out, size_t cap, const State& s) {
    char reason[48];
    size_t j = 0;
    for (size_t i = 0; s.reason[i] != '\0' && j + 1 < sizeof(reason); ++i) {
        const char c = s.reason[i];
        reason[j++] = (c == '"' || c == '\\' || c < 32) ? ' ' : c;
    }
    reason[j] = '\0';

    size_t pos = 0;
    auto put = [&](const char* fmt, int a, int b = 0, int c = 0, int d = 0) -> bool {
        const int n = snprintf(out + pos, cap - pos, fmt, a, b, c, d);
        if (n < 0 || (size_t)n >= cap - pos) return false;
        pos += (size_t)n;
        return true;
    };
    auto puts_ = [&](const char* txt) -> bool {
        const size_t L = strlen(txt);
        if (pos + L + 1 > cap) return false;
        memcpy(out + pos, txt, L + 1);
        pos += L;
        return true;
    };
    if (!puts_("{\"reason\":\"")) return -1;
    if (!puts_(reason)) return -1;
    if (!put("\",\"ok\":%d,\"pred\":%d,\"conf\":%d,\"probs\":[", s.ok, s.pred, s.conf)) return -1;
    for (int k = 0; k < 10; ++k)
        if (!put(k ? ",%d" : "%d", s.probs[k])) return -1;
    if (!put("],\"ink\":%d,\"bw\":%d,\"bh\":%d,\"fps\":%d,", s.ink, s.bw, s.bh, s.fps)) return -1;
    if (!put("\"cap\":%d,\"pre\":%d,\"inf\":%d,\"roi\":%d,", s.cap_ms, s.pre_ms, s.inf_ms, s.roi)) return -1;
    if (!put("\"rot\":%d,\"hm\":%d,\"vf\":%d,\"dil\":%d,", s.rot, s.hm, s.vf, s.dil)) return -1;
    if (!put("\"dark\":%d,\"fw\":%d,\"fh\":%d,\"stable\":%d,", s.dark, s.fw, s.fh, s.stable)) return -1;
    if (!put("\"minc\":%d,\"fast\":%d,\"d28\":[", s.minc, s.fast)) return -1;
    for (int i = 0; i < 784; ++i)
        if (!put(i ? ",%d" : "%d", (int)s.d28[i])) return -1;
    if (!puts_("]}")) return -1;
    return (int)pos;
}

}  // namespace ui
