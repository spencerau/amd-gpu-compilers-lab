#pragma once
// Host-side helpers for checking GPU results against a CPU reference.
// Functions are `inline` so several files can include this header without
// duplicate-definition errors at link time.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>

// Fill p[0..n) with uniform random floats in [lo, hi).
// The fixed default seed gives the same inputs on every run and every GPU.
inline void fill_random(float* p, size_t n, float lo = -1.0f, float hi = 1.0f,
                        unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (size_t i = 0; i < n; i++) p[i] = dist(rng);
}

// Compare actual (GPU) against expected (CPU) element by element.
// An element passes if |actual - expected| <= atol + rtol * |expected|.
// Prints the first few mismatches and the max absolute error; returns true on pass.
inline bool check_close(const char* name, const float* expected, const float* actual,
                        size_t n, double atol = 1e-5, double rtol = 1e-5,
                        int max_print = 5) {
    size_t bad = 0;
    double max_err = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = expected[i];
        double a = actual[i];
        double diff = std::fabs(a - e);
        if (std::isnan(diff) || diff > max_err) max_err = diff;  // a NaN sticks
        // Written as !(diff <= tol), not diff > tol: any comparison with NaN is
        // false, so this way a NaN result counts as a failure.
        if (!(diff <= atol + rtol * std::fabs(e))) {
            if (bad < (size_t)max_print)
                printf("  mismatch [%zu]: expected %.7g, got %.7g\n", i, e, a);
            bad++;
        }
    }
    if (bad == 0) {
        printf("%-24s PASS  (max abs err %.3e)\n", name, max_err);
        return true;
    }
    printf("%-24s FAIL  %zu / %zu mismatches (max abs err %.3e)\n", name, bad, n, max_err);
    return false;
}
