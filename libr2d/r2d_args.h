/* r2d_args.h -- host+device argument, stride and dtype helpers for libr2d.
 *
 * Includes no HIP headers, so the host declaration units (r2d_rows.cpp, r2d_shapes.cpp) compile
 * without ROCm, exactly as an out-of-tree plugin against an installed prefix would.
 */
#ifndef R2D_ARGS_H
#define R2D_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline long long r2d_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline const char* r2d_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

static inline const RadTensor* r2d_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }
static inline const void* r2d_p(const RadTensor* t) { return t ? t->data : nullptr; }
static inline void* r2d_wp(const RadTensor* t) { return t ? t->data : nullptr; }
static inline long long r2d_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}
static inline long long r2d_numel(const RadTensor* t) { return rad_tensor_numel(t); }

static inline int r2d_is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }

/* The row pitch of a [rows, n] operand, or -1 when the operand is not a plain row-major array of
 * that width. Same contract as the other device libraries: a tensor whose last dimension is
 * contiguous reports the stride above it, and a 1-D tensor reports its own width. */
static inline long long r2d_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static inline long long r2d_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? r2d_row_pitch(t) : -1;
}

static inline int r2d_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

static inline int r2d_trace_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_R2D_TRACE"); on = (e && *e && *e != '0'); }
    return on;
}
static inline int r2d_refused(int code, const char* file, int line) {
    if (r2d_trace_on()) std::fprintf(stderr, "[r2d] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define R2D_NO(code) r2d_refused((code), __FILE__, __LINE__)

enum { R2D_GEMM_NOPERAND = 3 };

#endif /* R2D_ARGS_H */
