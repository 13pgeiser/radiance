/* gguf_writer.h -- GGUF v3 files written by tests: header keys and tensors, the tensors' bytes as
 * the caller built them, and the Q8_0, Q4_K and Q6_K blocks of llama.cpp's quantisation built from
 * values whose scales the caller fixes.
 *
 * A block is built, not fitted: the caller chooses each block's scales and draws its values from
 * the grid they span (block_value of a code), and block_tensor solves every value back to its
 * code and checks it lands exactly. The values a block decodes to are then known to the bit before
 * any reader sees the file, from ggml's own definition of the format (ggml-quants.c,
 * dequantize_row_q8_0, _q4_K and _q6_K), with no quantiser in between. */
#pragma once
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace ggufw {

/* The value types of a header key (gguf.h, gguf_type). */
enum : uint32_t { kU32 = 4, kI32 = 5, kF32 = 6, kBool = 7, kStr = 8, kArr = 9 };

/* A header key. A number is `num`, a string strs[0]; an array (type kArr) holds `strs` when its
 * element type `elem` is kStr, else `ints` as kU32, kI32 or kBool elements. */
struct GKv {
    std::string key;
    uint32_t type;
    double num = 0;
    std::vector<std::string> strs;
    uint32_t elem = kStr;
    std::vector<int64_t> ints;
};

inline GKv kv_str(const std::string& k, const std::string& v) { return { k, kStr, 0, { v } }; }
inline GKv kv_u32(const std::string& k, uint32_t v) { return { k, kU32, (double)v, {} }; }
inline GKv kv_f32(const std::string& k, float v) { return { k, kF32, (double)v, {} }; }
inline GKv kv_bool(const std::string& k, bool v) { return { k, kBool, v ? 1.0 : 0.0, {} }; }
inline GKv kv_strs(const std::string& k, const std::vector<std::string>& v) {
    return { k, kArr, 0, v };
}
inline GKv kv_ints(const std::string& k, uint32_t elem, const std::vector<int64_t>& v) {
    return { k, kArr, 0, {}, elem, v };
}

/* The tensor types built here (ggml.h, ggml_type). */
enum : uint32_t { kTypeF32 = 0, kTypeQ8_0 = 8, kTypeQ4_K = 12, kTypeQ6_K = 14 };

struct GTensor {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> ne;          /* fastest dimension first, as GGUF stores it */
    std::vector<uint8_t> bytes;
};

inline void put_bytes(std::string* b, const void* p, size_t n) { b->append((const char*)p, n); }
inline void put_str(std::string* b, const std::string& s) {
    const uint64_t n = s.size();
    put_bytes(b, &n, 8);
    b->append(s);
}
inline void put_int(std::string* b, uint32_t type, int64_t v) {
    if (type == kBool) {
        const uint8_t x = v ? 1 : 0;
        put_bytes(b, &x, 1);
    } else if (type == kI32) {
        const int32_t x = (int32_t)v;
        put_bytes(b, &x, 4);
    } else {
        const uint32_t x = (uint32_t)v;
        put_bytes(b, &x, 4);
    }
}

/* A GGUF v3 file of `kvs` and `ts`, every tensor at a 32-byte aligned offset. */
inline bool write_gguf(const std::string& path, const std::vector<GKv>& kvs,
                       const std::vector<GTensor>& ts) {
    std::string b = "GGUF";
    const uint32_t ver = 3;
    const uint64_t nt = ts.size(), nk = kvs.size();
    put_bytes(&b, &ver, 4);
    put_bytes(&b, &nt, 8);
    put_bytes(&b, &nk, 8);
    for (const GKv& kv : kvs) {
        put_str(&b, kv.key);
        put_bytes(&b, &kv.type, 4);
        if (kv.type == kF32) {
            const float v = (float)kv.num;
            put_bytes(&b, &v, 4);
        } else if (kv.type == kStr) {
            put_str(&b, kv.strs.at(0));
        } else if (kv.type == kArr) {
            put_bytes(&b, &kv.elem, 4);
            const uint64_t n = kv.elem == kStr ? kv.strs.size() : kv.ints.size();
            put_bytes(&b, &n, 8);
            if (kv.elem == kStr)
                for (const std::string& s : kv.strs) put_str(&b, s);
            else
                for (int64_t v : kv.ints) put_int(&b, kv.elem, v);
        } else {
            put_int(&b, kv.type, (int64_t)kv.num);
        }
    }
    uint64_t off = 0;
    for (const GTensor& t : ts) {
        put_str(&b, t.name);
        const uint32_t nd = (uint32_t)t.ne.size();
        put_bytes(&b, &nd, 4);
        for (uint64_t d : t.ne) put_bytes(&b, &d, 8);
        put_bytes(&b, &t.type, 4);
        put_bytes(&b, &off, 8);
        off += (t.bytes.size() + 31) / 32 * 32;
    }
    while (b.size() % 32) b.push_back('\0');
    for (const GTensor& t : ts) {
        b.append((const char*)t.bytes.data(), t.bytes.size());
        while (b.size() % 32) b.push_back('\0');
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    return std::fclose(f) == 0 && ok;
}

/* ------------------------------------------------------------------ blocks */

/* What one block is built with: the f16 super-scale `d`, Q4_K's f16 super-minimum `dmin`, and the
 * sub-block scales `sc` (Q4_K: 8 of 6 bits, one a 32 values; Q6_K: 16 signed bytes, one a 16) and
 * Q4_K's minima `m` (8 of 6 bits). Q8_0 reads `d` alone. */
struct BlockScales {
    float d = 0, dmin = 0;
    int sc[16] = {}, m[8] = {};
};

inline int64_t block_values(uint32_t type) { return type == kTypeQ8_0 ? 32 : 256; }
inline int64_t block_bytes(uint32_t type) {
    return type == kTypeQ8_0 ? 34 : type == kTypeQ4_K ? 144 : 210;
}
/* The codes a value can have: Q8_0's signed byte, Q4_K's nibble, Q6_K's six bits (biased by 32). */
inline int code_min(uint32_t type) { return type == kTypeQ8_0 ? -128 : 0; }
inline int code_max(uint32_t type) { return type == kTypeQ8_0 ? 127 : type == kTypeQ4_K ? 15 : 63; }

inline float f16_round(float v) { return rad_f16_to_f32(rad_f32_to_f16(v)); }

/* Value `e` of a block with code `q`, in ggml's f32 order: d * q at Q8_0, (d * sc) * q - dmin * m
 * at Q4_K, (d * sc) * (q - 32) at Q6_K, the super-scales as their f16 holds them. */
inline float block_value(uint32_t type, const BlockScales& s, int64_t e, int q) {
    const float d = f16_round(s.d);
    if (type == kTypeQ8_0) return d * (float)q;
    if (type == kTypeQ4_K)
        return d * (float)s.sc[e / 32] * (float)q - f16_round(s.dmin) * (float)s.m[e / 32];
    return d * (float)s.sc[e / 16] * (float)(q - 32);
}

/* One block's bytes from its codes, laid out as ggml's block_q8_0, block_q4_K and block_q6_K. */
inline void put_block(std::vector<uint8_t>* out, uint32_t type, const BlockScales& s,
                      const int* q) {
    auto put16 = [&](float v) {
        const uint16_t h = rad_f32_to_f16(v);
        out->push_back((uint8_t)h);
        out->push_back((uint8_t)(h >> 8));
    };
    if (type == kTypeQ8_0) {
        put16(s.d);
        for (int i = 0; i < 32; ++i) out->push_back((uint8_t)(int8_t)q[i]);
    } else if (type == kTypeQ4_K) {
        put16(s.d);
        put16(s.dmin);
        /* get_scale_min_k4: sub-blocks 0..3 in the low six bits of bytes 0..3 (scales) and 4..7
         * (minima); 4..7 in the nibbles of bytes 8..11, their top two bits in the top two bits of
         * bytes 0..3 and 4..7. */
        uint8_t sm[12] = {};
        for (int j = 0; j < 4; ++j) {
            sm[j] = (uint8_t)(s.sc[j] & 63);
            sm[j + 4] = (uint8_t)(s.m[j] & 63);
        }
        for (int j = 4; j < 8; ++j) {
            sm[j + 4] = (uint8_t)((s.sc[j] & 15) | ((s.m[j] & 15) << 4));
            sm[j - 4] |= (uint8_t)((s.sc[j] >> 4) << 6);
            sm[j] |= (uint8_t)((s.m[j] >> 4) << 6);
        }
        out->insert(out->end(), sm, sm + 12);
        /* 64 values a 32 bytes: the first 32 in the low nibbles, the next 32 in the high. */
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 32; ++l)
                out->push_back((uint8_t)(q[64 * j + l] | (q[64 * j + 32 + l] << 4)));
    } else {
        /* 128 values a half: ql's low nibbles hold values l and l + 32, its high nibbles l + 64
         * and l + 96; qh the top two bits of all four. */
        uint8_t ql[128] = {}, qh[64] = {};
        for (int n = 0; n < 2; ++n)
            for (int l = 0; l < 32; ++l) {
                const int* v = q + 128 * n + l;
                ql[64 * n + l] = (uint8_t)((v[0] & 15) | ((v[64] & 15) << 4));
                ql[64 * n + 32 + l] = (uint8_t)((v[32] & 15) | ((v[96] & 15) << 4));
                qh[32 * n + l] = (uint8_t)((v[0] >> 4) | ((v[32] >> 4) << 2) |
                                           ((v[64] >> 4) << 4) | ((v[96] >> 4) << 6));
            }
        out->insert(out->end(), ql, ql + 128);
        out->insert(out->end(), qh, qh + 64);
        for (int i = 0; i < 16; ++i) out->push_back((uint8_t)(int8_t)s.sc[i]);
        put16(s.d);
    }
}

/* A [rows, cols] tensor of `type` holding `v` (row-major), block b (counted row-major over the
 * whole tensor) built with scales(b). Every value must be one its block's grid gives; the first
 * that is not is named in `why` and the tensor comes back without bytes. */
inline GTensor block_tensor(const std::string& name, uint32_t type, int64_t rows, int64_t cols,
                            const std::vector<float>& v,
                            const std::function<BlockScales(int64_t)>& scales,
                            std::string* why = nullptr) {
    GTensor t{ name, type, { (uint64_t)cols, (uint64_t)rows }, {} };
    const int64_t per = block_values(type);
    if (cols % per != 0 || (int64_t)v.size() != rows * cols) {
        if (why) *why = name + ": " + std::to_string(cols) + " columns are no whole blocks";
        return t;
    }
    t.bytes.reserve((size_t)(rows * cols / per * block_bytes(type)));
    std::vector<int> q((size_t)per);
    for (int64_t b = 0; b < rows * cols / per; ++b) {
        const BlockScales s = scales(b);
        for (int64_t e = 0; e < per; ++e) {
            const float x = v[(size_t)(b * per + e)];
            float step = f16_round(s.d), base = 0.0f;
            if (type == kTypeQ4_K) {
                step *= (float)s.sc[e / 32];
                base = -f16_round(s.dmin) * (float)s.m[e / 32];
            } else if (type == kTypeQ6_K) {
                step *= (float)s.sc[e / 16];
            }
            int c = type == kTypeQ6_K ? 32 : 0;
            if (step != 0.0f) c += (int)std::lround((x - base) / step);
            if (c < code_min(type) || c > code_max(type) || block_value(type, s, e, c) != x) {
                if (why)
                    *why = name + ": value " + std::to_string(b * per + e) + " (" +
                           std::to_string(x) + ") is not on its block's grid";
                t.bytes.clear();
                return t;
            }
            q[(size_t)e] = c;
        }
        put_block(&t.bytes, type, s, q.data());
    }
    return t;
}

/* A one- or two-dimensional f32 tensor of `v`, [rows, cols] row-major (rows 0 for a vector). */
inline GTensor f32_tensor(const std::string& name, const std::vector<float>& v,
                          int64_t rows = 0) {
    GTensor t{ name, kTypeF32, {}, std::vector<uint8_t>(v.size() * sizeof(float)) };
    if (rows > 0) t.ne = { (uint64_t)((int64_t)v.size() / rows), (uint64_t)rows };
    else t.ne = { (uint64_t)v.size() };
    if (!v.empty()) std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    return t;
}

}  /* namespace ggufw */
