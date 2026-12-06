/* mguard_wire.h -- Shared POD wire formats for the Zero-Sync GPU Multilingual Vocab Guard.
 *
 * Lives in kernelcommon/mguard/ (installed alongside abi/ headers; RAD_ABI_VERSION stays 48u).
 * Included by core/sample/, libref/, libavx/, libr4d/, and libgeneric/ so host staging and every
 * backend kernel agree byte-for-byte on every buffer layout, both in-tree and out-of-tree.
 *
 * Credit: Guard model derived from `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (Apache 2.0).
 */
#pragma once

#include <cstdint>
#include <cstring>

/* Upper bounds matching core/sample/multilingual_guard.h. */
static constexpr int32_t kRadMguardMaxGroups  = 64;
static constexpr int32_t kRadMguardMaxClasses = 256;
static constexpr int32_t kRadMguardMaxTopK    = 256;

/* Word counts (32-bit u32 words) for each device buffer row. */
static constexpr int32_t kRadMguardStateWords   = 68; /* [0..63]=ema, 64=init, 65=active_group, 66..67=rsv */
static constexpr int32_t kRadMguardRowDescWords = 16; /* 64 B cacheline-aligned per-row descriptor */
static constexpr int32_t kRadMguardCfgWords     = 16; /* 64 B guard config block */
static constexpr int32_t kRadMguardGateWords    = 2;  /* [0]=k_act (i32), [1]=g (f32 bits) */

/* State row word offsets (into uint32_t[68]). */
static constexpr int32_t kRadMguardStateEmaOff   = 0;
static constexpr int32_t kRadMguardStateInitOff  = 64;
static constexpr int32_t kRadMguardStateGroupOff = 65;

/* Per-row descriptor flags (word 2 of RadMguardRowDesc). */
static constexpr uint32_t kRadMguardFlagSuspended     = 1u << 0; /* Guard 1 or Guard 2 active */
static constexpr uint32_t kRadMguardFlagResetState    = 1u << 1; /* Ignore seq_state; start fresh */
static constexpr uint32_t kRadMguardFlagPromptRelax   = 1u << 2; /* Enable 256-bit prompt relax mask */
static constexpr uint32_t kRadMguardFlagCommitInplace = 1u << 3; /* n_pos==1: update seq_state inplace */

/* Per-row descriptor layout (64 bytes == 16 u32 words). */
struct RadMguardRowDesc {
    int32_t  seq_slot;              /* [0, max_seqs), or -1 if row is unguarded */
    int32_t  parent_row;            /* -1 for root row (j==0); [root, row-1] for spec child */
    uint32_t flags;                 /* kRadMguardFlag* bitmask */
    int32_t  n_pos;                 /* Root row: contiguous rows [row, row+n_pos); child: 0 */
    int32_t  top_k;                 /* Candidate top-K in [1, 256] */
    uint32_t reserved[3];           /* 0 */
    uint32_t prompt_relaxed_mask[8];/* 256-bit mask: bit (cls & 31) of word [cls >> 5] */
};

/* Guard config layout (64 bytes == 16 u32 words). */
struct RadMguardCfg {
    float    tau_on;
    float    tau_off;
    float    scale_width;
    float    ema_alpha;
    float    margin_lo;
    float    margin_hi;
    float    native_prob_min;
    float    switch_hysteresis;
    uint32_t n_groups;
    uint32_t n_classes;
    uint32_t n_vocab;               /* Global vocabulary size V */
    float    logit_scale;           /* 1.0f for raw logits */
    uint32_t reserved[4];           /* 0 */
};

/* Per-row gate output layout (8 bytes == 2 u32 words). */
struct RadMguardGate {
    int32_t k_act;                  /* -1 when inactive */
    float   g;                      /* 0.0f when inactive, else in (0, 1] */
};

#ifdef __cplusplus
static_assert(sizeof(RadMguardRowDesc) == (size_t)kRadMguardRowDescWords * 4u,
              "RadMguardRowDesc size mismatch");
static_assert(sizeof(RadMguardCfg) == (size_t)kRadMguardCfgWords * 4u,
              "RadMguardCfg size mismatch");
static_assert(sizeof(RadMguardGate) == (size_t)kRadMguardGateWords * 4u,
              "RadMguardGate size mismatch");
static_assert(alignof(RadMguardRowDesc) == 4u && alignof(RadMguardCfg) == 4u &&
              alignof(RadMguardGate) == 4u,
              "mguard wire POD structs must have 4-byte alignment matching RAD_U32/RAD_I32");
#endif

#if defined(__HIPCC__)
#define RAD_MG_HD __host__ __device__ __forceinline__
#else
#define RAD_MG_HD static inline
#endif

RAD_MG_HD float rad_mg_u32_to_f32(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

RAD_MG_HD uint32_t rad_mg_f32_to_u32(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

RAD_MG_HD float rad_mg_bf16_to_f32(uint16_t u) {
    return rad_mg_u32_to_f32((uint32_t)u << 16);
}

RAD_MG_HD float rad_mg_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return rad_mg_u32_to_f32(bits);
}

RAD_MG_HD bool rad_mg_is_prompt_relaxed(const uint32_t mask[8], uint32_t cls) {
    return cls < 256u && (((mask[cls >> 5] >> (cls & 31u)) & 1u) != 0u);
}

#undef RAD_MG_HD
