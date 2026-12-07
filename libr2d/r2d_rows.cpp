/* r2d_rows.cpp -- kernel row table and plugin exports for libr2d (RDNA2: gfx1030 / gfx1031 /
 * gfx1032, and the `gfx10-3-generic` family target).
 *
 * Op schemas are drawn from abi/rad_op_schemas.h through rad_build_kernel_schema_subset(), so this
 * library declares no schema of its own. Every op libr2d does not implement is left to libgeneric,
 * which the loader ranks immediately behind it (rad_plugin_uses_generic() -> 1).
 */
#include "r2d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <dirent.h>

#include <cstdio>
#include <cstring>

#ifndef R2D_BUILD_TARGET
#  define R2D_BUILD_TARGET "gfx1031"
#endif

/* Between the two device libraries of one machine, a chip-specific BM here wins over libgeneric's
 * row for the same op band regardless of priority, because plugin order is absolute. Priority only
 * orders libr2d's own rows, and every one of them is a whole-op band: nothing in this library is a
 * narrower claim than the generic row it replaces. */
static constexpr int R2D_PRIO = 100;

/* ================================================================== constraints */

/* The bf16 trunk GEMM, every geometry. The two arms split at M: the launch picks the row-streaming
 * decode arm at 16 rows or fewer and the 64x64 tile above that, so one row covers both heights. */
static const RadConstraint cGemmBf16[] = {
    C_IN("dtype", "bf16"),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};

/* Paged attention over a bf16 cache, one row a head width: the lanes split the head into
 * head_dim / 32 elements each, so 64, 128 and 256 are the three the kernel is instantiated for and
 * a card is never handed a height it would have to refuse at launch. */
#define R2D_ATTN_CONS(HD)                                                                        \
    static const RadConstraint cAttnPaged##HD[] = {                                              \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"), C_EQ("head_dim", HD),                  \
        C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),               \
    }
R2D_ATTN_CONS(64);
R2D_ATTN_CONS(128);
R2D_ATTN_CONS(256);
#undef R2D_ATTN_CONS

/* ================================================================== rows */

static const RadKernelInfo kKernels[] = {
    ROW_DEV_NOTUNE("r2d_gemm_bf16", "gemm_nt", "gemm",
                   "RDNA2 wave32 bf16 GEMM: weight-row streaming decode arm (M<=16) and a 64x64 "
                   "LDS tile above it, f32 MACs in ascending k",
                   "dtype=bf16, any M, N, K", "bf16 a, b -> bf16 y",
                   R2D_PRIO, cGemmBf16,
                   /* launch, scratch, layout, relayout, opd_shape (ROW_DEV_NOTUNE supplies the
                    * tunable axes and init/fini) */
                   r2d_rad_gemm_bf16, nullptr, nullptr, nullptr, r2d_shape_gemm_bf16),

    ROW_DEV_NOTUNE("r2d_attn_paged_h64", "attn_paged", "attn",
                   "RDNA2 wave32 paged attention, head 64: one wave a (row, head), online softmax, "
                   "each KV byte read once",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim=64, any gqa/block_size/q_len",
                   "bf16 q, bf16 paged kv, i32 block table and seqused -> bf16 out",
                   R2D_PRIO, cAttnPaged64,
                   r2d_rad_attn_paged, nullptr, nullptr, nullptr, r2d_shape_attn_paged),

    ROW_DEV_NOTUNE("r2d_attn_paged_h128", "attn_paged", "attn",
                   "RDNA2 wave32 paged attention, head 128",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim=128, any gqa/block_size/q_len",
                   "bf16 q, bf16 paged kv, i32 block table and seqused -> bf16 out",
                   R2D_PRIO, cAttnPaged128,
                   r2d_rad_attn_paged, nullptr, nullptr, nullptr, r2d_shape_attn_paged),

    ROW_DEV_NOTUNE("r2d_attn_paged_h256", "attn_paged", "attn",
                   "RDNA2 wave32 paged attention, head 256 (Gemma 4's sliding width, Qwen3.5's)",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim=256, any gqa/block_size/q_len",
                   "bf16 q, bf16 paged kv, i32 block table and seqused -> bf16 out",
                   R2D_PRIO, cAttnPaged256,
                   r2d_rad_attn_paged, nullptr, nullptr, nullptr, r2d_shape_attn_paged),
};

/* ================================================================== plugin exports */

static const RadKernelSchemaSubset& r2d_schemas() {
    static const RadKernelSchemaSubset s =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return s;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr2d",
    "0.1.0",
    "RDNA2 (gfx103x) wave32 kernel library",
    R2D_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
/* The hardware-neutral rows this library does not implement are libgeneric's. */
extern "C" int rad_plugin_uses_generic(void) { return 1; }

extern "C" int rad_kernel_schema_count(void) { return r2d_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const auto& s = r2d_schemas();
    return (i >= 0 && i < s.count) ? s.items[i] : nullptr;
}

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return (i >= 0 && i < NELEM(kKernels)) ? &kKernels[i] : nullptr;
}

/* Open iff KFD reports an RDNA2 card: gfx_target_version 100300..100306 is gfx1030..gfx1036. Every
 * other machine declines, which is how one installation carries a library per family: the loader
 * unloads this one and carries on with the rest. */
extern "C" int rad_plugin_open(void) {
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return RAD_E_UNSUPPORTED;
    bool found = false;
    while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        std::snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/properties",
                      e->d_name);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "gfx_target_version %llu", &v) == 1) {
                if (v >= 100300ull && v <= 100306ull) found = true;
                break;
            }
        }
        std::fclose(f);
        if (found) break;
    }
    closedir(d);
    return found ? RAD_OK : RAD_E_UNSUPPORTED;
}

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    return k->scratch == nullptr ? 1 : 0;
}
