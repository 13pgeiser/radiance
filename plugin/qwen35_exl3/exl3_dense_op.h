#ifndef EXL3_DENSE_OP_H
#define EXL3_DENSE_OP_H

#include <cstdio>
#include "exl3_encoding.h"
#include <rad_abi.h>
#include <rad_builder.h>
#include <vector>

namespace qwen35_exl3 {

/* One-line op name switch for dense EXL3 projections */
#ifndef EXL3_DENSE_OP_NAME
#define EXL3_DENSE_OP_NAME "exl3_dense"
#endif

constexpr const char* kExl3DenseOp = EXL3_DENSE_OP_NAME;

/* Holds declared weight handle for an EXL3 linear projection */
struct Exl3DenseWeight {
    /* Three single-plane weights of the SAME container tensor: a weight declared over one plane
     * is stored as it lies (RAD_E_UNSUPPORTED), which is what lets the loader read it where it
     * is. A joined multi-plane weight would have to be materialised and is refused on the mapped
     * tier. */
    rad_weight w_codes = 0, w_suh = 0, w_svh = 0;

    /* BF16 fallback if unquantized */
    rad_weight w_bf16 = 0;

    bool is_exl3 = false;
    int bits = 4;
    int codebook = EXL3_CB_MUL1;
    const char* cb_name = "mul1";
    const char* dtype_str = "exl3k4";
};

/* Helper to declare a single weight for EXL3 (or fallback to BF16) */
inline int decl_exl3_weight(RadBuilder* b, const char* name, int64_t rows, int64_t cols,
                            int shard, RadWeightGroup grp, const char* source,
                            int n_parts, const int64_t* parts, int64_t world,
                            Exl3DenseWeight* out) {
    if (!b || !name || !out) return RAD_E_INVAL;
    *out = Exl3DenseWeight{};

    /* With one rank there is nothing to shard: an unsharded declaration is the container's own
     * bytes, which is the only form the mapped tier accepts. */
    if (world <= 1) shard = RAD_SHARD_NONE;

    RadEncoding enc{};
    int64_t logical_shape[RAD_MAX_RANK] = {0};
    uint32_t rank = 0;
    int bits = 4;
    int codebook = EXL3_CB_MUL1;
    int stacked = 0;

    int status = rad_weight_encoding(b, source ? source : name, &enc, logical_shape, &rank);
    if (status == RAD_OK && rad_enc_is(&enc, EXL3_SCHEME)) {
        out->is_exl3 = true;
        if (exl3_encoding_read(&enc, &bits, &codebook, &stacked) != RAD_OK) {
            return RAD_E_FORMAT;
        }
        out->bits = bits;
        out->codebook = codebook;
        out->cb_name = exl3_codebook_name(codebook);
        out->dtype_str = exl3_gemm_dtype(bits);

        /* Enforce 128-alignment */
        if ((rows % 128 != 0) || (cols % 128 != 0)) {
            return RAD_E_SHAPE;
        }

        /* Exactly ONE weight per EXL3 projection:
         * name = the logical tensor
         * source = nullptr (or source if aliased)
         * planes = "codes,suh,svh"
         * dtype = the codes plane's core dtype (e.g. RAD_U3..RAD_U6 via exl3_codes_dtype)
         * shape = logical [rows, cols]
         */
        /* Three declarations over the same stored tensor, one plane each. Each declaration gets
         * its own name (one stored buffer each) and names the container entry as its source. */
        const char* src_name = source ? source : name;
        char n_codes[RAD_ENC_STR * 2], n_suh[RAD_ENC_STR * 2], n_svh[RAD_ENC_STR * 2];
        snprintf(n_codes, sizeof n_codes, "%s.codes", name);
        snprintf(n_suh,   sizeof n_suh,   "%s.suh",   name);
        snprintf(n_svh,   sizeof n_svh,   "%s.svh",   name);
        RadWeightDecl dc{};
        dc.source = src_name;
        dc.planes = "codes";
        dc.dtype  = exl3_codes_dtype(bits);
        dc.rank   = 2;
        dc.shape[0] = rows;
        dc.shape[1] = cols;
        dc.access = RAD_ACCESS_PER_TOKEN;
        dc.shard  = shard;
        dc.group  = grp;
        if (n_parts > 0 && parts) {
            dc.n_row_parts = n_parts;
            for (int i = 0; i < n_parts; ++i) dc.row_parts[i] = parts[i];
        }
        out->w_codes = rad_decl_weight(b, n_codes, &dc);

        RadWeightDecl ds{};
        ds.source = src_name;
        ds.planes = "suh";
        ds.dtype  = RAD_F16;
        ds.rank   = 2;
        ds.shape[0] = 1;
        ds.shape[1] = (shard == RAD_SHARD_COL && world > 1) ? cols * world : cols;
        ds.access = RAD_ACCESS_PER_TOKEN;
        ds.shard  = RAD_SHARD_NONE;   /* the container stores the scale planes whole */
        ds.group  = grp;
        out->w_suh = rad_decl_weight(b, n_suh, &ds);

        RadWeightDecl dv{};
        dv.source = src_name;
        dv.planes = "svh";
        dv.dtype  = RAD_F16;
        dv.rank   = 2;
        dv.shape[0] = (shard == RAD_SHARD_ROW && world > 1) ? rows * world : rows;
        dv.shape[1] = 1;
        dv.access = RAD_ACCESS_PER_TOKEN;
        dv.shard  = RAD_SHARD_NONE;   /* the container stores the scale planes whole */
        dv.group  = grp;
        out->w_svh = rad_decl_weight(b, n_svh, &dv);
    } else {
        out->is_exl3 = false;
        if (n_parts > 0 && parts) {
            out->w_bf16 = rad::arch::decl_w_n(b, name, RAD_BF16, {rows, cols},
                                              RAD_ACCESS_PER_TOKEN, shard, grp, 0, parts, n_parts);
        } else {
            out->w_bf16 = rad::arch::decl_w(b, name, RAD_BF16, {rows, cols},
                                            RAD_ACCESS_PER_TOKEN, shard, grp);
        }
    }
    return RAD_OK;
}

/* Helper to declare projection op: exl3_dense (if EXL3) or gemm_nt (if BF16) */
inline rad_op decl_exl3_proj(RadBuilder* b, int64_t max_tok, int64_t N, int64_t K,
                             const char* default_dtype, const Exl3DenseWeight& wt,
                             rad_buf in_act, rad_buf out_act) {
    if (wt.is_exl3) {
        RadParam params[] = {
            RAD_RANGE("M", 1, max_tok),
            RAD_INT("N", N),
            RAD_INT("K", K),
            RAD_STR("dtype", wt.dtype_str),
            RAD_STR("codebook", wt.cb_name)
        };
        rad_weight wts[3] = { wt.w_codes, wt.w_suh, wt.w_svh };
        rad_op op = rad_decl_op(b, kExl3DenseOp, params, 5, wts, 3);
        return rad::arch::rw(b, op, { in_act }, { out_act });
    } else {
        RadParam params[] = {
            RAD_RANGE("M", 1, max_tok),
            RAD_INT("N", N),
            RAD_INT("K", K),
            RAD_STR("dtype", default_dtype)
        };
        rad_op op = rad_decl_op(b, "gemm_nt", params, 4, &wt.w_bf16, 1);
        return rad::arch::rw(b, op, { in_act }, { out_act });
    }
}

/* Helper to issue projection at step time */
inline void issue_exl3_proj(RadCtx* c, rad_op op, int64_t T,
                            const Exl3DenseWeight& wt, rad_buf in_act, rad_buf out_act) {
    if (wt.is_exl3) {
        RAD_ISSUE(c, op, rad::arch::brows(in_act, T),
                  RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                  rad::arch::brows(out_act, T));
    } else {
        RAD_ISSUE(c, op, rad::arch::brows(in_act, T), RAD_W(wt.w_bf16), rad::arch::brows(out_act, T));
    }
}

} /* namespace qwen35_exl3 */

#endif /* EXL3_DENSE_OP_H */
