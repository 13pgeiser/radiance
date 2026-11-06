/* exl3i_twopass_xref.c -- rad-exl3-mix's oracle (v3/infer/ref/exl3i_ref.c, the quantizer side's) compiled in beside the
 * plugin's (common/exl3i_decode.c) under other names, for the host test's cross-check (section A). Built only when
 * CMake is given EXL3I_XREF_C (the file's path): the fork does not carry rad-exl3-mix. */
#define exl3i_frac_mask xref_frac_mask
#define exl3i_salt xref_salt
#define exl3i_codebook xref_codebook
#define exl3i_perm xref_perm
#define exl3i_decode_tile xref_decode_tile
#include EXL3I_XREF_C

/* the file's codebooks: mul1 and mul1i8, and mul1i4 (cb 2) once it defines EXL3I_REF_CB_I4 (rad-exl3-mix w53's patch) */
#ifdef EXL3I_REF_CB_I4
const int xref_n_cb = 3;
#else
const int xref_n_cb = 2;
#endif
