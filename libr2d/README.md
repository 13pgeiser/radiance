# libr2d

libr2d is radiance's kernel library for RDNA2, the gfx103x family: `gfx1030` (RX 6800/6900,
Navi 21), `gfx1031` (RX 6700 XT, Navi 22), `gfx1032` (RX 6600, Navi 23), `gfx1033`/`gfx1034` (the
mobile and refresh parts) and `gfx10-3-generic`, the code object for a gfx10.3 card the build did
not name. It claims `^gfx103` and `^gfx10-3`; every other card is declined by `rad_plugin_open`,
which reads the KFD topology, so an installation carrying several device libraries keeps one.

## What RDNA2 gives a GEMM

Nothing that a matrix op can call its own. There is no MFMA (CDNA), no WMMA (RDNA3), no fp8
hardware, and no bf16 arithmetic at all. What is left is the VOP3P dot family, one instruction a
cycle a lane:

| instruction | MACs an instruction | where it applies |
|---|---|---|
| `v_mac_f32` | 1 | any pair of f32 operands |
| `v_dot2_f32_f16` | 2 | f16 operands into an f32 accumulator |
| `v_dot4_i32_i8` | 4 | i8 operands into an i32 accumulator (exact) |

so an RDNA2 GEMM is a VALU kernel whose arithmetic is the same instruction stream a matrix core
replaces on other families, and whose ceiling is 2 fp32 FLOPs a lane a cycle (13.1 TFLOP/s on
gfx1031's 40 CUs at 2.5 GHz) rather than the 100+ TFLOP/s a wave-matrix op reaches. A decode step is
bandwidth-bound anyway: at M = 1 the kernel moves the weight's bytes and nothing else, so the first
goal here is to read them once, coalesced, and the second is to spend them well at prefill heights.

Two further properties shape the kernels: wave32 is the native width (a wave64 is executed as two
cycles of the same VALU), and a CU has 64 KiB of LDS and no asynchronous global-to-LDS copy, so a
tile is loaded by the lanes that read it, behind a barrier.

## Rows

| op | row | geometry |
|---|---|---|
| `gemm_nt` | `r2d_gemm_bf16` | `dtype=bf16`, any `M`, `N`, `K` |
| `gemm_nt_bias` | `r2d_gemm_bias_bf16` | `dtype=bf16`, `act` none/`gelu`/`gelu_tanh`, bf16 or f32 bias, any `M`, `N`, `K`, `res` may be `y` |
| `attn_paged` | `r2d_attn_paged_h64` / `_h128` / `_h256` | `q_dtype=bf16`, `kv_dtype=bf16`, head 64/128/256, any `gqa`, `block_size`, `q_len`; causal, sliding window, ragged `cu_seqlens` |
| `attn_dense` | `r2d_attn_dense_q64` | `dtype=bf16`, head 64, `causal=0`, any `gqa` and ragged `cu_seqlens`; one thread a query row, the key rows amortized over the wave's 32 rows |
| `attn_dense` | `r2d_attn_dense_h64` / `_h128` / `_h256` | `dtype=bf16`, head 64/128/256, any `gqa` and ragged `cu_seqlens`; causal, `window`, `window_right`, `block`, `cu_div` as bounds |
| `logits_gemm` | `r2d_logits_gemm_bf16` | `dtype=bf16`, `n_embd <= 2048`, any `M` and `n_vocab` |
| `gdn_kkt_solve` | `r2d_gdn_kkt_solve_k128_c64` | head_k 128, chunk 64 |
| `gdn_chunk_scan` | `r2d_gdn_chunk_scan_k128_v128_c64` | head_k 128, head_v 128, chunk 64, f32 or f16 state |
| `gdn_recurrent_update` | `r2d_gdn_recurrent_update_k128_v128_bf16` | head_k 128, head_v 128, `state_form=per_candidate` |

`r2d_gemm_bf16` has two arms behind one row, because a GEMM sees one row at decode and thousands in
a prefill chunk:

- **decode**, `M <= 16`: KL = 8 lanes walk one weight row (128 B a step), the weight dword is
  reused across all MT activation rows staged in LDS, and the K reduction is a three-step lane XOR.
  Eight waves a block cover 32 weight rows, so the coalescing holds from `N = 96` to `N = 262144`.
- **tiled**, `M >= 17`: a 64 x 64 tile of the output, four waves, each wave a 32 x 32 quarter and
  each lane 4 rows by 8 columns (32 f32 accumulators). Both operands are staged in LDS per
  32-element K stage with a 20-dword stride, whose rows land on banks 20 apart -- distinct in their
  low five bits for the 8 rows a lane group reads -- so neither fetch replays. One lane does 256
  MACs for 48 LDS dwords.

`r2d_gemm_bias_bf16` is the same tile over a different store, and it is what a vision tower is
made of: every linear of a Qwen-VL block is `gemm_nt_bias`, and the residual is usually the
output's own buffer. The store rounds where the unfused chain of three tensors rounds -- the
biased product, then the activation of that stored value, then the residual add -- and it runs in
the thread that owns the element, after the whole product is in its registers, which is what makes
`res` aliasing `y` safe. The activations are OCML's `erff`/`tanhf` where libref evaluates both in
double and rounds once, so a `gelu` stage can differ from libref by a bf16 step on an element
sitting near a rounding boundary; `act=none` and the residual add are exact.

Numerics are libref's: f32 MACs, one rounding an add, no FMA contraction (`rad_hipify` compiles
these units `-ffp-contract=off`) and no reassociation, with bf16 widened by a 16-bit shift. The
tiled arm carries each output through the whole K in one lane, in ascending k, so its answer is
libref's bit for bit -- `rad-kbench` measures 0.000e+00 on every `gemm_nt` and `gemm_nt_bias` case
it records. The decode arm splits K over eight lanes and sums the eight partials in a lane tree,
which is a different order of the same arithmetic: 4e-5 relative L2 at `M <= 16`, with up to one
bf16 step on an element that order moves across a rounding boundary.

`r2d_attn_paged` is one wave a (query row, query head): the lanes split the head into
head_dim / 32 elements each, so a key is one dword a lane group and the dot is one wave butterfly.
The key loop is a single pass -- running max, running sum, and the value accumulator rescaled by
`exp(m_old - m_new)` -- so each KV byte is read once, which is what a decode is bound by, and the
mask is applied as bounds (`jlo`, `jhi`), never per key.

Dense attention comes in two shapes, and which one a geometry gets is the `causal` flag.

`r2d_attn_dense_h64`/`_h128`/`_h256` is the paged kernel's shape -- one wave a (query row, query
head), the lanes splitting the head, the mask as bounds -- which suits a causal layer, where the
key range differs per row and a wave's rows are the ones that fit that bound. It reads its keys
once per query row, so at 4096 patches (a 1024 x 1024 image) an encoder layer's attention costs
63 ms against 4.7 TFLOP/s of GEMM in the same layer: 80% of the pass, streaming 100 MB of K and V.

`r2d_attn_dense_q64` turns that around for the non-causal geometry a tower issues: one *thread*
owns one query row and its head's whole 64 elements live in registers (q, the f32 accumulator, the
running max and sum), so the lanes of a wave are 32 consecutive rows of one head, all at the same
key. A key row is then one broadcast load for the whole wave instead of 32 reads, and the dot is a
serial f32 chain in the lane with no cross-lane reduction. It is 3.6x the wave-a-row kernel at 4096
patches (17.7 ms a layer, 2.9 TFLOP/s) and 2x at 1200; below ~1000 rows the wave-a-row shape wins
back because a wave of 32 rows is under a SIMD's worth of work.

## What is not here (yet)

The KV store, the norms, the fused quantisers, the MoE GEMMs and the sampler come from
`libgeneric`, which the loader ranks immediately behind this library
(`rad_plugin_uses_generic` -> 1). With those rows and the ones above, a Qwen3.5 container serves
end to end on RDNA2 -- trunk, lm head and vision tower -- and the next rows added here replace one
generic kernel at a time. Measured on a gfx1031, the ones worth adding next:

1. `gemm_nt_q` at `i8a8`/`i8a8h` -- the quantised trunk of every IQR container, the same tile with
   `v_dot4_i32_i8` in place of the f32 MACs (4 MACs a lane a cycle);
3. `rmsnorm`, `layernorm`, `rope` and `grid_embed` -- libgeneric serves them on the card today, one
   row each, and a row here would only be faster.

## Building

In radiance's tree with `-DRAD_GPU_TARGETS=gfx1031` (or `gfx1030`, `gfx1032`, `gfx10-3-generic`;
semicolon-separated for several, which produces one fat binary carrying each), or standalone
against an installed radiance:

```sh
cmake -S libr2d -B build-r2d -DCMAKE_PREFIX_PATH=/opt/radiance -DRAD_GPU_TARGETS=gfx1031
cmake --build build-r2d
```

Checking it needs no model: `rad-kbench --fixture data/kernels.rkb --kernels libr2d:libref
--no-ref --op gemm_nt --bench` runs every recorded GEMM the two libraries share and prints
correctness beside speed.
