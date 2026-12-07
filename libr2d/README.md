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
| `attn_paged` | `r2d_attn_paged_h64` / `_h128` / `_h256` | `q_dtype=bf16`, `kv_dtype=bf16`, head 64/128/256, any `gqa`, `block_size`, `q_len`; causal, sliding window, ragged `cu_seqlens` |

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

Numerics are libref's: f32 MACs in ascending k, one rounding an add, no FMA contraction
(`rad_hipify` compiles these units `-ffp-contract=off`) and no reassociation, with bf16 widened by a
16-bit shift. `rad-kbench` therefore compares an libr2d answer bit for bit rather than inside a
tolerance, and `libr2d` scores 1.4e-4 relative L2 on `data/kernels.rkb` against the oracle -- the
residual is the output's own bf16 narrowing.

`r2d_attn_paged` is one wave a (query row, query head): the lanes split the head into
head_dim / 32 elements each, so a key is one dword a lane group and the dot is one wave butterfly.
The key loop is a single pass -- running max, running sum, and the value accumulator rescaled by
`exp(m_old - m_new)` -- so each KV byte is read once, which is what a decode is bound by, and the
mask is applied as bounds (`jlo`, `jhi`), never per key.

## What is not here (yet)

Everything else: the KV store, the norms, the fused quantisers, the MoE GEMMs, the sampler, and the
gated delta net's chunked prefill (`gdn_kkt_solve`, `gdn_chunk_scan`) that a hybrid model such as
Qwen3.5 needs before it starts. Those ops come from `libgeneric`, which the loader ranks immediately behind this library
(`rad_plugin_uses_generic` -> 1), so a model serves on RDNA2 today with this row and libgeneric's
rows, and the next rows added here replace one generic kernel at a time. The order they are worth
adding, measured with `rad-kbench --bench` on a gfx1031:

1. `gdn_kkt_solve` and `gdn_chunk_scan` -- the chunked delta-rule prefill of a hybrid
   linear-attention model, at head_k 128, head_v 128, chunk 64 (libv20's algorithm, wave64 ->
   wave32);
2. `attn_dense` at head_dim 64, non-causal bf16 -- the vision tower's attention, which libgeneric
   serves only at f32/256;
3. `gemm_nt_q` at `i8a8`/`i8a8h` -- the quantised trunk of every IQR container, the same tile with
   `v_dot4_i32_i8` in place of the f32 MACs (4 MACs a lane a cycle).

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
