# qwen35_iqra -- quant challenge entry (WIP placeholder)

Entry for the Qwen3.8-27B quant challenge: Small (4.0-5.5 bpw) and Medium (5.5-7.5 bpw) mixes built by a
per-tensor width allocator over the IQR-V3 forms the engine already serves (computed trellis 3-7 bits, int8,
the V3 code under per-(row,128) E4M3 block scales on the tcq_rb=32 grid, LUT-trellis / zero-u6 embeddings,
table or int8 head), served through a model plugin for the allocated containers.

This PR will contain:
- arch/qwen35_iqra: the model plugin (descriptor "iqra_fwht128"; the qwen35_fp8.cpp wrapper pattern of qwen35_w8a8)
- tools/rad-alloc: the allocator (error-table parser, Hessian-weighted sensitivity fit, exact knapsack,
  recipe emitter) and the tables and sensitivity file the shipped recipes were built from
- data/recipes/q38-27b-iqa-*.recipe and the HF checkpoint link
- possibly: libr4d builds of the computed trellis under E4M3 block scales at 5-7 bits (lrb=0), if measured useful

Nothing here is final until the WIP marker is removed.
