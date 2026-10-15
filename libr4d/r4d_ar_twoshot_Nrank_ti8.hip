// r4d_ar_twoshot_Nrank_ti8.hip: r4d_ar_twoshot_{3,4}rank_ti8 -- reduce-scatter + all-gather with
// the tiered-int8 wire on both hops, at 3 or 4 ranks. Codec (tiers 1/2/3) from r4d_ar_ti8.h,
// transport from r4d_ar_twoshot_Nrank_exact.hip. The second hop costs 38/64 of its exact 
// bytes. Own contribution reads exact from the input at fold time.
//
// Cross-rank identity: the phase-2 encode input is the deterministic fp32 fold, so the wire 
// words are identical on every rank by construction, and the owner stores the decode of the
// words it published -- never the exact fold -- so every rank holds the same bytes for 
// every shard.
//
// Slot: region A = ti8 wire (38*sg bytes, codes | rec | scales), region B at align16(A end)
// a second wire image of the same layout; the stride must hold both.
//
// UNEVEN SHARDS, in whole groups (the exact two-shot's rule one level up): ng = numel/32 groups
// split ng/ws a shard and the first ng % ws take one more, so shard s starts at group
// s*base + min(s, rem). Every slot is laid out for the LONGEST shard (sg_max), whichever shard it
// carries, so a writer and a reader never have to agree on anything but sg_max. At 4 ranks the
// entry still requires numel to tile 32 x 4 and this is the even split it always was; at 3 a
// 2048-wide row is 64 groups and 64 * rows divides by 3 one step in three.
#include "r4d.h"
#include "r4d_ar_ti8.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_hc.h"      // the hc write word, shared with the exact fused forms
#include <stdexcept>
#include <string>

template <typename T, int WS>
__global__ void r4d_ar_twoshot_wide_ti8_kernel(
    const T* __restrict__ in, R4DArWidePeers<char, WS - 1> peers, char* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, T* __restrict__ out,
    unsigned int* __restrict__ seq_ctrs, int n_groups, long slot_stride_bytes,
    long b_off_bytes, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  // shard s = groups [s*gbase + min(s, grem), +gbase + (s < grem)); sg is the longest
  const int gbase = n_groups / WS, grem = n_groups % WS;
  const int sg = gbase + (grem ? 1 : 0);
#define R4D_TI8_OFF(s) ((size_t)((s) * gbase + ((s) < grem ? (s) : grem)) * TI8_GROUP)
#define R4D_TI8_LEN(s) (gbase + ((s) < grem ? 1 : 0))
  const int rec_off = TI8_REC_OFF * sg, sc_off = TI8_SC_OFF * sg;  // wire layout: codes | rec | scales
  const int gpb = (sg + nb - 1) / nb;      // block b owns shard groups [gA, gB)
  const int gA = b * gpb;
  const int gB = (gA + gpb < sg) ? gA + gpb : sg;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

  // ---- phase 1: encode my contribution to each peer-owned shard into its owner's
  // region A. My own shard's contribution stays exact, read from the input at fold time.
  for (int p = 0; p < NPEERS; ++p) {
    const T* src = in + R4D_TI8_OFF(peers.rank[p]);
    const int gE = gB < R4D_TI8_LEN(peers.rank[p]) ? gB : R4D_TI8_LEN(peers.rank[p]);
    for (int k = 4 * gA + tid; k < 4 * gE; k += nt) {
      const int lig = k & 3;
      const int g = k >> 2;
      uint2 codes;
      unsigned int rec;
      __half scale;
      ti8_encode_group<T>(src + k * TI8_EPL, lig, &codes, &rec, &scale);
      ((uint2*)pslot[p])[k] = codes;
      if (lig == 0) {
        ((unsigned int*)(pslot[p] + rec_off))[g] = rec;
        ((__half*)(pslot[p] + sc_off))[g] = scale;
      }
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s - 1u, drain, acq, pub);

  // ---- reduce my shard: own contribution exact from the input, peers decoded from
  // region A, fp32 fold in ascending rank order; the reduced group is re-encoded and its
  // wire words go to every peer's region B, the owner keeping their decode.
  const T* my_in = in + R4D_TI8_OFF(rank);
  T* my_out = out + R4D_TI8_OFF(rank);
  const int gM = gB < R4D_TI8_LEN(rank) ? gB : R4D_TI8_LEN(rank);
  for (int k = 4 * gA + tid; k < 4 * gM; k += nt) {
    const int lig = k & 3;
    const int g = k >> 2;
    float acc[TI8_EPL];
#pragma unroll
    for (int i = 0; i < TI8_EPL; ++i) acc[i] = 0.f;
    for (int r = 0; r < WS; ++r) {  // ascending source order, own exact from the input
      float v[TI8_EPL];
      if (r == rank) {
        ti8_load8(my_in + k * TI8_EPL, v);
      } else {
        const char* base =
            my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
        const uint2 c = ((const uint2*)base)[k];
        const unsigned int rc = ((const unsigned int*)(base + rec_off))[g];
        const float scl = __half2float(((const __half*)(base + sc_off))[g]);
        ti8_decode_group<T>(c, rc, scl, lig, v);
      }
#pragma unroll
      for (int i = 0; i < TI8_EPL; ++i) acc[i] += v[i];
    }
    uint2 codes;
    unsigned int rc2;
    __half scl2;
    ti8_encode_group_v<T>(acc, lig, &codes, &rc2, &scl2);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
      char* bB = pslot[p] + b_off_bytes;
      ((uint2*)bB)[k] = codes;
      if (lig == 0) {
        ((unsigned int*)(bB + rec_off))[g] = rc2;
        ((__half*)(bB + sc_off))[g] = scl2;
      }
    }
    float v2[TI8_EPL];
    ti8_decode_group<T>(codes, rc2, __half2float(scl2), lig, v2);
    ti8_store8(my_out + k * TI8_EPL, v2);
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  /* THE RELEASE POINT, the exact two-shot's rule: after the SECOND handshake only -- the reduce
   * above is fused with the phase-2 wire push, so the first handshake still has this launch's
   * bytes to carry. Here both directions are quiescent and only the local decode-assemble is
   * left (r4d_ar_seq.h). */
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // ---- assemble: decode each peer-owned shard from region B, the mirror of the owner's
  // roundtrip store.
  for (int p = 0; p < NPEERS; ++p) {
    const int owner = peers.rank[p];
    const char* baseB = my_base +
        ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes;
    T* dst = out + R4D_TI8_OFF(owner);
    const int gE = gB < R4D_TI8_LEN(owner) ? gB : R4D_TI8_LEN(owner);
    for (int k = 4 * gA + tid; k < 4 * gE; k += nt) {
      const int lig = k & 3;
      const int g = k >> 2;
      const uint2 c = ((const uint2*)baseB)[k];
      const unsigned int rc2 = ((const unsigned int*)(baseB + rec_off))[g];
      const float scl = __half2float(((const __half*)(baseB + sc_off))[g]);
      float v[TI8_EPL];
      ti8_decode_group<T>(c, rc2, scl, lig, v);
      ti8_store8(dst + k * TI8_EPL, v);
    }
  }
#undef R4D_TI8_OFF
#undef R4D_TI8_LEN
}

// THE TWO-SHOT WITH THE GATED RESIDUAL'S WRITE AS ITS EPILOGUE, tiered-int8 wire, bf16 only: the
// kernel above with r4d_ar_hc_write_word behind every word it stores -- the same helper the exact
// fused write (r4d_ar_twoshot_hc_write_wide_exact_kernel, r4d_ar_twoshot_Nrank_exact.hip:128-221)
// uses. This kernel stores message words in two places, the reduce (this rank's shard) and the
// assemble (every peer-owned shard), and the write runs behind BOTH: every word of the message
// reaches `y` exactly once, so every word gets exactly one write -- the exact template's invariant
// (r4d_ar_twoshot_Nrank_exact.hip:120-126) restated on the group walk.
//
// BYTE-IDENTITY, and why it is exact and not approximate: the epilogue is fed the very bytes the
// out store commits. ti8_store8 (r4d_ar_ti8.h:56-64) is ti8_from_f over the eight decoded floats
// packed once into a 16B word, so packing once here and copying those bytes to the out store and
// to the write is what makes the write read back exactly what hc_write_bf16 would read from
// memory. The wire words are bit-identical on every rank by construction (file header: the owner
// stores the decode of the words it published), so the pair's bytes are too.
//
// In place is safe for the kernel's own reason: every store is inside its block's slice of the
// shard space, block slices are disjoint, and a thread reads every source of word k before it
// stores k. A word is eight elements and n is a multiple of eight, so a word never straddles a row
// and the thread that reduces or assembles it owns every stream element behind it -- row and i0
// come off the word's GLOBAL index, so a shard boundary or a mid-row wire-group cut changes
// nothing. The link is landed after the second handshake, before the assemble, as in the kernel
// above: the epilogue touches only the local `h` and `inj`, never the link.
template <int WS>
__global__ void r4d_ar_twoshot_hc_write_wide_ti8_kernel(
    const __hip_bfloat16* __restrict__ in, R4DArWidePeers<char, WS - 1> peers,
    char* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    __hip_bfloat16* __restrict__ out, unsigned int* __restrict__ seq_ctrs,
    int n_groups, long slot_stride_bytes, long b_off_bytes, int rank, int drain, int acq,
    int pub, long long* gate, unsigned int* gate_ctr,
    const unsigned short* __restrict__ inj, unsigned short* __restrict__ h,
    int n, int hc, long irow, long hrow) {
  using T = __hip_bfloat16;
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  const int gbase = n_groups / WS, grem = n_groups % WS;
  const int sg = gbase + (grem ? 1 : 0);
#define R4D_TI8_OFF(sx) ((size_t)((sx) * gbase + ((sx) < grem ? (sx) : grem)) * TI8_GROUP)
#define R4D_TI8_LEN(sx) (gbase + ((sx) < grem ? 1 : 0))
  const int rec_off = TI8_REC_OFF * sg, sc_off = TI8_SC_OFF * sg;
  const int gpb = (sg + nb - 1) / nb;
  const int gA = b * gpb;
  const int gB = (gA + gpb < sg) ? gA + gpb : sg;
  const int wpr = n >> 3;                       // 8-element words a row

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

  // ---- phase 1: encode my contribution to each peer-owned shard into its owner's region A.
  for (int p = 0; p < NPEERS; ++p) {
    const T* src = in + R4D_TI8_OFF(peers.rank[p]);
    const int gE = gB < R4D_TI8_LEN(peers.rank[p]) ? gB : R4D_TI8_LEN(peers.rank[p]);
    for (int k = 4 * gA + tid; k < 4 * gE; k += nt) {
      const int lig = k & 3;
      const int g = k >> 2;
      uint2 codes;
      unsigned int rec;
      __half scale;
      ti8_encode_group<T>(src + k * TI8_EPL, lig, &codes, &rec, &scale);
      ((uint2*)pslot[p])[k] = codes;
      if (lig == 0) {
        ((unsigned int*)(pslot[p] + rec_off))[g] = rec;
        ((__half*)(pslot[p] + sc_off))[g] = scale;
      }
    }
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s - 1u, drain, acq, pub);

  // ---- reduce my shard, re-encode, push region B -- and the write behind the round-tripped
  // word. k is shard-local; the row the word belongs to is not, so the write's index is the
  // GLOBAL word index.
  const T* my_in = in + R4D_TI8_OFF(rank);
  T* my_out = out + R4D_TI8_OFF(rank);
  const int gM = gB < R4D_TI8_LEN(rank) ? gB : R4D_TI8_LEN(rank);
  for (int k = 4 * gA + tid; k < 4 * gM; k += nt) {
    const int lig = k & 3;
    const int g = k >> 2;
    float acc[TI8_EPL];
#pragma unroll
    for (int i = 0; i < TI8_EPL; ++i) acc[i] = 0.f;
    for (int r = 0; r < WS; ++r) {  // ascending source order, own exact from the input
      float v[TI8_EPL];
      if (r == rank) {
        ti8_load8(my_in + k * TI8_EPL, v);
      } else {
        const char* base =
            my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
        const uint2 c = ((const uint2*)base)[k];
        const unsigned int rc = ((const unsigned int*)(base + rec_off))[g];
        const float scl = __half2float(((const __half*)(base + sc_off))[g]);
        ti8_decode_group<T>(c, rc, scl, lig, v);
      }
#pragma unroll
      for (int i = 0; i < TI8_EPL; ++i) acc[i] += v[i];
    }
    uint2 codes;
    unsigned int rc2;
    __half scl2;
    ti8_encode_group_v<T>(acc, lig, &codes, &rc2, &scl2);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
      char* bB = pslot[p] + b_off_bytes;
      ((uint2*)bB)[k] = codes;
      if (lig == 0) {
        ((unsigned int*)(bB + rec_off))[g] = rc2;
        ((__half*)(bB + sc_off))[g] = scl2;
      }
    }
    float v2[TI8_EPL];
    ti8_decode_group<T>(codes, rc2, __half2float(scl2), lig, v2);
    union {
      uint4 u;
      T t[TI8_EPL];
    } ow;  // what ti8_store8 would pack for its 16B store -- fed to the write verbatim
#pragma unroll
    for (int i = 0; i < TI8_EPL; ++i) ti8_from_f(v2[i], ow.t[i]);
    *reinterpret_cast<uint4*>(my_out + k * TI8_EPL) = ow.u;
    const int gw = (int)((R4D_TI8_OFF(rank) + (size_t)k * TI8_EPL) >> 3);
    const int row = gw / wpr, i0 = (gw - row * wpr) * 8;
    r4d_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                         reinterpret_cast<const unsigned short*>(&ow));
  }
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  /* THE RELEASE POINT, the kernel above's: both directions are quiescent and only the local
   * decode-assemble is left (r4d_ar_seq.h) -- and the write's h/inj traffic is local too. */
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // ---- assemble: decode each peer-owned shard from region B, the write behind every word the
  // mirror store commits -- it is the reduced word as the wire round-tripped it, exactly what
  // hc_write reads back from memory.
  for (int p = 0; p < NPEERS; ++p) {
    const int owner = peers.rank[p];
    const char* baseB = my_base +
        ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes;
    T* dst = out + R4D_TI8_OFF(owner);
    const int gE = gB < R4D_TI8_LEN(owner) ? gB : R4D_TI8_LEN(owner);
    for (int k = 4 * gA + tid; k < 4 * gE; k += nt) {
      const int lig = k & 3;
      const int g = k >> 2;
      const uint2 c = ((const uint2*)baseB)[k];
      const unsigned int rc2 = ((const unsigned int*)(baseB + rec_off))[g];
      const float scl = __half2float(((const __half*)(baseB + sc_off))[g]);
      float v[TI8_EPL];
      ti8_decode_group<T>(c, rc2, scl, lig, v);
      union {
        uint4 u;
        T t[TI8_EPL];
      } ow;
#pragma unroll
      for (int i = 0; i < TI8_EPL; ++i) ti8_from_f(v[i], ow.t[i]);
      *reinterpret_cast<uint4*>(dst + k * TI8_EPL) = ow.u;
      const int gw = (int)((R4D_TI8_OFF(owner) + (size_t)k * TI8_EPL) >> 3);
      const int row = gw / wpr, i0 = (gw - row * wpr) * 8;
      r4d_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                           reinterpret_cast<const unsigned short*>(&ow));
    }
  }
#undef R4D_TI8_OFF
#undef R4D_TI8_LEN
}

// ---------------------------------------------------------------------------------- host side
template <int WS>
static void ar_twoshot_ti8_launch(const long* peer_scratch, const long* peer_flags,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride_bytes, long inp, long out, long n_elem,
                                  long dtype, long rank, long stream_i, long nblocks,
                                  long nthreads, long drain, long acq, long pub, long gate,
                                  long gate_ctr) {
  constexpr int NPEERS = WS - 1;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("ti8 ar: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");
  if (dtype != 0 && dtype != 1) throw std::runtime_error("ti8 ar: only bf16/fp16 payloads");
  if (n_elem % TI8_GROUP != 0)
    throw std::runtime_error("ti8 ar: n_elem must be whole " + std::to_string(TI8_GROUP) +
                             "-elem groups");
  const long n_groups = n_elem / TI8_GROUP;
  if (n_groups < WS)
    throw std::runtime_error("ti8 ar: fewer groups than ranks");
  const int sg = (int)((n_groups + WS - 1) / WS);  // the longest shard, the slot layout's size
  const long b_off = ((long)TI8_GROUP_BYTES * sg + 15) / 16 * 16;  // one wire image, 16B-aligned
  if (2 * b_off > slot_stride_bytes)
    throw std::runtime_error("ti8 ar: slot stride " + std::to_string(slot_stride_bytes) +
                             " too small for two wire images (needs " +
                             std::to_string(2 * b_off) + " bytes)");

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > sg) nb = sg;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  // A wire group is TI8_LPG adjacent lanes and every cross-lane exchange in the codec is a
  // __shfl_xor masked below TI8_LPG, so the group has to land on lanes 4j..4j+3. The kernel
  // walks work as k = 4*gA + tid stepping by nt, which keeps k%TI8_LPG == lane%TI8_LPG only
  // while nt divides by TI8_LPG. A nt that does not would rotate the mapping and give
  // silently wrong answers with divergent shuffles, so refuse it instead of clamping.
  if (nt % TI8_LPG)
    throw std::runtime_error("ti8 ar: nthreads must be a multiple of " +
                             std::to_string(TI8_LPG) + " (a wire group is that many "
                             "adjacent lanes); got " + std::to_string(nt));

  R4DArWidePeers<char, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("ti8 ar: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (char*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  // scratch must back 2*WS slots of the declared stride, flags one word per (block, source
  // rank), seq a handshake and a parity word per block of capacity (r4d_ar_seq.h) -- checked
  // against the allocations, not the arguments.
  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "ti8 ar", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "ti8 ar", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "ti8 ar", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "ti8 ar", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "ti8 ar", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
#define R4D_AR_TS8_LAUNCH(T)                                                            \
  r4d_ar_twoshot_wide_ti8_kernel<T, WS><<<nb, nt, 0, st>>>(                             \
      (const T*)inp, peers, (char*)my_scratch, (unsigned int*)my_flags, (T*)out,        \
      (unsigned int*)seq_ctrs, (int)n_groups, (long)slot_stride_bytes, b_off, (int)rank, \
      (int)drain, (int)acq, (int)pub, (long long*)gate, (unsigned int*)gate_ctr)
  if (dtype == 0) R4D_AR_TS8_LAUNCH(__hip_bfloat16);
  else R4D_AR_TS8_LAUNCH(__half);
#undef R4D_AR_TS8_LAUNCH
}

// ar_twoshot_ti8_launch's checks plus the fused write's own shape rules (ar_twoshot_hc_write_wide_
// launch's, r4d_ar_twoshot_Nrank_exact.hip), bf16 only -- the width the gated residual's write is
// defined over. The wire's own refusals (whole groups, the slot's two images, the encoder's lane
// width) are the launch above's, unchanged.
template <int WS>
static void ar_twoshot_hc_write_ti8_launch(
    const long* peer_scratch, const long* peer_flags, long my_scratch, long my_flags,
    long seq_ctrs, long slot_stride_bytes, long y, long inj, long h, long M, long n, long hc,
    long irow, long hrow, long rank, long stream_i, long nblocks, long nthreads, long drain,
    long acq, long pub, long gate, long gate_ctr) {
  constexpr int NPEERS = WS - 1;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("ar_twoshot_hc_write_ti8: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");
  if (M <= 0 || n <= 0 || n % 8)
    throw std::runtime_error("ar_twoshot_hc_write_ti8: n must be a positive multiple of 8");
  if (hc < 1 || hrow % 8)
    throw std::runtime_error("ar_twoshot_hc_write_ti8: the streams must be whole 16B words");

  const long n_elem = M * n;
  if (n_elem % TI8_GROUP != 0)
    throw std::runtime_error("ar_twoshot_hc_write_ti8: the message is not whole " +
                             std::to_string(TI8_GROUP) + "-elem groups");
  const long n_groups = n_elem / TI8_GROUP;
  if (n_groups < WS)
    throw std::runtime_error("ar_twoshot_hc_write_ti8: fewer groups than ranks");
  const int sg = (int)((n_groups + WS - 1) / WS);
  const long b_off = ((long)TI8_GROUP_BYTES * sg + 15) / 16 * 16;
  if (2 * b_off > slot_stride_bytes)
    throw std::runtime_error("ar_twoshot_hc_write_ti8: slot stride " +
                             std::to_string(slot_stride_bytes) +
                             " too small for two wire images (needs " +
                             std::to_string(2 * b_off) + " bytes)");

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > sg) nb = sg;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  if (nt % TI8_LPG)
    throw std::runtime_error("ar_twoshot_hc_write_ti8: nthreads must be a multiple of " +
                             std::to_string(TI8_LPG) + "; got " + std::to_string(nt));

  R4DArWidePeers<char, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("ar_twoshot_hc_write_ti8: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (char*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "ar_twoshot_hc_write_ti8", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "ar_twoshot_hc_write_ti8", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "ar_twoshot_hc_write_ti8", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "ar_twoshot_hc_write_ti8", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "ar_twoshot_hc_write_ti8", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
  r4d_ar_twoshot_hc_write_wide_ti8_kernel<WS><<<nb, nt, 0, st>>>(
      (const __hip_bfloat16*)y, peers, (char*)my_scratch, (unsigned int*)my_flags,
      (__hip_bfloat16*)y, (unsigned int*)seq_ctrs, (int)n_groups, (long)slot_stride_bytes,
      b_off, (int)rank, (int)drain, (int)acq, (int)pub, (long long*)gate,
      (unsigned int*)gate_ctr, (const unsigned short*)inj, (unsigned short*)h, (int)n, (int)hc,
      irow, hrow);
}

void r4d_ar_twoshot_hc_write_4rank_ti8(long peer_scratch0, long peer_scratch1,
                                       long peer_scratch2, long peer_flags0, long peer_flags1,
                                       long peer_flags2, long my_scratch, long my_flags,
                                       long seq_ctrs, long slot_stride_bytes, long y, long inj,
                                       long h, long M, long n, long hc, long irow, long hrow,
                                       long rank, long stream, long nblocks, long nthreads,
                                       long drain, long acq, long pub, long gate,
                                       long gate_ctr) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_twoshot_hc_write_ti8_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes,
                                    y, inj, h, M, n, hc, irow, hrow, rank, stream, nblocks,
                                    nthreads, drain, acq, pub, gate, gate_ctr);
}

void r4d_ar_twoshot_3rank_ti8(long peer_scratch0, long peer_scratch1, long peer_flags0,
                              long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                              long slot_stride_bytes, long inp, long out, long n_elem,
                              long dtype, long rank, long stream, long nblocks,
                              long nthreads, long drain, long acq, long pub) {
  const long ps[2] = {peer_scratch0, peer_scratch1};
  const long pf[2] = {peer_flags0, peer_flags1};
  /* No link gate at three ranks: the row answers 1, the engine releases by barrier. */
  ar_twoshot_ti8_launch<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                           out, n_elem, dtype, rank, stream, nblocks, nthreads, drain,
                           acq, pub, 0L, 0L);
}

void r4d_ar_twoshot_4rank_ti8(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                              long peer_flags0, long peer_flags1, long peer_flags2,
                              long my_scratch, long my_flags, long seq_ctrs,
                              long slot_stride_bytes, long inp, long out, long n_elem,
                              long dtype, long rank, long stream, long nblocks,
                              long nthreads, long drain, long acq, long pub, long gate,
                              long gate_ctr) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_twoshot_ti8_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes, inp,
                           out, n_elem, dtype, rank, stream, nblocks, nthreads, drain,
                           acq, pub, gate, gate_ctr);
}

// The tiered-int8 wire format, which the caller needs to size its packed scratch.
void r4d_ar_ti8_dims(int* group, int* group_bytes) {
  if (group)       *group       = TI8_GROUP;
  if (group_bytes) *group_bytes = TI8_GROUP_BYTES;
}
