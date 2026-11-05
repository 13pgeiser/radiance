# Window residency: the unread middle of a sparse attention cache in host memory

A model whose attention reads a *selected* part of its history keeps most of its KV cache in VRAM
that no step touches. Window residency keeps on the card only what the attention reads on nearly
every step -- the start of a conversation and its recent tail -- moves the middle to a pinned,
host-mapped store, and pages the few middle blocks a step selects back in on the card, inside the
step. Output is byte for byte the output with every block resident. The operator's view is
[GUIDE.md](GUIDE.md) §4.8; the contract is `spec.md` §7.3, "Window residency"; the op is
`qsa_page` in [OPS.md](OPS.md). Source comments cite the section numbers below.

Qwen3.8-Flash-Next (QSA, `arch/qwen4exp_fp8`) is the model that declares a window today: its
indexer scores every 4-token block and the attention reads the best 512 blocks plus the tail. At
200K tokens of context a sequence's attention cache is 4.8 GiB, and a decode step reads about
48 MiB of it.

It is an alternative to KV streaming ([KV-STREAMING.md](KV-STREAMING.md), §12): a server runs one
of the two.

---

## 1. The idea in one picture

```
 one sequence, 12 542 tokens = 3 136 blocks of 4 tokens
 ┌────────────┬──────────────────────────────────────────────────────┬──────────────────┐
 │ sink       │                     the middle                       │ tail             │
 │ 512 tokens │                                                      │ 2 048 tokens     │
 │ VRAM       │        host store, brought back only when selected   │ VRAM             │
 └────────────┴──────────────────────────────────────────────────────┴──────────────────┘
      ▲                     ▲          ▲        ▲                             ▲
      └──── read every step ┘   a few blocks the indexer picks this step       └ read every step
```

Without residency the whole bar is in VRAM. With it the middle leaves the card, and the middle
blocks a step's selection names are paged into per-row scratch pages for that step.

---

## 2. What a block can be

A paged block-table entry has one of three meanings (ABI 38; `rad_kv_cold_entry`,
`rad_kv_entry_cold`, `rad_kv_entry_slot` in `abi/rad_runtime.h`):

| entry | meaning | where the bytes are |
|---|---|---|
| `>= 0` | a pool block id | the VRAM KV pool |
| `-1` | empty | nowhere |
| `-2 - slot` | **cold** | slot `slot` of the group's residency store |

A cold entry keeps its place in the table: the sequence's context is the same table of the same
positions, and only where one entry's bytes live has changed.

```mermaid
stateDiagram-v2
    [*] --> Resident : the sequence grows (ensure)
    Resident --> Demoting : the sweep picks it
    Demoting --> Cold : the copy to the store landed, pool block freed
    Cold --> Resident : promotion (prefill row or dense step), new pool block, copy back
    Cold --> Paged : a decode step selects it
    Paged --> Cold : the step ends (the page keeps a copy)
    Resident --> Cold : re-point, no copy (unchanged since promoted from a slot still held)
    Resident --> [*] : sequence freed
    Cold --> [*] : last reference gone, slot freed
```

* **Demoting.** The copy is in flight. The entry already reads cold, but the pool block keeps its
  reference until the copy has landed, so nothing reuses it while it is read.
* **Paged.** A decode step selected the block; the pager copied it into one of the row's scratch
  pages and the step's selection names that page. The table entry stays cold. The page keeps the
  bytes until the row's pager needs it for another block (the page cache, §4).

---

## 3. Which blocks stay on the card

The plugin declares how much history its consumer reads: `arch/common/rad_qsa.h` sets the attention
group `kv_attn`'s window to the indexer's budget (2 048 tokens on Flash-Next) through
`rad_kv_set_residency_window`. The block-key group `kv_qsa_bkey` declares nothing: the scorer reads
every block key every step, so those pages stay (3.25 of the 29.25 KiB a 4-token block costs at
bf16). Only a group that declares a window is ever demoted, and of it a sequence keeps two ends:

```
 table entry   0 ............ H-1 | H .......................... N-T-1 | N-T ......... N-1
               └─ sink: kept ─────┘└──── demotable ────────────────────┘└─ tail: kept ───┘
   H = ceil(--kv-residency-sink-tokens / block)      T = ceil(declared window / block)
```

Two ends, not one window: the selection is not positional, but the first blocks (the attention
sinks) and the last are read on nearly every step, and demoting them would promote them again every
step.

A sweep never demotes the sink, the tail, the last (partial) block an append writes into, or a block
a second live sequence holds (a fork, a second hit on the same cached prefix). A block only the
prefix cache shares with the sequence does move, and the cache follows it into the store (§7).

---

## 4. A decode step: the pager

The host never learns which blocks a decode step reads: `qsa_select` decides it on the card, inside
the step. So the fetch is on the card too: `qsa_page` runs between the selection and the attention
of every QSA layer, the MTP head's included.

```mermaid
sequenceDiagram
    autonumber
    participant IDX as qsa_score / qsa_select
    participant SEL as sel [rows, topk + 1]
    participant PG as qsa_page
    participant ST as host store (host-mapped)
    participant SC as scratch pages (VRAM, per row)
    participant AT as attn_paged

    IDX->>SEL: top 512 blocks + tail (cold entries rank like resident ones)
    PG->>SEL: read every entry
    alt cold (-2 - slot), not on a page already
        PG->>ST: this layer's fragment of the slot
        PG->>SC: into a free page of the row, tagged 1 + slot
        PG->>SEL: entry := that page
    else cold, a page of the row already holds the slot
        PG->>SEL: entry := that page (no copy)
    else resident or empty
        Note over PG,SEL: unchanged
    end
    AT->>SEL: read the table
    Note over AT: the attention kernel is unchanged: it only sees pool block ids
```

* **No host synchronisation.** The store is host-mapped and the card reads it over PCIe.
* **Per layer.** The plugin folds the layer's offset into the store pointer on the host.
* **Scratch.** Each decode row has `topk + 1` scratch pages of its own (`max_seqs x (1 + n_spec)`
  rows), reserved when the pool is carved.
* **Decode rows only.** The pager runs on rows `[0, n_tok_decode)`. The MTP drafter's passes stage
  their rows as decode rows (`Scheduler::serial_batch`), up to the scratch rows, so the head's QSA
  layer pages too and never reads a selected cold block as absent.
* **Counted.** The kernel adds the entries it rewrote to one int64 on the card (`paged_in`) and the
  ones the page cache served to another (`paged_hits`). `/stats` reads them back on a poll, never per
  step.

`qsa_select` changed in one place: a block is absent exactly when its entry is `-1` (it used to be
"any negative"), which is what lets a cold block be selected. Its score is unaffected: `qsa_score`
reads `kv_qsa_bkey`, which is never demoted.

### The page cache

Copying every selected cold block while the card waits costs single-sequence decode time (§11). A
prefetch on the copy engine would need the selection on the host, which only the card has. It is
also unnecessary: the previous step's pager already wrote that layer's selected blocks into the
row's scratch pages, and nothing else writes them. So the pages are a cache. Per row and layer, two
kernels:

1. **Plan** (a workgroup a row): a cold entry whose slot a page of the row is tagged with is a hit
   and is rewritten to the lowest such page; the others, in position order, take the pages no hit
   took, in page order, and those pages are marked `-(1 + slot)`.
2. **Fill** (a workgroup a page): a marked page receives its fragment, then its tag `1 + slot`, so a
   page whose fill never ran is never a hit.

A row's `topk + 1` pages always suffice, so no page is added. Tags are one i32 a scratch page and
residency layer (`RadKVGroupBatch::residency_tags`), under 1 MiB a rank on Flash-Next.

**Correct by construction.** A hit page holds the bytes a copy of the same slot writes, so the
attention input is the same whatever hits. A tag names a slot, so the one hazard is a slot that
comes to hold another block, which happens only after it was freed. `KVManager::residency_epoch`
counts slot frees, store changes and pool carves, and the batch builder zeroes every tag plane on
the compute stream before a step whenever it moved. `RADIANCE_QSA_PAGE_CACHE=0` turns the cache off
(every cold entry copied) for an A/B.

---

## 5. The sweep: how blocks leave the card

After every committed step -- decode, mixed or prefill -- the scheduler sweeps (`Scheduler::res_sweep`),
one sweep in flight at a time.

**Which sequences.** Every running one that is done prefilling. One still mid-prompt is skipped (its
next chunk promotes it whole, §6), and so is one whose last chunk was this step (the drafter's
history pass over the chunk follows the commit). What the running sequences leave of the budget goes
to blocks only the prefix cache holds (§7).

**How much.** `TierExec::sweep_blocks`: 32 MiB a rank (`TierExec::kSweepBytes`, about 1.5 ms of a
PCIe 4.0 x16 link) in blocks of the widest residency group's store block, at least 64 and at most
the 1 024 entries of the transfer's index ring. On Flash-Next at `--tp 2` with an fp8 cache (26 KiB a
rank's block) that is 1 024 blocks, 4 096 tokens: a 128K-token middle drains in about 31 sweeps. The
copy runs after the step already queued, and only the step after it waits.

**Incremental.** Each sequence keeps, per group, where the last sweep stopped (`Seq::ResCursor`):
every entry before it was decided (cold, or kept because shared). A step's sweep costs the entries
new since the last one, not the context. The mark moves back on any table change (append,
promotion, rollback, adoption, preemption, seed), when a shared block falls back to one holder (the
skip epoch), and it stops at an entry a full store kept.

```mermaid
sequenceDiagram
    autonumber
    participant SCH as scheduler (after a commit)
    participant KV as KV manager
    participant TX as transfer stream
    participant CS as compute stream

    SCH->>SCH: reap: has the last sweep landed? (event poll, no wait)
    opt landed
        SCH->>KV: residency_demote_landed(): pool blocks back to the free list
    end
    SCH->>KV: residency_demote(seq, sink, tail, budget) per sequence, then residency_demote_cached
    KV-->>SCH: moves (block -> slot); the entries read cold
    SCH->>TX: issue_moves(to_host), 16 blocks a batch
    TX->>CS: (waits for everything compute was given)
    TX->>TX: gather out of the pool, copy to the slots
    TX-->>CS: the next step waits for the copy (a stream wait)
```

The rules that keep this safe without a host wait:

1. A block is freed only after its copy has landed; the copy waited on the compute stream, so every
   step that read the block in place was queued ahead of it.
2. A freed block's new owner writes it only in a later step on the same in-order compute stream.
3. A promotion waits on the compute stream before it writes: the block it writes into was just
   handed out, and a step issued ahead may still read it under its previous owner.
4. The step after a demotion waits for it: it reads the block through the pager, from the slot.
5. Each batch of a sweep uploads its block indices from its own entries of a pinned ring
   (`TierExec::kMoveIdxCap`), restarted once every earlier move has landed, so batches issued back to
   back behind a busy compute stream never gather each other's blocks and a sweep never waits on the
   host for a wrap (`MoveStats::idx_syncs` counts the waits that remain).
6. One sweep in flight: landing is a poll of the newest transfer.

---

## 6. Prefill rows and dense steps: promotion

The attention picks dense or sparse for a whole step (`rad_block_attn_gated_fp8.h`): dense only
while `max_ctx_len + max_q_len <= qsa_exact_to = budget + ratio - 1` (2 051 tokens on Flash-Next).
A dense launch reads every table entry, so a cold entry there would be a store slot read as a pool
block. Before a prefill or mixed step the scheduler promotes (`Scheduler::res_dense_rows`):

* every **prefill row** with cold entries. A sparse prefill row reads only its selection, but the
  pager cannot serve it: the scratch is sized for decode rows, and a chunk is up to thousands of
  query rows each naming 512 blocks (§12 for what serving it from the store would take);
* the **decode rows** only when the step may be dense, i.e. no entry's `ctx_len + n_tokens` passes
  `window + block - 1`. In a sparse mixed step they keep their cold entries and page what they
  select, as in a decode step.

```mermaid
flowchart LR
    A[plan a prefill / mixed step] --> B{prefill row, or a step that may be dense, with cold entries?}
    B -- no --> E[build the batch]
    B -- yes --> C[residency_promote_all: a fresh pool block per cold entry]
    C -->|pool full| P[ask the prefix cache for room]
    P -->|still full| Q[preempt THIS sequence by recompute]
    C --> D[issue_moves to the device; compute waits on the copy]
    D --> E
```

Promotion is all or nothing per sequence. If the pool cannot hold a sequence's cold blocks after the
prefix cache gave up room, that sequence is preempted; preempting the back of the running set would
usually hit the prompt that made the step mixed, readmitted into the same failing step (a livelock
`sched_test` covers).

---

## 7. The prefix cache: cold blocks stay reusable

Store slots are reference counted: a cold entry may sit in several sequence tables and in
prefix-cache entries at once, and the slot is freed with its last holder.

```mermaid
flowchart TB
    subgraph T1["Turn 1"]
        A1["sequence A decodes"] --> C1["entry 700 goes cold in slot 42 (refs 1)"]
        C1 --> PC["publish: the cache entry holds slot 42 (refs 2)"]
        PC --> R1["A freed (refs 1, the cache's)"]
    end
    subgraph T2["Turn 2: the same conversation and a new message"]
        L["the lookup hits the whole chain, cold entries included"] --> AD["B adopts slot 42 (refs 2)"]
        AD --> PR["B's prefill row promotes: new pool block, copy back, origin slot 42 kept"]
        PR --> RD["a later sweep, block unchanged: re-point to slot 42, no copy"]
    end
    R1 --> L
```

* **A hit is a copy, not a recompute.** A returning conversation's cold middle is copied back; its
  tokens are not recomputed.
* **Re-point instead of re-copy.** A block promoted from slot S and not written since (prefix blocks
  are immutable) is demoted by pointing its entry back at S: no bytes move.
* **A block the cache shares with one sequence moves**, and the cache entry follows it into the slot
  with a reference of its own (`KVManager::set_residency_cache`, `PrefixCache::repoint_cold`). Its
  only other reader is a later hit, which adopts the cold entry and promotes a block of its own.
* **An idle conversation leaves the card.** Held by the cache alone, its blocks are demoted with what
  the sweep's budget leaves (`KVManager::residency_demote_cached`, oldest first), sink and tail
  included: the next turn's prefill row promotes the whole chain anyway.
* **The idle tiers** (`--prefix-cache-mib`) never hold an entry with a cold component; an entry that
  goes cold gives its tier copy up (`IdleTiers::forget_copy`) and keeps its session row.

---

## 8. Memory accounting

| item | size | charged to |
|---|---|---|
| scratch pages | `(window / block + 1) x max_seqs x (1 + n_spec)` blocks a residency group | the KV budget's fixed costs, before the VRAM split (`KVManager::fixed_bytes`) |
| page-cache tags | one i32 a scratch page and residency layer | beside the pager's counters, outside the KV budget |
| residency store | `--kv-residency-mib`: one host-mapped store per residency group, its slot one block of that group (every rank's shard at its own offset, 256-byte units); the budget is split so every store holds the same tokens (`residency_split_tokens`) | pinned host memory |
| per-block bookkeeping | the table entry holds the slot | nothing worth counting |

A sequence at 200K tokens keeps 640 attention blocks resident (a 512-token sink and the 2 048-token
tail) instead of 50K. What stays beside them is what no window shrinks: the block keys (every
token) and, on a hybrid model, the recurrent state. For one 256K-token sequence on one card at
`--tp 2` with a bf16 cache, the VRAM computed from the measured bytes a token goes from 3 319 MiB
all resident to 325 MiB with residency: sink and tail 30 MiB, block keys 192 MiB, scratch 48 MiB,
the GDN state 55 MiB.

The startup line `kv residency: store ...` names each group's store, its slots and block, the
scratch reservation and the window; `kv residency: a sweep moves at most ...` the sweep's bound.

---

## 9. Correctness: why the output does not change

Between a resident run and a paged one only where bytes live differs, and which page id the
attention reads them through. No kernel that dereferences a table entry as a pool id sees a cold
one: decode rows read the pager's pages, prefill rows and dense steps were promoted first, and the
scorer reads the block keys, which never move.

| check | what it shows | where |
|---|---|---|
| pager vs reference | `qsa_page` equals libref byte for byte: aligned and odd fragments, a skewed store, the pool in its KV shape, the page cache over drifting selections at topk 512 and 1024 | `r4d_selftest --case qsa_page_u8`, `r4d_emu_qsapage`, `avx_check` |
| selection with cold entries | a cold entry is chosen where a resident one with the same score would be | `r4d_selftest --case qsa_select_i32` |
| a block comes back intact | demoted, the pool overwritten, promoted: byte for byte, per group store | `mem_test` (host backend) |
| no leaks | slots and blocks across demote, promote, preempt, rollback, fork, eviction, expiry, re-plan | `mem_test` |
| the incremental sweep | 400 random steps against a whole-table walk: the same moves | `mem_test` |
| scheduler | sweep bound and order, sink and tail kept, prefill rows promoted, a sparse mixed step's decode rows left to the pager, drafts staged as decode rows, no livelock on a full pool | `sched_test` |
| where a mixed step is sparse | one token past `window + block - 1` every attention launch reads `sel` | `arch_test` |
| why drafts must page too | under an f16 recurrent state the text depends on how many drafts a step accepts (f32 does not): residency that changed a draft changed the text there | `ref_test` |
| identity on the card | residency off vs on, the whole greedy reply, with MTP | §11 |

---

## 10. Using it

```sh
radiance --model flashnext.rad --tp 2 \
         --kv-residency-mib 49152 \          # the host stores; 0 (default) = off
         --kv-residency-sink-tokens 512      # the start of a conversation kept resident
```

* Only a model that declares a window does anything (the QSA family today); on others the flag warns
  and installs nothing.
* Exclusive with `--kv-resident` (KV streaming); the server refuses both.

**Counters**, in `/stats` under `kv_residency` and per session in `/sessions`:

| field | meaning |
|---|---|
| `demoted`, `promoted` | blocks moved to a store / back to the pool |
| `freed_bytes` | VRAM landed demotions gave back to the pool |
| `paged_in` | cold entries the pager rewrote (over QSA layers and decode rows; rank 0) |
| `paged_hits` | of those, the ones the page cache served without a copy |
| `skipped` | blocks a sweep left: shared with another live sequence, partial, store full |
| `misses` | blocks a prefill row or dense step promoted |
| `link_bytes` | bytes moved over PCIe, both directions |
| `host_bytes`, `cap_bytes` | store in use / store size, over every group's store |
| `scratch_bytes` | VRAM the scratch pages hold |

---

## 11. What it measures

Two Radeon AI PRO R9700, Qwen3.8-Flash-Next with an fp8 cache at `--tp 2`:

* **Identity.** Residency off vs on, greedy, the whole reply compared, with the MTP drafter:
  byte-identical. MTP acceptance with residency equals acceptance without (fp8 0.630).
* **Single-sequence decode** (no speculation, idle host, tokens/s cold/warm), residency off -> on:
  78/87 -> 72/78 at 32K, 85/89 -> 72/79 at 128K, 78/86 -> 67/82 at 250K: residency costs 3-15 %.
  Warm TTFT stays at or under 0.75 s at 250K.
* **The page cache** serves 56-62 % of the paged entries (`paged_hits / paged_in`), worth 2-3 % of
  decode.
* **Many sessions.** 8 sessions of 64K with the prefix cache demoted: KV utilisation 25-31 %,
  `skipped` 0, follow-up TTFT p50 6.2 s.

---

## 12. How it relates to `--kv-resident` (KV streaming)

| | window residency (`--kv-residency-mib`) | KV streaming (`--kv-resident N`) |
|---|---|---|
| authoritative copy | VRAM; the unread middle is demoted | host; a VRAM ring caches what is read |
| what stays on the card | positional: sink and tail | adaptive: a ring, CLOCK by what the selection reads |
| fetch on the card | `qsa_page` into per-row scratch pages | `kv_resolve` into ring slots |
| smallest useful context | about 2.6K tokens (sink and tail) | the ring floor of 32 768 tokens |
| prefix cache | cold blocks indexed and reused (§7) | exclusive with the cache's host tier |

Both own the same group's placement, so a server runs one of them.

### Prefill rows from the store instead of a promotion (design note, not built)

A returning conversation's prefill is sparse past 2 051 tokens, so each row reads only its
selection, yet its whole cold middle is promoted first (§6). Could a streaming-like resolve copy only
what a chunk selects?

**What streaming does for prefill.** Nothing selection-aware: every non-decode pass gets the
**stage**, every block the step's tables name copied per layer into a one-layer buffer
(`core/kvstream/bind.cpp`, `core/kvstream/stage.cpp`), and the selection's resolve returns early on
a staged pass, because one prefill launch's selection union is 70-100 % of the history
([KV-STREAMING.md](KV-STREAMING.md) §3.5).

**The residency store as a source.** As bytes, yes: it is host-mapped and `qsa_page` reads it per
layer. As a drop-in for the stream's mirror, no: the mirror is a row a layer addressed by block id,
the store a slot a block (every layer and rank inside) addressed by slot, and a cold entry has no
block id to stage at.

**Volume**, Flash-Next `--tp 2` fp8, a 128K-token conversation (about 31.4K middle blocks of 26 KiB
a rank):

| | link a rank | VRAM held a rank during the prefill |
|---|--:|--:|
| promotion (today) | about 800 MiB once a turn; re-demoted by re-pointing, no copy | the middle, about 800 MiB |
| selection union a chunk | about 0.7 x 800 MiB a chunk | the union, as pool pages: no saving |
| a one-layer stage | about 800 MiB a chunk | one layer of the history, about 64 MiB |

Only the one-layer stage saves VRAM, and what it buys is headroom for a follow-up turn, not link
bytes or TTFT. It would span the ABI, the builder, a copy path, `rad_qsa.h`, the attention block, the
MTP head, three backends and their tests, so it is left as a plan: build it only if follow-up
promotions are measured to fail (`preemptions`, follow-up TTFT).

---

## 13. Limits

* Only the QSA family declares a window.
* `paged_in` and `paged_hits` are rank 0's counts, per layer, and not per session: the card cannot
  attribute a row.
* A promoted block keeps its origin slot while the cache also holds it, so a store can be fuller than
  the count of cold entries.
* A history pass longer than the scratch rows (the drafter's pass right after a prompt chunk) pages
  only the entries that fit; the rest read a cold entry as absent. It affects drafts only, and no
  sweep runs before such a pass.
* The device pager cannot refuse a bad table the way the reference does: an entry whose slot or page
  is out of range is left as it was, so it never writes out of bounds.
* What the store holds is the pool's bytes. A narrower store layout for the demoted middle would
  plug in at `KVGroupPlan::residency_frag()` and the pager's `block_bytes` (not built).

---

## 14. Where the code is

| part | files |
|---|---|
| ABI: cold entries, batch fields, window declaration | `abi/rad_runtime.h`, `abi/rad_builder.h`, `abi/rad_abi.h` (ABI 38) |
| block states, slots, stores, demote / promote / re-point, the sweep's resume point | `core/mem/kv.{h,cpp}` |
| host-mapped store | `core/mem/hostarena.{h,cpp}` (`open_mapped`) |
| prefix cache with cold entries | `core/mem/prefix.{h,cpp}`, `core/mem/kvtier.{h,cpp}` (`forget_copy`) |
| transfers, the sweep's bound, tag planes, counters | `core/runtime/tierexec.{h,cpp}` |
| sweep, reap, promotion, draft rows | `core/sched/scheduler.cpp`; the tags cleared in `core/sched/batch.cpp` |
| engine wiring: stores, mover, counters | `core/engine.cpp`, `core/engine_bringup.cpp` |
| the window declaration and the pager's issue | `arch/common/rad_qsa.h` |
| the pager | `libref/ref_qsa.cpp` (reference), `libr4d/r4d_qsa_page_u8.hip`, `libavx/avx_qsa.cpp` |
| the selection change | `libr4d/r4d_qsa_select_bf16.hip` |
