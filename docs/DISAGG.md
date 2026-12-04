# Disaggregated prefill: one engine computes prompts, another generates

Two engines of one container run in one process on disjoint cards. The **prefill end** computes
prompts and nothing else; the **decode end** generates. A request's prompt is computed on the
prefill end up to a handoff point, its KV crosses in pinned host memory, and the decode end
computes the few tokens that are left and generates from there.

This document is the design. Source comments cite its section numbers. The operator's view is
[GUIDE.md](GUIDE.md) §2–§3.

**Status.** Built; tested on the host backend (`engine_e2e_test`,
`a_prompt_prefilled_on_one_engine_and_generated_on_another_is_one_engines_answer`, on a hybrid with
recurrent state and on sliding-window models with a block drafter) and run on four R9700s with the
Gemma 4 31B (§6). Measured once, on one model; §6.6 lists what is still owed before it is a
recommendation. The tree stands on upstream `d8af833a` (radiance 2.3.0 and one commit) since
2026-11-27; §6.1 to §6.5 were measured when it stood on 2.1.0, §6.7 is the same hardware and
model on this base, with the comparison §6.5 could not make, and §6.8 is a model with recurrent
state.

---

## 1. Why

One engine runs a prompt and its neighbours' decoding in the same steps. A step that carries a
prefill chunk takes the chunk's time, and every sequence decoding beside it waits that long for its
next token ([GUIDE.md](GUIDE.md) §3). The scheduler can trade the two against each other
(`prefill-interleave`, `busy-prefill-chunk`, `mixed-step-target-ms`), and every setting of the
trade costs one side: the served default keeps decoders at about half their rate while a prompt
prefills and about doubles the prompt's time to its first token.

Separate cards end the trade. The decode end's steps carry decode rows and the last tokens of a
prompt, never a chunk; the prefill end's steps carry prompts only, so each prefill is alone in its
steps or beside other prefills, which is where the pipelined and spanned prefill steps apply.

What it costs is known before any measurement:

- each phase runs on half the cards. A request alone on the machine is slower than on one engine
  of all the cards: its prefill and its decode each have half the ranks, and it pays the handoff;
- the weights are held twice, once per end;
- a handoff copies the prompt's KV off one pair of cards and onto the other.

So this is for a machine that serves several users at once, where the wait behind other people's
prompts is the complaint. It is off unless configured, and a one-engine deployment is unchanged.

---

## 2. Decisions

| Question | Answer |
|---|---|
| Process model | One process, two `Engine`s of the same container, as two models of a fleet ([MULTIMODEL.md](MULTIMODEL.md)). Nothing crosses a process boundary. |
| What crosses | What the prefix cache holds of a prompt: its cache entries (every cached KV group's blocks) and one snapshot of the state no block holds (recurrent state, a sliding window). §3 |
| Through what | Pinned host memory by default, which every card of the process addresses (§4). With `--handoff-p2p-mib N` (`handoff-p2p-mib: N`) on the decode end, both KV blocks and recurrent/windowed GDN state snapshots bypass host RAM: KV blocks stream chunk-by-chunk directly from prefill VRAM into per-rank decode VRAM staging via PCIe P2P posted writes (including general heterogeneous `M -> N` TP slicing) on a dedicated async export pump thread (`Engine::export_thread_`) while subsequent prefill chunks compute; decode scatters each arriving chunk directly from the P2P staging ring into its KV pool (zero-bounce fast path when slots form ≤4 contiguous runs) and immediately recycles the staging slots, so even a small P2P ring streams arbitrarily long prompts concurrently without stalling `step_loop` or falling back to host RAM. On the final chunk, recurrent/windowed snapshots are written directly from prefill VRAM into a per-decode-rank P2P snapshot slot, restored straight into decode HBM for step 0 without a host round-trip, and persisted asynchronously into `ck_store_` for future prefix-cache hits. Streaming metrics are exposed on `/metrics` as `radiance:handoff_p2p_stream_chunks_total`, `radiance:handoff_p2p_backpressure_seconds_total`, `radiance:handoff_p2p_ring_cap_slots`, and `radiance:handoff_p2p_ring_free_slots`. |
| Why not card to card | The host path costs a prompt little: 0.11 s on a 4.4 s prefill of 14.5K tokens (§6.1). What it costs is on the decode end, whose step thread enqueues the copy in (§6.3). A peer copy into blocks the decode end reserved beforehand would take that off its step loop, and needs one engine's kernels to address the other's pool. Not built; §7. |
| Where the prompt is cut | On the decode end's chunk quantum, short of the prompt's end by the token a logit comes from and by a windowed block drafter's window (§3.3). The decode end computes the rest. |
| Who decides | The decode end, per request: it asks only for what its own cache does not hold, and only when the trip saves it at least `handoff-min-tokens` of prefill (§3.3). |
| Who drives | The decode end's server, on the request's HTTP thread: it submits the prefix to the prefill end as a request of its own and waits for it as it would for its own first token (§5). |
| Failure | Every failure falls back to computing the prompt on the decode end. A handoff changes where a prefix is computed, never whether a request is served (§8). |
| Output | The decode end resumes as from a prefix-cache hit at a snapshot, so greedy text is what one engine gives after such a hit: bit-identical on the host backend's reference kernels, tie-level sensitive to chunk shapes on a card like any hit ([spec.md](../spec.md) §17). |

---

## 3. The mechanism

### 3.1 The parcel

A parcel (`core/mem/parcel.h`) is a prefix off every card: the blocks of a prompt's tokens
`[first_token, n_tokens)` as slots of a pinned arena, one slot per cache entry laid out as the idle
tiers' slots are (`TierExec::SlotLayout`: a replicated group once, then each rank's shard), and one
snapshot at `n_tokens` laid out as a slot of the snapshot store is (`KVManager::checkpoint_copy`).
Neither form is new, so neither end converts anything.

Parcels come from the prefill end's pool (`handoff-pool-mib`), which belongs to neither engine's
step path: a parcel is held by whoever still needs its bytes (the request that fills it, the
request that reads it, the engine while a scatter out of it may be queued) and its slots go back
when the last holder lets go.

The pool is pinned host memory beside the tiers' arena and the snapshot store: `handoff-pool-mib`
of blocks, and a snapshot for each parcel that may be out at once (twice `max-num-seqs`, at least
four: `ParcelPool::parcels_for`). On a model with a large snapshot that second part is the larger
one: the 31B's is 409 MiB at two ranks, so 8192 MiB and 16 sequences pin 20.8 GiB. The engine
counts all of it in what it reports as pinned (`Engine::host_pinned_bytes`) and in the host room
its tables are placed against at bring-up.

Two engines exchange parcels when their **layouts** match (`ParcelLayout::matches`). In the symmetric
case their slot and snapshot sizes and full layout signature are equal (covering architecture,
dimensions, vocabulary, resolved rotary scaling, tensor-parallel width, each rank's window in a slot,
each cached group's fragment on each rank, both cache dtypes, and the stateful/windowed checkpoint
layout). General heterogeneous **`TP=M` prefill → `TP=N` decode** is also supported (`ParcelLayout::can_slice_to`,
including `1→2`, `1→3`, `1→4`, `2→3`, `2→4`, `3→2`, `4→2`, uneven remainder placement, and partial
replication): when the TP-invariant base signature matches and every paged, recurrent, windowed, and
conv group's prefill shards cover the decode shards (including multi-part stacked `[Q|K|V]` depthwise-conv
channels and `conv_slots_pre <= conv_slots_dec` zero-padding when the decode end enables more
speculative lookahead slots), each overlapping `(prefill_rank, decode_rank)` pair transfers only its
head/channel intersection via 2D strided device copies (`TierExec::P2PPush` / `TierExec::SliceMap`)
and slices the checkpoint snapshot directly into each decode rank (`checkpoint_save_to_p2p_sliced` /
`slice_parcel_snapshot`). By default the container's path and name must also match; with
`--handoff-mixed-quant` (`handoff-mixed-quant: true` on the decode end), two distinct containers of
the same base model can pair (disaggregated quantization — e.g. `1× R9700 IQ8R` prefill feeding
`2× MI60` rotated `i4`/`i3` or `IQ3R-V4` decode). Incompatible geometry, vocabulary, layer counts (e.g.
an MTP shared-KV decode container paired with a non-MTP prefill container), or cache dtypes are still
refused before the prefill end computes anything. Note that in multi-turn conversations under mixed
quantization, each end caches its own computed tokens (§3.4), so a later turn's prefill computes
previous assistant turns through the prefill weights rather than the decode weights.

### 3.2 The prefill end

A request with `Request::parcel_out` only prefills. Its prompt is the prefix. It is admitted,
chunked, checkpointed and counted as any prompt is, with three differences in the scheduler:

- the token its last step samples is dropped;
- no step is issued ahead of it: a decode row would advance the recurrent state the parcel is
  about to be given;
- when the prompt is computed the request does not close. It keeps its blocks and its state, takes
  no row, and waits (`SchedReq::exporting`) while the engine copies them out.

The copy out is the tiers' pump (`Engine::tier_tick`): one batch on every rank's transfer stream
at a time, a handoff's ahead of a finished conversation's, since a first token waits on the one and
nothing waits on the other. The jobs come from the sequence's own block tables, so nothing is asked
of the prefix cache. The snapshot is saved on the compute streams ahead of the copy
(`KVManager::checkpoint_save_to`), and the copy is ordered after everything those streams were
given, so one event says both have landed. Then the request finishes with reason `handoff` and
publishes its prefix to the prefill end's own cache, as every request does.

A request cancelled while its copy runs moves `export_gen` so the copy lands into a parcel nobody
reads while its blocks stay held until `finish_export` lands; a request with an in-flight copy
(`export_copy`) is skipped by preemption (`preempt_back`), while a queued-only export is preempted
and copies again when its recompute is back at the prompt's end.

The whole prefix goes out in one batch (`TierExec::sizes`, `whole_copy`): the index buffers of a
prefill end are sized for a chain, as a restore's are.

Beside a prefill that spans (`prefill-span`), a request being copied out counts as a decode row
does: the steps stay at the shared budget until its copy has ended, and for the one step after
(a request finished beside a prefill). The copy's end is seen at a step boundary and a first
token on the decode end waits on it, so a step several intervals long may not stand between the
two.

A copy out that fails part-way may have left writes into the parcel queued: on another rank's
transfer stream, or on the compute streams for the snapshot. The parcel's memory goes back to the
pool when its request ends, so those streams are stopped first (`Engine::export_fence`), and where
one will not stop the parcel stays out of the pool for the life of the engine. This is the rule
the engine follows for blocks behind a fence that failed: memory a write may still land in has no
next owner.

### 3.3 The decode end

**What to ask for** (`Engine::handoff_range`). The handoff point is
`floor((n − own) / quantum) × quantum`, with `own` the tokens this engine must compute itself: one,
for the logit, or a windowed block drafter's window, which only computing those tokens here fills
(`Scheduler::draft_refill`). The engine then probes its own cache without touching it
(`PrefixCache::probe`): how far the prompt's chain runs in any tier, and how many tokens an
admission would skip (with state, the deepest snapshot under the chain). The trip is made when it
saves at least `handoff-min-tokens`, and the parcel starts where the chain stops, so a
conversation's next turn carries what the turn added and not the history both ends hold.

**Taking it in** (`Engine::handoff_import`). The request arrives with `Request::parcel_in`. At
admission, before the restore and the lookup, the entries the cache does not hold are scattered
into reserved blocks (`TierExec::issue_restore` from the parcel's arena) and become cache entries
as a restore's are (`PrefixCache::import_entries`); the snapshot is copied into a slot of this
engine's store and committed. The lookup that follows finds an ordinary hit that ends at the
snapshot. Nothing else in admission knows a parcel was involved.

It is whole or nothing. Room is made first as a restore makes it (entries with a landed host copy
leave VRAM), then as an admission makes it for a sequence it has no room for: the conversations
idle longest are given up, this prompt's own chain last (`PrefixCache::evict_for`). Without the
parcel the request would take that room anyway and compute the whole prompt here; the one prompt
that did, before this was built, was a 0.7 s gap for four streams (§6.3). A parcel the pool still
has no room for, because running sequences hold it, is asked for again on the admission's next
attempts, which the same shortage is putting off (`KVParcel::kImportTries` of them); one that never
fits, or whose first entry no longer meets the cache, is left alone and the prompt is computed
here.

That count of room is of the pool's addresses, and a pool laid out for more context than its cards
can back (`max-num-seqs` times `max-model-len` past the VRAM left beside the weights) hands out
fewer blocks than it counts. So the blocks are reserved before anything is copied, all of them or
none: a reservation that comes back short is given back (`TierExec::unreserve`), what it lacked is
taken from the idle conversations, and it is asked for again, three times at most. A regular
restore keeps a cut chain, since a shorter prefix still hits. A parcel's is worth nothing, because
its one snapshot stands at the prefix's end: as first built, the import scattered the cut chain,
took no snapshot, and the prompt the prefill end had computed was computed here again (§6.5).

The scatter's ids are reserved first and every rank's enqueue then runs beside the others, each on
a thread of its own (`TierExec::reserve_restore`), and the snapshot is copied on several: both are
time the decode end's step loop spends inside the admission, which every sequence decoding there
waits for (§6.3).

One block table serves every rank, so a scatter that failed on one rank may still be queued on
another against the same ids. None goes back before every rank's transfer has stopped
(`Engine::drain_tier_streams`, then `TierExec::release_jobs`), as for a failed restore; where one
does not stop, the ids stay taken and nothing of the parcel is used.

### 3.4 Both ends keep what they computed

The prefill end publishes the prefix and keeps a snapshot at the handoff point
(`Request::checkpoint_at`), so the conversation's next turn resumes there on that engine. The
decode end publishes prompt and reply when the request closes. Neither has the other's later
tokens: on the next turn the prefill end computes the previous reply again (at prefill speed)
along with the new text. A shared host tier would remove that; §7.

---

## 4. Why the transfer is the tiers'

The idle tiers already move exactly this object between a pool and pinned host memory, per rank,
without a host wait on the step path. A handoff adds two things to `TierExec`: the arena a batch's
slots index may be a parcel pool's instead of the tiers' own, and a batch out may be a whole chain.
A parcel's jobs have no record in the tiers' policy, so they are never reported to it
(`TierPump::exporting`).

It follows that both ends need the transfer configured, which today means the host tier is on
(`prefix-cache-mib`). A deployment that wants a handoff without a host tier would need the transfer
without the policy; not built.

On the host backend no device kernel serves `gather_rows` and `scatter_rows`, and the transfer
takes the host library's rows, draining its stream before each (a host kernel runs when it is
launched, not in stream order). That is what lets a served engine there run the tiers and a
handoff, and so what lets either be tested end to end without a card.

---

## 5. The server's part

`Server::submit_all` is where every completion's requests are built. With `prefill-model` set, each
prompt first goes through `Server::handoff_prefill`: ask the engine for a range, lease the prefill
model from the front (`Front::partner` for a single model, or `Front::partner_candidates` when
`prefill-model` names a virtual pool of multiple data-parallel prefill replicas — e.g. `DP=2`
independent `TP=1` prefillers feeding one shared `TP=2` decode engine), pick the replica with the
longest local prefix-cache hit (breaking ties by fewest active handoffs, then round-robin) with
automatic failover across healthy members if one replica cannot take a parcel or fails, take a
parcel, submit the prefix there, wait for it to finish, and hand the parcel to every choice of the
prompt. Plain text only: an adapter, a control vector or media changes what a block holds, and
such a request is computed where it is generated.

While it waits the thread polls what every wait of a request polls: the server stopping, and the
client's connection (`HttpRequest::closed`, from the blocking and the streaming completion paths).
Either cancels the prefill-only request, which gives the prefill end its cards back at its next
step; the parcel is then never Ready and goes back to the pool with the request.

The prefill end counts the prefix as a request of its own. The decode end reports the handed-over
tokens as cached, which they are, to it.

---

## 6. Measured

Four Radeon AI PRO R9700 (32 GB), EPYC 7543P, Gemma 4 31B (`w4a8`, its MTP drafter at depth 3),
`kv-cache-dtype: i8`, `max-num-seqs: 8`, `max-model-len: 65536`, `prefix-cache-mib: 8192`,
`checkpoint-slots: 16`, everything else as served by default. Three deployments of the same
container on the same four cards:

- **one**: one engine at `tp: 4`;
- **two**: two independent engines at `tp: 2`, the clients spread over both;
- **split**: this design, a decode end and a prefill end at `tp: 2` each.

The load is streams that decode (a short prompt, a 400-token reply, again and again) and prompters
(a prompt nothing has cached, a 32-token reply, again and again), 100 s a run with the first 10 s
left out, timed at the client (`dbench.py`). A stream's user feels the gap between two chunks, a
prompter's the time to the first chunk. One run each: differences of a few percent are not
findings.

### 6.1 Each phase alone

| | one | two | split |
|---|---|---|---|
| 4 streams, no prompts: tokens/s a stream | 137.8 | 104.6 | 81.9 |
| the same: gap p50 / p99, ms | 17.6 / 45.9 | 23.6 / 24.3 | 29.8 / 54.7 |
| 1 prompter of 14.5K tokens, no streams: first token, s | 3.08 | 4.40 | 4.51 |

This is the cost stated in §1: the split decodes four streams on two cards where the others use
four, and prefills on two. Against one engine of half the cards (the prompter of "two" uses one of
its engines) the handoff adds 0.11 s to a 14.5K-token prompt.

### 6.2 Streams decoding while prompts arrive

| streams + prompters | | one | two | split |
|---|---|---|---|---|
| 4 + 1 of 14.5K | gap p99 / max, ms | 480 / 533 | 504 / 716 | 54.0 / 237 |
| | gaps over 250 ms | 311 | 124 | 0 |
| | tokens/s a stream | 75.0 | 81.1 | 78.1 |
| | prompt's first token p50, s | 7.27 | 8.95 | 4.57 |
| | prompts served | 12 | 10 | 18 |
| 4 + 2 of 14.5K | gap p99 / max, ms | 491 / 530 | 648 / 732 | 54.7 / 302 |
| | gaps over 250 ms | 285 | 250 | 4 |
| | tokens/s a stream | 76.8 | 55.1 | 78.7 |
| | prompt's first token p50, s | 14.24 | 8.92 | 8.30 |
| | prompts served | 13 | 19 | 20 |
| 8 + 2 of 29K | gap p99 / max, ms | 570 / 639 | 809 / 962 | 84.5 / 188 |
| | gaps over 250 ms | 398 | 391 | 0 |
| | tokens/s a stream | 58.2 | 44.5 | 55.5 |
| | a stream's own first token p50, ms | 2586 | 702 | 107 |
| | prompt's first token p50, s | 31.22 | 22.38 | 20.69 |
| | prompts served | 5 | 8 | 8 |

With prompts arriving, the one- and two-engine deployments stall every stream for about half a
second at a time, as `prefill-interleave` trades it (§1); the split's streams keep their cadence,
and its prompts reach their first token no later than either. A stream on the split is slower
between stalls than on one engine of four cards (a gap of 30 or 43 ms against 18 or 24), which is
§6.1's cost, and over a run it comes out about level.

Two prompters share the one prefill pair, so each of their prompts takes twice as long as alone
(8.3 s against 4.4 s): the split gives decoding its cadence by giving prefill half the machine,
and a load that is mostly prompts wants the cards the other way round.

### 6.3 The handoff

| | per handoff |
|---|---|
| bytes, a 14.5K-token prefix | 1.03 GB: 907 entries of 642.5 KiB and a 409 MiB window snapshot |
| the copy out, prefill end idle otherwise | 21 ms |
| the copy out, another prompt prefilling beside it | 100 ms: it is noticed at the next step boundary (§3.2) |
| the import, on the decode end's step thread | 98 and 101 ms with one prompter (22 and 21 handoffs), 46 with two, 36 for the 29K prefixes; of the 98, about 30 is the snapshot's host copy (the handoffs that brought a snapshot alone took 31) and the rest the scatter's enqueue |
| the tokens the decode end computes itself | 8.4 a prompt |

The import is the split's largest gap between two chunks (237, 302 and 188 ms above, with the step
that follows it). It was measured as first built: one thread copying the snapshot, and each rank's
scatter enqueued after the other's, each waiting on its card's queue. The tree now copies the
snapshot on several threads and enqueues the ranks side by side (`Engine::handoff_import`). That
has since run on cards (§6.5: 50 handoffs, 88 ms each on average for prefixes of 1.5K to 48K
tokens, 1147 entries on average), but not on this table's load, so the 98 ms has no like-for-like
successor yet.

In an earlier run of 4 + 2 one parcel found no room in the decode end's pool: the host tier was
full, so no cached conversation could leave for free, and the import as first built erased
nothing. Its prompt was computed on the decode end, a 695 ms gap for the streams and 16 s to that
prompt's first token. The import now takes the room from the conversations idle longest (§3.3);
in §6.5 the decode end evicted 18 thousand entries over a run and no parcel was left out.

### 6.4 One engine alone, against the release

The scheduler, the tiers' transfer and the prefix cache carry this design's changes on every
deployment, with or without a handoff. One engine at `tp: 2` of this tree (as first measured, §6.1
to §6.3) beside one of the release it was built on (2.1.0), each on a card pair at the same time,
then the pairs swapped; medians of 20 requests a first-token probe and 8 a reply probe; the two
rounds are the two numbers:

| | 2.1.0 | this tree |
|---|---|---|
| a 64-token prompt, back to back: first token, ms | 49.0, 46.8 | 48.4, 47.0 |
| the same with a pause between requests | 56.9, 62.7 | 57.5, 65.8 |
| a 1457-token prompt, back to back | 412, 427 | 424, 423 |
| the same with a pause | 434, 443 | 428, 452 |
| replies capped at 16 / 32 / 64 tokens, whole reply, ms | 171 / 319 / 593, 173 / 319 / 592 | 173 / 315 / 586, 171 / 318 / 588 |
| decode, tokens/s | 119.5, 116.9 | 119.0, 119.4 |

The differences change sign with the cards, and every capped and decode reply of the two was the
same text (8 of 8 a probe). Nothing here moved.

### 6.5 BetterBench

BetterBench 0.6.1 as the host runs it (thinking off, sampled, 20 passes a category, a concurrency
sweep of 48 requests at 1 to 16 users, a prefill sweep of 8 prompts at five depths), with
`max-num-seqs: 16`, on four deployments: the split; one engine at `tp: 4`; and one engine at
`tp: 2` of this tree beside one of 2.1.0, a card pair and a client each, at the same time. One run
each. The split's column is the tree with the fix described below; the others were measured on the
tree before it, which differs only in the import.

| | split | `tp: 2`, this tree | `tp: 2`, 2.1.0 | `tp: 4` |
|---|---|---|---|---|
| single stream, weighted decode, tokens/s | 149.5 | 150.1 | 148.7 | 251.9 |
| its first token, ms | 46.8 | 48.6 | 49.6 | 44.0 |
| 1 user, aggregate tokens/s | 138.7 | 140.1 | 136.7 | 232.4 |
| 2 users | 240.6 | 235.6 | 234.6 | 387.3 |
| 4 users | 343.6 | 339.7 | 340.0 | 558.6 |
| 8 users | 453.5 | 452.9 | 446.6 | 674.6 |
| 16 users | 474.4 | 476.9 | 471.4 | 804.9 |
| 16 users, first token p50, ms | 192 | 190 | 194 | 130 |
| a 1.5K-token prompt, first token, s | 0.46 | 0.49 | 0.56 | 0.31 |
| 6K | 1.71 | 1.71 | 1.73 | 1.18 |
| 12K | 3.64 | 3.67 | 3.76 | 2.45 |
| 24K | 8.17 | 8.48 | 8.67 | 5.37 |
| 48K | 20.11 | 20.73 | 21.15 | 12.73 |

**To this benchmark the split is an engine of two cards.** Its single-stream and concurrency
prompts are 46 to 180 tokens, under `handoff-min-tokens`, so they are computed where they are
generated and the prefill end idles; only the prefill sweep crosses (50 handoffs over the run,
59.2 GB, 26 ms a copy out, 88 ms an import, none refused, and each of its 40 timed prompts
reported its prefix as cached). It never sends a long prompt while
streams decode, which is the one load the split is for (§6.2), and so it shows the split's cost
whole and none of its return: one engine on the four cards decodes two thirds faster and reaches a
long prompt's first token in about two thirds of the time. A deployment whose load looks like this
benchmark should not be split.

The two `tp: 2` engines ran at the same time and the split and `tp: 4` alone, so the split's small
lead over them on long prompts is not a finding; that the handoff costs such a prompt nothing that
shows is.

**What the first run found.** With 16 sequences of 65536 tokens the decode end's pool has 65,740
blocks of addresses and its cards the VRAM for fewer than 49 thousand (14.98 GiB free a card at
321 KiB a block). The import counted room in
addresses, found it, and the reservation came back cut: 2053 of 3008 entries on average were
scattered, no snapshot was taken, the lookup's hit was cut to nothing
(`radiance:prefix_hit_cuts_total{reason="no_snapshot"}`), and five of the eight 48K-token prompts
were computed a second time on the decode end, 39.3 s to their first token against 20.1, while
`radiance:handoff_prefixes_total` counted all of them as taken in. Eight sequences (§6.1 to §6.3)
never reach it: that pool is half the size, 10 GiB a card. The import now reserves all or nothing
and makes the room (§3.3), and counts a parcel only when the request can hit it; the split's
column is the run after that, in which the decode end evicted 18,309 cache entries and no parcel
was left out.

### 6.6 Still owed

- every number again, more than once: §6.7 and §6.8 are one run a cell, as §6.1 to §6.5 were;
- one engine of four cards on a model with recurrent state: the 27B container of §6.8 starts at
  two ranks only;
- the streams-and-prompters probe of §6.2 on that model (§6.8 says why it is missing);
- an engine-level host test for the cut reservation of §6.5: `mem_test` holds the primitive (a
  reservation the pool cannot back comes back cut and goes back whole), the import's loop around
  it has run on cards only (§6.5, and every 48K-token prompt of §6.7);
- where the split's long prompts lose another 0.3 to 0.6 s once both ends' caches are full
  (§6.7, the handoff's cost);
- a conversation's later turns, where each end holds part of the history (§3.4).

### 6.7 On radiance 2.3.0

The same four cards, model and settings as above, the tree rebased onto upstream `d8af833a`
against that commit unmodified. One run a cell.

**One engine alone, against main** (as §6.4: an engine a card pair, both at once, pairs swapped,
medians over both placements).

| | main | this tree |
|---|---|---|
| a 64-token prompt, back to back: first token, ms | 50.7 | 47.3 |
| the same with a pause between requests | 64.7 | 59.9 |
| a 1457-token prompt, back to back | 375.5 | 375.5 |
| the same with a pause | 386.4 | 389.1 |
| a reply that ends on its own stop token, back to back | 47.9 | 51.0 |
| replies capped at 16 / 32 / 64 tokens, whole reply, ms | 168 / 315 / 581 | 168 / 316 / 579 |
| decode, tokens/s | 121.3 | 121.3 |

The short-prompt rows differ by 3 ms either way, inside a 20-request median's spread (5 to 9 ms
of standard deviation), and move with the card pair. Every reply of the two was the same text
(264 of 264), with the same decode steps a request.

**BetterBench** (as §6.5, `max-num-seqs: 16`, thinking off).

| | split | `tp: 2`, this tree | `tp: 2`, main | `tp: 4` |
|---|---|---|---|---|
| single stream, weighted decode, tokens/s | 150.0 | 149.2 | 151.9 | 255.2 |
| 1 user, aggregate tokens/s | 141.4 | 141.7 | 140.9 | 237.4 |
| 4 users | 395.0 | 400.2 | 399.8 | 622.3 |
| 16 users | 598.9 | 578.6 | 581.3 | 937.7 |
| a 1.5K-token prompt, first token, s | 0.51 | 0.38 | 0.40 | 0.29 |
| 12K | 3.79 | 3.50 | 3.48 | 2.31 |
| 24K | 8.48 | 7.95 | 7.98 | 5.02 |
| 48K | 20.67 | 19.68 | 19.71 | 11.99 |

As on 2.1.0, to this benchmark's three phases the split is an engine of two cards and one engine
of four wins each of them. All 50 handoffs were taken in whole (no hit cut, no failure counted),
the decode end evicting 19 thousand entries for them. Main's own multi-user gains since 2.1.0
show on every deployment (16 users on the split: 474 to 599 tokens/s).

**The handoff's cost by prompt length.** On 2.1.0 the split's long prompts were level with a
`tp: 2` engine's; here they are 0.1 to 1.0 s behind. Four runs of the prompt sweep alone, each on
a fresh server, say where:

| prompt tokens | `tp: 2` alone | two engines, no handoff | split | split, cache floor raised |
|---|---|---|---|---|
| 1.5K | 0.39 | 0.39 | 0.48 | 0.47 |
| 6K | 1.61 | 1.60 | 1.70 | 1.69 |
| 12K | 3.49 | 3.48 | 3.67 | 3.55 |
| 24K | 7.95 | 7.91 | 8.21 | 8.04 |
| 48K | 19.77 | 19.71 | 20.11 | 19.96 |

Two engines in one process cost a prompt nothing (the second column), so it is the handoff:
0.09 s at 1.5K tokens rising to 0.34 s at 48K. The server's own account of the third column
(`RADIANCE_LOG=debug`): the prefill end computes the prefix in the time the engine alone takes
for the whole prompt (19.63 s of 19.77 at 48K), the copy out is 11 to 52 ms, and the import is
9 / 12 / 79 / 136 / 285 ms for the five lengths. Of an import, the snapshot's copy is 9 to 11 ms
whatever the length, and the rest is the scatter's enqueue: under a millisecond for a chain of
376 entries, about 90 microseconds an entry for one of 750 and more, where the enqueue waits on
the card's queue as §6.3 found. The step that computes the prompt's last tokens on the decode
end makes up the remainder. With each end's cache backed at load
(`flex: {kv: {min-tokens: N}}`; two models that share no card have nothing to lend each other) the
import's reservation finds its blocks backed, and the long prompts get back about half of it.

The full BetterBench run's sweep, which starts with both ends' caches full of the earlier phases'
conversations, is another 0.03 to 0.56 s behind the fresh server's (20.67 s against 20.11 at
48K). The handoff counters do not account for it (128 ms an import on average against 104) and
the prefill end did the same work in both; not attributed.

**Streams decoding while prompts arrive** (as §6.1 and §6.2).

| | one | two | split |
|---|---|---|---|
| 4 streams alone: tokens/s per stream | 159.0 | 109.5 | 96.3 |
| one prompter of 14.5K tokens alone: first token, s | 2.85 | 4.39 | 4.49 |
| **4 streams + 1 prompter**: gap p99, ms | 437 | 500 | 50 |
| longest gap, ms | 484 | 709 | 180 |
| gaps over 250 ms | 337 | 125 | 0 |
| tokens/s per stream | 86.3 | 84.3 | 94.1 |
| prompts served, first token, s | 13, 6.69 | 9, 8.91 | 18, 4.48 |
| **4 streams + 2 prompters**: gap p99, ms | 441 | 647 | 49 |
| tokens/s per stream | 86.9 | 57.6 | 93.7 |
| prompt first token, s | 12.88 | 8.93 | 8.37 |
| **8 streams + 2 prompters of 29K tokens**: gap p99, ms | 524 | 785 | 66 |
| longest gap, ms | 589 | 961 | 140 |
| gaps over 250 ms | 432 | 400 | 0 |
| tokens/s per stream | 69.6 | 52.9 | 71.1 |
| prompt first token, s | 28.13 | 22.15 | 19.22 |

Alone, each kind of work is still fastest on one engine of four cards. With both, the split is
ahead on every row, the streams' own rate included, where on 2.1.0 it was about level (§6.2:
78.1 against 75.0 tokens/s, 55.5 against 58.2). Its longest gap of each load, 237, 302 and
188 ms in §6.2, is 180, 84 and 140 ms with the import's changes.

**BetterBench's mixed load.** §6.5 ended on the comparison BetterBench did not make. It makes it
now: a fourth, opt-in phase (`run --mixed`, on the test host's branch of BetterBench) runs each
level's short requests twice, quiet and then beside a client sending 12K-token prompts one after
another, and measures the long prompts alone as well. 48 requests a leg; cells are quiet → loaded.

| | split | split, cache floor | `tp: 4` | `tp: 2` alone |
|---|---|---|---|---|
| 1 user, aggregate tokens/s | 140.0 → 135.5 | 138.4 → 139.2 | 233.9 → 102.2 | 140.4 → 65.1 |
| 4 users | 388.5 → 373.3 | 384.5 → 389.2 | 628.1 → 324.2 | 383.0 → 191.1 |
| 16 users | 581.2 → 554.3 | 564.1 → 552.2 | 944.9 → 500.1 | 558.4 → 295.0 |
| kept under the load | 95 to 97% | 98 to 101% | 44 to 53% | 46 to 53% |
| 1 user, first token p50, ms | 51 → 46 | 51 → 45 | 44 → 458 | 53 → 524 |
| 16 users | 161 → 156 | 165 → 158 | 115 → 1340 | 163 → 1765 |
| 1 user, longest gap, ms | 67 → 179 | 45 → 85 | 25 → 436 | 45 → 634 |
| 4 users | 159 → 249 | 100 → 127 | 85 → 483 | 100 → 639 |
| 16 users | 372 → 362 | 333 → 302 | 271 → 469 | 335 → 698 |
| 1 user, gaps over 250 ms | 0 → 0 | 0 → 0 | 0 → 147 | 0 → 193 |
| 16 users | 1 → 29 | 1 → 16 | 1 → 232 | 1 → 364 |
| a long prompt's first token alone, s | 3.80 | 3.52 | 2.28 | 3.45 |
| beside 1 / 4 / 16 users | 3.93 / 3.98 / 4.12 | 3.62 / 3.60 / 3.91 | 4.33 / 5.66 / 5.83 | 6.41 / 7.23 / 7.67 |

Under the load the split delivers 33%, 15% and 11% more than one engine of four cards at 1, 4 and
16 users, with the short requests' first token where it was and the long prompts' 9 to 30%
sooner; quiet, it delivers 60 to 62% of that engine. Against the engine of two cards it is built from,
the second pair roughly doubles what the first delivers under the load (135.5 against 65.1,
554.3 against 295.0) and takes nothing from it quiet. That is the whole of the trade, in one
benchmark's units: a deployment whose load is the right-hand side of the arrows should be split,
and one whose load is the left-hand side should not.

The second column is the split with each end's cache backed at load (`flex: {kv: {min-tokens:
720000}}`, 13.8 of the 14.9 GiB a card has left). The streams then lose nothing that shows, the
longest gap at 1 and 4 users halves (179 to 85 ms, 249 to 127), and a long prompt's first token
comes 5 to 10% sooner: a cache that grows on demand grows inside the import, on the decode end's
step thread. [GUIDE.md](GUIDE.md) §4.7.1 says to set it; an end that shares no card could take
that floor by default, which is not built.

### 6.8 A model with recurrent state

The Qwen3.8-27B in upstream's IQ5R-V4 recipe (19.2 GB, converted on 1.17.0 with a
vocabulary-weighted head), on the same cards and base as §6.7: delta-net state and convolution
windows behind the attention cache, a 150 MiB snapshot, `--prefix-resume exact` by default.
`max-num-seqs` and the rest as §6.7; the snapshot store left to `auto`. Two things about the
container bound what follows. It starts at two ranks only (`'output.k6.weight' is not a head
class this build reads`: the weighted head's classes divide by two ranks, not by four), so there
is no engine of four cards to hold the split against. And on this base its drafter has nothing
accepted (1.00 token a step, on main as on this tree), so every decode number is a plain
decode's. One run a cell.

**One engine alone, against main** (as §6.4).

| | main | this tree |
|---|---|---|
| a 66-token prompt, back to back: first token, ms | 74.8 | 76.9 |
| the same with a pause between requests | 92.4 | 93.9 |
| a 1607-token prompt, back to back | 348.9 | 351.4 |
| the same with a pause | 360.4 | 359.5 |
| a reply that ends on its own stop token, back to back | 71.7 | 73.0 |
| replies capped at 16 / 32 / 64 tokens, whole reply, ms | 295 / 588 / 1127 | 307 / 584 / 1169 |
| decode, tokens/s | 57.0 | 57.0 |

Level. Every reply of the short probes was the same text on the two (248 of 248). The 512-token
replies were not, 7 of 16, and that is the model's own doing: main gave the same long reply on
its second server start as on its first for 2 prompts of 8 (this tree for 5 of 8), each pair
parting 1200 to 2700 characters in. On the 31B every reply repeats every way (§6.7), so the
check holds there and says nothing here.

**BetterBench.**

| | split | `tp: 2`, this tree | `tp: 2`, main |
|---|---|---|---|
| single stream, weighted decode, tokens/s | 66.2 | 67.6 | 68.7 |
| 1 user, aggregate tokens/s | 65.8 | 67.5 | 68.7 |
| 4 users | 196.0 | 203.8 | 202.0 |
| 16 users | 413.6 | 441.8 | 408.1 |
| a 1.5K-token prompt, first token, s | 0.40 | 0.32 | 0.33 |
| 12K | 2.75 | 2.56 | 2.61 |
| 24K | 5.64 | 5.33 | 5.45 |
| 47K | 12.19 | 11.62 | 11.79 |

As on the 31B: an engine of two cards to these phases, the handoff costing a long prompt 0.08 s
at 1.5K tokens and 0.57 s at 47K. Every prefix of the sweep crossed and was taken in whole; a
state snapshot of recurrent layers travels as the 31B's window does.

**BetterBench's mixed load** (as §6.7; the long prompts are 11.8K tokens here).

| | split | split, cache floor | `tp: 2` alone |
|---|---|---|---|
| 1 user, aggregate tokens/s | 65.0 → 66.1 | 65.6 → 66.4 | 65.7 → 31.5 |
| 4 users | 194.3 → 198.9 | 197.0 → 198.4 | 195.4 → 99.3 |
| 16 users | 400.7 → 410.3 | 411.7 → 421.5 | 416.4 → 210.4 |
| kept under the load | 102% | 101 to 102% | 48 to 51% |
| 1 user, first token p50, ms | 81 → 74 | 79 → 74 | 81 → 858 |
| 16 users | 119 → 119 | 116 → 118 | 119 → 1530 |
| 1 user, longest gap, ms | 81 → 199 | 76 → 110 | 68 → 488 |
| 16 users | 304 → 310 | 296 → 289 | 308 → 544 |
| 1 user, gaps over 250 ms | 0 → 0 | 0 → 0 | 0 → 444 |
| 16 users | 1 → 1 | 1 → 1 | 1 → 644 |
| a long prompt's first token alone, s | 2.70 | 2.67 | 2.56 |
| beside 1 / 4 / 16 users | 2.74 / 2.66 / 2.69 | 2.67 / 2.67 / 2.70 | 5.55 / 5.66 / 5.59 |

The second card pair doubles what the first delivers under the load and halves a long prompt's
wait, as on the 31B, and here the streams lose nothing at all: 131 prefixes crossed during the
split's run, none refused or cut. The cache floor matters less than on the 31B (the longest gap
at one user 199 to 110 ms, nothing else that shows): this model's cache is two fifths the size
a token.

The mixed-load probe of §6.2 (streams and prompters, against two independent engines) is not
here: the test host dropped off the network while that stage of the chain was due
(2026-11-27, about 14:20), and whatever it measured has not been read.

---

## 7. Not built

- **An import off the decode end's step loop.** The import runs inside the admission, so the step
  loop enqueues a prefix's scatter and copies its snapshot before the next decode step is issued
  (§6.3). Taken in ahead of the admission instead (issued when the parcel arrives, the request
  admitted once it has landed), the decode steps in between would not wait at all. It needs the
  enqueue off the step thread, or in pieces between steps, and a transfer the regular tiers' work
  does not share.
- **A streamed handoff.** The copy out starts when the prompt is computed. Entries are final as
  soon as their chunk commits, so they could cross while the prompt is still running and the
  decode end could take them in ahead of its admission; only the last chunk and the snapshot would
  remain at the end. It would also end the wait for the prefill end's next step boundary when
  another prompt is prefilling beside it (§6.3).
- **A second prefill engine's worth of capacity.** Two prompts at once share the one prefill pair
  (§6.2). The split is fixed by the file; nothing moves a pair from one phase to the other as the
  load changes.
- **A shared host tier.** Each end's cache is its own. Sharing the tier's arena and index would
  give each end the other's tokens (the reply, on the prefill end) and hold host memory once.
- **A peer copy** between the ends' cards (§2).
- **The drafter on the prefill end.** It runs its context passes there for nothing; and a
  handed-over window would let the handoff point move to the prompt's last quantum.
- **Media, adapters, control vectors** (§5).
- **A cancelled client on the speech and realtime paths.** Their submissions pass no connection
  to poll, so the prefill of a request whose client left runs to its end there.
- **Admission on the prefill end.** Its queue is bounded by the decode end's, not by a limit of
  its own.
- **Parking.** Both ends are meant to be pinned. Parking pages out an engine's device memory while
  its host-pinned parcel pool and snapshot store remain allocated until unload; a handoff to or
  from a parked end waits for its return like any request.
- **A cache floor by default.** An end that shares no card with another model gains nothing from
  a cache that grows on demand and pays for the growth inside the import (§6.7). The file has to
  say `flex: {kv: {min-tokens: N}}`; the fleet could work N out for a pinned end from what its
  cards hold.

---

## 8. Failure modes and what holds them

| failure mode | what prevents it | test |
|---|---|---|
| another model's or layout's KV read as this one's | `ParcelLayout` compared on both ends; the prefix cache's chained token hash keys every entry | reviewed, not tested |
| the state in the parcel is not the state at the prefix's end | no row after the prompt's last chunk, no step ahead of it | `sched_test` `a_prefill_only_request_holds_its_blocks_for_the_copy_out_and_generates_nothing`; the e2e case |
| a block rewritten while it is copied out | the request holds its blocks until the copy lands | the same `sched_test` case (the blocks are counted held) |
| a cancelled or failed prefill read as a whole parcel, or its blocks freed mid-copy | `close_request` fails the parcel and `export_gen` rejects stale reports; `SchedReq::export_copy` defers freeing blocks and state slots until `finish_export` lands | `sched_test` `a_prefill_only_request_cancelled_during_its_copy_out_fails_the_parcel`, `a_cancelled_export_keeps_its_blocks_until_the_copy_finishes`, `a_prefill_only_request_fails_when_its_parcel_cannot_be_filled` |
| a preemption during the copy out | `export_copy` skips the sequence during preemption (`preempt_back` refuses it and `step()` pauses rather than failing a neighbour); queued-only exports end and recompute | `sched_test` `a_copying_export_is_not_preempted_under_kv_pressure` |
| imported blocks that are not the cache's (leaked, or freed under a hit) | `PrefixCache::import_entries` takes the reservation's reference as `rebind` does | `mem_test` `a_parcels_entries_become_cache_entries_the_lookup_hits` |
| the probe changing what it measures | `PrefixCache::probe` touches no clock and hands out nothing | `mem_test` `a_probe_says_what_an_admission_would_skip_and_changes_nothing` |
| a parcel's jobs reported to the tiers' policy (a foreign slot freed in the tiers' arena) | `TierPump::exporting`, in `tier_tick` and `flush_copies` | reviewed, not tested |
| a scatter still queued against a parcel whose slots went back | `Engine::import_hold_` is cleared only after a step that waited on the device (`so.n_rows > 0` or `embedding_`, after `so.early` sync) or after `drain_tier_streams()` in the idle loop | reviewed, not tested |
| a block id given back while another rank's failed scatter may still write it | every rank's transfer is stopped before `TierExec::release_jobs`; ids behind a fence that failed stay taken | reviewed, not tested (needs a transfer that fails) |
| a failed copy out still writing a parcel whose slots went back to the pool, or reading freed VRAM | `Engine::export_fence` drains transfer streams (and compute streams whenever a snapshot was queued); behind a failed fence both the parcel (`parcel_kept_`) and the sequence's blocks (`fenced=false`) stay held | `sched_test` `a_failed_export_behind_a_failed_fence_keeps_its_blocks_held` (scheduler half; device fault path reviewed) |
| a spanned step between a prefix's copy out and its end being seen | a request being copied out keeps the steps beside it at the shared budget | `sched_test` `a_prefill_beside_a_copy_out_keeps_to_shared_steps_until_the_copy_has_ended` |
| the pool's pinned memory missing from the host budget | counted in `Engine::host_pinned_bytes` and in the room the tables are placed against | reviewed, not tested |
| a parcel that brings part of a prefix on a model with state | the blocks are reserved all or nothing before anything is copied (`TierExec::unreserve`), and a parcel counts as taken in only with every entry and its snapshot | reviewed as held and found not to be, on cards (§6.5: a reservation cut by a pool its cards cannot back); held in the run after; no host test |
| a prompt computed on the decode end because its pool was full of idle conversations | `PrefixCache::evict_for` at the import | seen on cards before it was built (§6.3); ran on cards in §6.5; no host test |
| a handoff that failed counted as one that worked | `imports` only when the request can hit the parcel; `handoff_failed_total{why}` for a copy in that failed and for a snapshot with no slot | seen on cards (§6.5); no host test |
| a client that left holding the prefill pair or falling back onto the decode pair | `Server::handoff_prefill` polls the connection and cancels the prefill-only request; `Server::submit_all` aborts with `RAD_E_CANCELLED` instead of submitting to the decode engine | `front_test` `a_client_that_leaves_during_handoff_prefill_cancels_it_and_never_submits_to_decode` |
| a second trip for a prompt the decode end holds | `PrefixCache::probe` before asking | the e2e case above (the repeat makes no trip) |
| a short prompt paying the trip | `handoff-min-tokens` | the e2e case above |
| a host kernel racing the copies around it (host backend) | `TierExec::run_rows` drains its stream first | the e2e case above, which failed on it |
