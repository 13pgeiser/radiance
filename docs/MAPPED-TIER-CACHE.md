# The load's page-cache drop, and the mapped tier

A `.rad` container can be much larger than RAM, so the load ends by dropping the container's blob
out of the page cache: otherwise a 269 GB container leaves 120 GB of weight pages nothing will ever
read again. One tier must be exempt. A weight on `Tier::Mapped` is never loaded -- it is published
in place and read through the mapping for the engine's whole life. An n-gram table
(`--ngram-placement disk`) is the case that matters: 100 GiB or more of it, gathered on the host
every prefill chunk and every decode step, in rows picked by the prompt. Dropping those pages does
not free anything that is never read again; it makes every gather after a restart start cold.

Before this change `drop_blob_cache()` took no argument and dropped the blob whole, so a restart
always threw the mapped tier away. Everything below is that cost, measured.

## What it costs

DeepSeek-V4.1-Flash-1017 (748B MoE, a 103.00 GiB n-gram table), tp4 on 4 x RX 9070 16 GB, 120 GB
host RAM, one sequence, one 24k-token prompt, chunk 6144, `--ngram-placement disk`. `prefill` is
the engine's own `prompt_tps`; `gather` is the per-op time of the two `embed_lookup_planes` calls
(one per n-gram layer) from `--profile-ops`.

| build | prefill | gather, 24k prompt |
|---|--:|---|
| 1.16 | 1 931 tok/s | 3.67 s + 3.66 s |
| 1.17 before this change | 1 519 tok/s | 5.57 s + 5.56 s |
| 1.17 with this change | **1 997.7 tok/s** | 3.7 s + 3.6 s |

Everything else is identical between the arms: staged bytes, h2d traffic, pool reads, all 40
`moe_gemm_ggml` totals (~4.4 s), and taking the number twice gives 1 997.7 / 1 984.6 tok/s. The
read-ahead planner asks for the same pages in both cases (2 198 842 pages per 24k prefill) and the
host launch's join is 7.8 ms either way -- the rows and the issuing are the same, only the pages
are cold.

## What the pages are worth, directly

`mincore(2)` over the container, before the load and after it, same warm page cache, one flag
apart, no prefix-cache hit (`cache_n: 0`):

| arm | container in page cache, before -> after load | 24k prefill |
|---|---|---|
| `--mapped-keep-cached off` (the old behaviour) | 13.27 GiB -> **0.01 GiB** | 16.50 s, 1 459.9 tok/s |
| default (keep on) | 12.06 GiB -> **12.06 GiB** | 12.06 s, **1 997.7 tok/s** |

The drop takes the whole container with it, the 103 GiB table included; the ~8.6 GiB of rows the
first long prefill needs are then re-faulted from disk inside the gather.

Two things this does **not** do. It cannot help the first run after the cache is genuinely cold:
there is nothing to keep, and both arms measure ~1 460 tok/s (a "cold cache" arm evicted
beforehand measured 1 425.8 with the flag on, 1 459.9 with it off). And it does not touch the
`ram` or `disk=DIR` placements, where the gather does not read the container at all -- those
addresses are not the blob, and the load must not name them as keep ranges.

## What the change is

- `RadFile::drop_blob_cache(keep)` takes a keep set of `(offset, bytes)` ranges inside the
  container. The drop walks the complement, page-rounded so a page holding kept bytes is never
  dropped; with an empty set it is the old call exactly.
- `load_weights()` records each mapped weight's range -- only when the address really is inside the
  container (`rad_blob_range`), and deduped, since every rank publishes the same table -- and a
  sweep that has nothing to read still gets it.
- `--mapped-keep-cached on|off`, default **on**. `off` restores the previous behaviour, which is
  what the A/B above runs. The load log names the bytes kept:
  `load: the mapped tier's 103.00 GiB stays page-cached`.

## Tests

`tests/radfile_keep_test.cpp` covers the geometry the fix depends on, because neither half is
visible from outside and both fail silently:

- the drop frees the blob minus the keep set, splitting around it at the start, in the middle and
  at the end; a keep set covering the blob frees nothing; unsorted, overlapping and out-of-range
  keep ranges are merged and clamped; a gap never ends inside the page that holds kept bytes (a
  keep starting mid-page leaves that whole page alone); a container with no blob frees nothing.
- only a container address becomes a keep range: an address at `base`, mid-blob, ending exactly at
  the end; one byte past the end, a range that overruns it, a copy in RAM, a null base, a zero or
  negative length -- all refused rather than turned into a plausible offset.

`tests/config_test.cpp` keeps `--mapped-keep-cached` on by default and refusing anything that is
not `on`/`off` (a deployment that meant `off` and got `on` pins gigabytes; one that meant `on` and
got `off` pays for it every gather). It is also registered in the option inventory, so the help
text and the parser cannot drift apart.

## Reproducing the measurement

The residency numbers come from `mincore(2)` over the container, mapped read-only, before the load
and after it:

```cpp
/* per 256 MiB chunk, on a read-only MAP_SHARED mapping of the .rad */
std::vector<unsigned char> vec(len / 4096);
mincore(base + off, len, vec.data());          /* bit 0 set = that 4 KiB page is resident */
```

and the prefill cost from the engine's own timings for the same prompt, run twice (the second run
inherits the pages the first one faulted in -- that is the restart this is about). `--profile-ops`
prints the per-op table with the gather's time and its join.
