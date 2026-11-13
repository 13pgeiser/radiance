#!/bin/sh
# Serve DeepSeek-V4.1-Flash-1017 uncensored (bakon3's 251 GiB .rad, sha256 7444650d...315d) on both
# R9700s, from this fork (open PR #266, bakon/radiance deepseek41-wip on 1.17.0, plus tuning). Upstream
# main has no arch/deepseek41. Listens on localhost:8010, apart from the on-demand :8000.
#
#   ds41/serve-ds41.sh [extra radiance flags]             a later flag wins
#   ds41/serve-ds41.sh --debug-placement                  print the placement plan on the way up
#   HOST_POOL_MIB=40960 ds41/serve-ds41.sh                a larger pinned pool, per rank
#   MODEL=/path/to/model.rad ds41/serve-ds41.sh       the file, if not at the default path below
#   TREE=.worktrees/other ds41/serve-ds41.sh              serve another tree's build/
#
# To outlive T3 (a server started from a T3 thread dies when T3 closes), run it as its own service:
#   systemd-run --user --unit=radiance-ds41 --collect "$PWD/ds41/serve-ds41.sh" --debug-placement
#   journalctl --user -u radiance-ds41 -f                 systemctl --user stop radiance-ds41
#
# TP2 on cards is not gated by the branch (it measures TP3 and TP4). The flags follow Brilliance's
# two-card profile (Brilliance/win/profiles/deepseek41.psd1) with one deliberate difference:
#   --host-pool-mib, no --weights-disk-tier  Windows caps pinned memory near 34 GiB a process, which
#       forced experts onto the drive there. Linux pins are driver userptr mappings without that cap,
#       so the pool takes what VRAM cannot hold. 36 GiB a rank is an estimate from Brilliance's split
#       (about 33 GiB off-card a rank), not measured here. With no disk tier a pool that is too small
#       refuses the load instead of quietly decoding at drive speed; raise HOST_POOL_MIB if it does.
#   --ngram-placement disk   the 103 GiB Engram table stays in the container, read on the host.
#   --spec-ngram 16 --spec-ngram-max 8 --draft-window adaptive  prompt lookup alone. Measured here: edits
#                            about 90 and 103 tok/s against 50 and 54, prose unchanged, text byte-identical.
#                            DSpark (--num-speculative-tokens auto) reached 79 and 98 but cut prose to 28.
#                            Needs this fork's one-line fix setting draft_head_off.
#   --kv-cache-dtype bf16    the plugin's window and compressed caches are bf16.
#   --prefix-resume nearest  follow-up first token at 24K context 0.18-0.40 s against 1.2-1.5 s, decode unchanged.
#                            Follow-up wording can differ from exact resume; cold prompts stay identical.
#   enable_thinking false    the branch's quality numbers are thinking off; thinking is not gated.
#
# Stops radiance-proxy.socket while running, so a Pi or Qwen request on :8000 cannot start Flash-Next
# on the same cards, and restarts it on exit. It refuses to start if Radiance is already loaded.
set -eu
START=$PWD
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
cd "${TREE:-.}"

MODEL="${MODEL:-/run/media/adam-zhang/SERVE/models/hf/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad/deepseek-v4.1-flash-1017-uncensored.rad}"
[ -f "$MODEL" ] || { echo "model not found -- is the SERVE volume mounted?  $MODEL" >&2; exit 1; }
[ -x build/bin/radiance ] || { echo "$PWD/build/bin/radiance missing -- build it first (ds41/README.md)" >&2; exit 1; }
[ -f build/radiance_home/architectures/deepseek41.so ] \
    || { echo "this tree's build has no deepseek41 plugin: $PWD" >&2; exit 1; }

if systemctl --user is-active --quiet radiance.service; then
    echo "radiance.service holds the cards -- stop it first: systemctl --user stop radiance.service" >&2
    exit 1
fi

# A decode-heavy expert ranking from prompts apart from any benchmark's (ds41/tune/train.py).
EXPERT_PROFILE="${EXPERT_PROFILE-$HERE/expert-train.json}"
case "$EXPERT_PROFILE" in /*) ;; ?*) EXPERT_PROFILE="$START/$EXPERT_PROFILE" ;; esac
[ -f "$EXPERT_PROFILE" ] || EXPERT_PROFILE=
export RADIANCE_HOME="$PWD/build/radiance_home"
export GPU_MAX_ALLOC_PERCENT=100 GPU_MAX_HEAP_SIZE=100

restore_socket=
if systemctl --user is-active --quiet radiance-proxy.socket; then
    systemctl --user stop radiance-proxy.socket
    restore_socket=1
fi
restore() { [ -z "$restore_socket" ] || systemctl --user start radiance-proxy.socket; }

# Pinning the pool while the page cache fills RAM took 207-493 s instead of 27 s. Dropping cached model files with
# POSIX_FADV_DONTNEED avoids that; forcing the cache out with memory pressure is the fallback. A separate slow state
# (new-prompt decode 37-39 tok/s instead of 52, repeats unaffected) is decided at launch and is not explained by this:
# it came and went with free memory, cached files and CPU pinning alike (ds41/tune, 2026-11-06). If new prompts
# run about 25 ms a step instead of 19, restart. NO_CACHE_DROP=1 skips the drop.
[ -n "${NO_CACHE_DROP:-}" ] || python3 -I -c '
import mmap,os,sys
def free():
    m={l.split(":")[0]:int(l.split()[1])*1024 for l in open("/proc/meminfo")}
    return m["MemFree"],m["MemAvailable"]
need=int(sys.argv[1])<<30
if free()[0]>=need: sys.exit()
for root,_,names in os.walk(sys.argv[2]):
    for n in names:
        p=os.path.join(root,n)
        try:
            if os.path.getsize(p)>=1<<30:
                fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError: pass
f,a=free(); print("dropped cached model files:",f>>30,"GiB free",flush=True)
if f<need and a-(2<<30)>f:
    b=mmap.mmap(-1,a-(2<<30),flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS|0x8000); b.close()
    print("WARNING: page cache from other files had to be pushed out; expert moves may stay slow on this server. Drop that cache and restart.",flush=True)
' "$(( ${HOST_POOL_MIB:-36864} * 2 / 1024 + 8 ))" "$(dirname "$(dirname "$(dirname "$(dirname "$MODEL")")")")"

build/bin/radiance --model "$MODEL" \
    --host 127.0.0.1 --port 8010 \
    --tp 2 --tp-wire exact --max-num-seqs 4 --max-model-len 262144 \
    --placement expert_tiered --host-pool-mib "${HOST_POOL_MIB:-36864}" --gpu-headroom-mib 96 \
    --kv-cache-dtype bf16 --ngram-placement disk \
    --prefix-resume nearest \
    --num-speculative-tokens 16 --spec-ngram 16 --spec-ngram-max 8 --draft-window adaptive --max-num-batched-tokens 2048 \
    ${EXPERT_PROFILE:+--expert-profile "$EXPERT_PROFILE"} \
    --chat-template-kwargs '{"enable_thinking":false}' \
    --served-model-name deepseek-v4.1-flash-uncensored \
    "$@" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || :' INT TERM
# A trapped signal ends a wait early, so wait until the server itself has gone.
status=0
wait "$pid" || status=$?
while kill -0 "$pid" 2>/dev/null; do status=0; wait "$pid" || status=$?; done
trap - INT TERM
restore
exit "$status"
