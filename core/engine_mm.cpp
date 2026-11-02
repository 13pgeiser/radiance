/* engine_mm.cpp -- the encoder driver (spec §11).
 *
 * The scheduler holds back a request whose media is not encoded (Scheduler::media_ready) and hands
 * its items here. They are encoded between steps, never inside one: a pass runs with no step in
 * flight, is read back, and the item is marked done, so admission finds its rows in host memory and
 * the batch builder copies them in with the chunk that reaches them. The step path never waits on
 * the tower.
 *
 * A pass holds whole segments: an image is one segment, a video one per temporal group, and the
 * encoder attends within a segment (the processor keeps each within a pass). Several items share a
 * pass when they fit. An audio clip is one segment of the audio encoder, whose passes are separate.
 *
 * Every rank runs the whole tower from its own copy of the patches: every rank embeds every token,
 * so this costs compute per card instead of a transfer between them, and rank 0's rows are read.
 * With RADIANCE_MM_DATA_PARALLEL=1 the ranks run different passes side by side instead, a round of
 * up to one pass a rank, each read back from its own card: a burst of pictures or a long video
 * encodes up to TP times faster, a single pass no faster. It is off by default because it changes
 * which card computes a picture's rows, and no rank's tower output but rank 0's had been read
 * before.
 *
 * A call leaves out an item no request holds any more (its request ended while it was queued) and
 * one whose rows exist: the same content encoded for another item still held, or kept by
 * --mm-cache-mib (mm/cache.h). Items of one content queued together run one pass between them and
 * share its rows.
 *
 * --mm-encode-passes N bounds a call to N passes. What it leaves goes back to the front of the
 * queue, each item remembering its next segment (Item::enc_next); the step loop runs a step and the
 * next call goes on. A burst of pictures then stalls every running stream for N passes at a time
 * instead of all of them, and costs its requests a decode step of TTFT every N passes; the default
 * runs every pass before the next step. N counts passes with data parallelism too: a round takes at
 * most N, so N below the rank count leaves ranks idle. A call plans its passes with
 * BatchBuilder::plan_encoder_call, which carries the pass geometry from call to call and, under a
 * budget, starts each call with the encoder that went second in the last, so a stream of pictures
 * does not hold audio back for as long as it lasts.
 *
 * Each pass's rows come back through the pinned staging a step's encoder rows go out by;
 * RADIANCE_MM_PAGEABLE_READBACK=1 copies them straight into the items' memory instead, as before.
 */
#include "engine_priv.h"

#include "mm/cache.h"
#include "mm/processor.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string>

namespace rad {

int Engine::media_init() {
    /* A generator's driver stages its own media and has no scheduler to admit by. */
    if (gen_) return RAD_OK;
    const Program& prog = ranks_[0]->program;
    const int64_t wi = prog.encoder.modalities ? prog.encoder.n_embd : 0;
    const int64_t wa = prog.audio_encoder.modalities ? prog.audio_encoder.n_embd : 0;
    if (wi <= 0 && wa <= 0) return RAD_OK;
    const int64_t keep = cfg_.mm_cache_mib * ((int64_t)1 << 20);
    media_cache_ = std::make_unique<mm::MediaCache>(wi, wa, keep);
    sched_.set_media_cache(media_cache_.get());
    if (keep > 0)
        RAD_INFO("media: up to %s of encoder rows kept after their requests end "
                 "(--mm-cache-mib); a picture sent again runs neither the processor nor the tower",
                 humanb(keep).c_str());
    return RAD_OK;
}

/* Diagnostic: RADIANCE_DEBUG_MM_DUMP=<dir> writes each item's patches (`.pix.bf16`, processor
 * output in merge-block order) and rows (`.bf16`) as raw bf16, named by content key, for
 * comparison against a reference encoder. */
static const char* mm_dump_dir() {
    static const char* const dir = std::getenv("RADIANCE_DEBUG_MM_DUMP");
    return dir && *dir ? dir : nullptr;
}

static void mm_dump(const mm::Item& it, const char* ext, const uint16_t* p, size_t n) {
    char path[512];
    std::snprintf(path, sizeof path, "%s/mm_%016llx%016llx_%dx%dx%d%s", mm_dump_dir(),
                  (unsigned long long)it.key_hi, (unsigned long long)it.key_lo, it.grid_t,
                  it.grid_h, it.grid_w, ext);
    if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(p, sizeof(uint16_t), n, f);
        std::fclose(f);
        RAD_INFO("encoder: wrote %s", path);
    }
}

int Engine::encode_round(const std::vector<std::vector<BatchBuilder::EncoderPart>>& passes,
                         bool audio) {
    Rank& r0 = *ranks_[0];
    const Program& prog = r0.program;
    const RadEncoderDecl& enc = audio ? prog.audio_encoder : prog.encoder;
    const std::string& enc_name = audio ? prog.audio_encoder_name : prog.encoder_name;
    const bool dp = sched_.encoder_ranks() > 1;
    RAD_DEBUG("encoder round: %zu pass(es), %s", passes.size(),
              dp ? "one a rank" : "run by every rank");
    const RadBatch* b = dp ? sched_.build_encoder_dp(passes, enc_step_, enc)
                           : sched_.build_encoder(passes[0], enc_step_, enc);
    enc_step_ += (int32_t)passes.size();
    if (!b) return RAD_E_STATE;
    RAD_TRY(prepare_release(b));
    /* kIssueModel: the pass only, with no sampler and no tiering tick. */
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(b, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) {
        RAD_ERR("encoder pass failed: %s -- the engine cannot continue", rad_strerror(st));
        return st;
    }

    /* The rows, in pass order: each part's segments are consecutive rows of its item. Pass r is
     * read from rank r's arena (without data parallelism there is one, and every rank ran it). */
    std::vector<BatchBuilder::RowSpan> spans;
    for (size_t r = 0; r < passes.size(); ++r) {
        Rank& rk = *ranks_[r];
        const RadEncoderDecl& re = audio ? rk.program.audio_encoder : rk.program.encoder;
        /* Read the output address after prepare_release: a pass runs at the arena's full plan
         * (Engine::arena_step), and a buffer's offset differs per level. */
        const void* out = rk.ctx.buf_ptr(re.out);
        if (!out) {
            RAD_ERR("encoder '%s': its output buffer was declared but never planned on rank %zu",
                    enc_name.c_str(), r);
            return RAD_E_STATE;
        }
        BatchBuilder::row_spans(passes[r], re.n_embd, &spans);
        RAD_TRY(sched_.read_encoder_rows((int)r, out, spans.data(), (int)spans.size()));
    }
    /* Sync every rank's stream: the next pass rewrites every rank's staging and arena. */
    for (auto& rk : ranks_) RAD_TRY(rad_stream_sync(rk->ctx.stream()));

    /* Diagnostic: RADIANCE_DEBUG_MM_BUFFERS names encoder buffers (comma separated, with an
     * optional `:rows` cap) and each pass writes them, as raw bytes, to `<dump dir>/buf.<name>`.
     * The pass has finished and been read back, so the copy sees each buffer's last writer; the
     * tower's per-stage intermediates are tapped inside the pass instead (rad_block_sam.h). Rank
     * 0's buffers, so its pass's. */
    static const char* const dump_list = std::getenv("RADIANCE_DEBUG_MM_BUFFERS");
    if (!mm_dump_dir() || !dump_list) return RAD_OK;
    auto answers_to = [](const std::string& name, const std::string& want) {
        if (name.size() < want.size() ||
            name.compare(name.size() - want.size(), want.size(), want) != 0) return false;
        return name.size() == want.size() || name[name.size() - want.size() - 1] == '.';
    };
    for (const char* s = dump_list; *s; ) {
        const char* e = s;
        while (*e && *e != ',') ++e;
        std::string want(s, (size_t)(e - s));
        s = *e ? e + 1 : e;
        int64_t cap = 0;
        if (const size_t colon = want.find(':'); colon != std::string::npos) {
            cap = std::strtoll(want.c_str() + colon + 1, nullptr, 10);
            want.resize(colon);
        }
        if (want.empty()) continue;
        for (size_t bi = 1; bi < prog.buffers.size(); ++bi) {
            const BufferInfo& info = prog.buffers[bi];
            if (!answers_to(info.name, want) || info.bytes <= 0) continue;
            const int64_t nrow = info.decl.rank >= 1 ? info.decl.shape[0] : 1;
            const int64_t rowb = nrow > 0 ? info.bytes / nrow : info.bytes;
            const int64_t rows = cap > 0 ? std::min<int64_t>(cap, nrow) : nrow;
            void* ptr = r0.ctx.buf_ptr((rad_buf)bi);
            std::vector<char> raw((size_t)(rows * rowb));
            if (!ptr || rad_memcpy_async(raw.data(), ptr, raw.size(), r0.ctx.stream()) < 0)
                continue;
            rad_stream_sync(r0.ctx.stream());
            char path[512];
            std::snprintf(path, sizeof path, "%s/mm_%016llx%016llx_buf.%s.raw", mm_dump_dir(),
                          (unsigned long long)passes[0].front().item->key_hi,
                          (unsigned long long)passes[0].front().item->key_lo, info.name.c_str());
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(raw.data(), 1, raw.size(), f);
                std::fclose(f);
                RAD_INFO("encoder: wrote %s (%lld rows of %lld bytes)", path, (long long)rows,
                         (long long)rowb);
            }
        }
    }
    return RAD_OK;
}

int Engine::run_encodes() {
    std::vector<std::shared_ptr<mm::Item>> items;
    sched_.take_encodes(&items);
    if (items.empty()) return RAD_OK;
    const auto t0 = std::chrono::steady_clock::now();
    const Program& prog = ranks_[0]->program;

    /* What this call encodes (`lead`, in queue order) and what takes a leader's rows (`follow`). */
    mm::EncodeGroups groups;
    mm::group_encodes(&items, media_cache_.get(), &groups);
    std::vector<std::shared_ptr<mm::Item>>& lead = groups.lead;
    if (mm_dump_dir())
        for (const std::shared_ptr<mm::Item>& ip : lead)
            if (ip->enc_next == 0) mm_dump(*ip, ".pix.bf16", ip->pixels.data(), ip->pixels.size());

    /* Passes per encoder: audio through the audio encoder, pictures and video through the vision
     * encoder, each with its own pass size and output buffer. A round is one pass a rank with
     * data parallelism, else one pass. The whole call is planned first, then run. */
    std::vector<mm::Item*> queue;
    queue.reserve(lead.size());
    for (const std::shared_ptr<mm::Item>& ip : lead) queue.push_back(ip.get());
    std::vector<BatchBuilder::EncoderRound> rounds;
    RAD_TRY(BatchBuilder::plan_encoder_call(queue, prog.encoder, prog.audio_encoder,
                                            cfg_.mm_encode_passes, sched_.encoder_ranks(),
                                            &enc_call_, &rounds));
    int64_t passes = 0;
    for (const BatchBuilder::EncoderRound& r : rounds) {
        RAD_TRY(encode_round(r.passes, r.audio));
        passes += (int64_t)r.passes.size();
    }

    /* Done items give their rows to their followers and the cache; the rest wait for the next
     * call, at the front of the queue. */
    if (mm_dump_dir())
        for (const std::shared_ptr<mm::Item>& ip : lead)
            if (ip->enc_next >= ip->n_seg) mm_dump(*ip, ".bf16", ip->embd.data(), ip->embd.size());
    std::vector<std::shared_ptr<mm::Item>> left;
    const int64_t shared = groups.shared + mm::settle_encodes(&groups, media_cache_.get(), &left);
    const size_t n_left = left.size();
    sched_.return_encodes(&left);

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    RAD_DEBUG("encoder: %lld pass(es) in %.1f ms; %zu item(s) left for the next call; %lld no "
              "longer wanted, %lld took rows encoded before", (long long)passes, ms, n_left,
              (long long)groups.dropped, (long long)shared);
    return RAD_OK;
}

}  /* namespace rad */
