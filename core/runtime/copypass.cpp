#include "runtime/copypass.h"

#include "rad_internal.h"

namespace rad {

CopyPass::Landed CopyPass::land(const std::vector<Rank>& ranks, IdleTiers& tiers, int64_t want,
                                int max_batches) {
    Landed out;
    if (ranks.empty() || !ranks[0].x || !ranks[0].x->enabled()) return out;
    const size_t n = ranks.size();
    int in_a_row = 0;                 /* failed batches since the last that landed */
    for (int round = 0; round < max_batches && out.entries < want; ++round) {
        if (copy.empty()) {
            if (!tiers.writeback_waiting()) break;
            tiers.plan_writeback(max_copy, &copy);
            if (copy.empty()) break;
            copy_st.assign(n, 0);
            for (size_t i = 0; i < n; ++i) {
                const int st = ranks[i].x->issue_copy(copy, ranks[i].compute);
                if (st < 0) copy_st[i] = st;
            }
        }
        /* A rank the tick already saw land is not waited for again. */
        bool good = true;
        for (size_t i = 0; i < n; ++i) {
            if (copy_st[i] == 0) copy_st[i] = ranks[i].x->wait_copy();
            if (copy_st[i] < 0) good = false;
        }
        if (n > 1) (void)rad_dev_set(ranks[0].device);
        /* Good only if every rank's shard landed; otherwise the host copy is partly stale, so the
         * whole batch fails and every slot goes back. */
        const std::vector<char> ok(copy.size(), good ? 1 : 0);
        ranks[0].x->report_pass(copy, ok, rad_mono_ns());
        ++out.batches;
        if (good) {
            out.entries += (int64_t)copy.size();
            in_a_row = 0;
        } else {
            ++out.failed;
            ++in_a_row;
        }
        copy.clear();
        if (in_a_row >= 2) break;
    }
    return out;
}

}  /* namespace rad */
