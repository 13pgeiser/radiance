/* item.cpp -- the parts of an Item the step path uses, in a unit of their own. The batch builder
 * links against this and nothing else in core/mm, so a test that fakes the device layer does not
 * pull the processor -- and through its metadata reader, the real device layer -- in with it. */
#include "mm/processor.h"

namespace rad {
namespace mm {

void Item::coords(int64_t first, int64_t count, int32_t* planes) const {
    /* AN AUDIO CLIP IS 1-D (RadBatch::enc): the frame's index, whether it takes part in the
     * convolution, the clip's real frames and its staged ones. A clip staged whole reads its real
     * frames; one staged in chunks reads each chunk's first `chunk_read` frames, the rest of a
     * chunk being the alignment the encoder reads as zero (AudioFamily::Qwen3ASR). */
    if (kind == Kind::Audio) {
        for (int64_t k = 0; k < count; ++k) {
            const int64_t f = first + k;
            planes[k]             = (int32_t)f;
            planes[count + k]     = chunk_staged > 0 ? (f % chunk_staged < chunk_read ? 1 : 0)
                                                     : (f < valid ? 1 : 0);
            planes[2 * count + k] = valid;
            planes[3 * count + k] = grid_h;
        }
        return;
    }
    /* Merge-block order inverted: a patch's index within its segment is
     * ((block_row * blocks_w + block_col) * merge + in_row) * merge + in_col. */
    const int64_t seg = (int64_t)grid_h * grid_w;
    const int32_t merge = grid_h / rows_h;
    const int64_t bw = grid_w / merge;
    for (int64_t k = 0; k < count; ++k) {
        const int64_t within = (first + k) % seg;
        const int64_t in_col = within % merge;
        const int64_t in_row = (within / merge) % merge;
        const int64_t blk = within / (merge * merge);
        const int64_t row = (blk / bw) * merge + in_row;
        const int64_t col = (blk % bw) * merge + in_col;
        planes[k]             = (int32_t)row;
        planes[count + k]     = (int32_t)col;
        planes[2 * count + k] = grid_h;
        planes[3 * count + k] = grid_w;
    }
}

}  /* namespace mm */
}  /* namespace rad */
