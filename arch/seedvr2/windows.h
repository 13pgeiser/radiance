// SPDX-License-Identifier: Apache-2.0
/* The NaDiT's window attention over one patch grid, laid out on the host once a pass for each of
 * the two window grids (the odd blocks shift theirs). The blocks keep the visual rows in THW raster
 * order with the text rows after them; a window's joint sequence is its visual rows followed by
 * every text row, so each window holds its own copy of the text, and the copies' outputs are
 * averaged back into the text rows. Matches 3B window.py at numz/ComfyUI-SeedVR2_VideoUpscaler
 * f7362118d67d. */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace seedvr2 {

struct Windows {
    int32_t rows = 0, count = 0, max_seqlen = 0;
    // MM-RoPE positions of the visual rows (text + local t, local y, local x), then the text's (j, j, j).
    std::array<std::vector<int32_t>, 3> pos;
    // Joint row -> stream row: each window's visual rows, then the text rows.
    std::vector<int32_t> joint, cu;
    // Joint row -> attention output row: visual rows in place, text copies after the text rows,
    // grouped by token (text_cu) for the mean that lands on the text rows.
    std::vector<int32_t> restore, text_cu;
};

namespace window_detail {

struct Axis {
    int32_t length, extent, first, count;

    Axis(int32_t length, int32_t span, bool shifted) : length(length), extent(std::min(length, span)) {
        // Clipping a half shift leaves floor(extent/2) rows at the leading edge.
        // At extent one the pinned algorithm discards an initial empty slice.
        first = shifted && extent < length ? std::max(1, extent / 2) : extent;
        count = 1 + (length - first + int64_t(extent) - 1) / extent;
    }

    int32_t edge(int32_t i) const {
        return i == 0 ? 0 : std::min<int64_t>(length, first + int64_t(i - 1) * extent);
    }

    int32_t longest() const { return std::max(first, std::min(extent, length - first)); }
};

inline int32_t spatial_extent(int32_t length, double scale) {
    // Python round() uses ties to even before division into three spatial windows.
    const double scaled = length * scale;
    const int32_t lower = static_cast<int32_t>(scaled);
    const double fraction = scaled - lower;
    const int32_t rounded = lower + (fraction > 0.5 || (fraction == 0.5 && lower % 2));
    return (rounded + 2) / 3;
}

} // namespace window_detail

/* The most windows, and the longest window's visual rows, of any grid within `grid`: the joint
 * sequence's capacity. */
inline void window_bound(const std::array<int32_t, 3>& grid, int32_t* count, int32_t* longest) {
    using namespace window_detail;
    *count = *longest = 0;
    for (int32_t frames = 1; frames <= grid[0]; ++frames)
        for (int32_t height = 1; height <= grid[1]; ++height)
            for (int32_t width = 1; width <= grid[2]; ++width) {
                const double scale = std::sqrt(3600.0 / (double(height) * width));
                const int32_t wh = spatial_extent(height, scale), ww = spatial_extent(width, scale);
                if (wh == 0 || ww == 0) continue;
                for (bool shifted : {false, true}) {
                    const Axis t(frames, (std::min(frames, 30) + 3) / 4, shifted);
                    const Axis h(height, wh, shifted), w(width, ww, shifted);
                    *count = std::max(*count, t.count * h.count * w.count);
                    *longest = std::max(*longest, t.longest() * h.longest() * w.longest());
                }
            }
}

/* `grid` is (frames, height, width) in patches. An empty layout (rows 0) rejects the geometry: a
 * window position past the rotary table's `table_rows`. */
inline Windows windows(const std::array<int32_t, 3>& grid, bool shifted, int32_t text_rows,
                       int32_t table_rows) {
    using namespace window_detail;
    const auto [frames, height, width] = grid;
    if (frames < 1 || height < 1 || width < 1 || text_rows < 1 ||
        int64_t(frames) * height * width > INT32_MAX / 2) return {};
    const int64_t plane = int64_t(height) * width;
    const int32_t rows = int32_t(frames * plane);
    const double scale = std::sqrt(3600.0 / plane);
    const int32_t wh = spatial_extent(height, scale), ww = spatial_extent(width, scale);
    if (wh == 0 || ww == 0) return {};
    const Axis t(frames, (std::min(frames, 30) + 3) / 4, shifted);
    const Axis h(height, wh, shifted), w(width, ww, shifted);
    if (int64_t(text_rows) + t.longest() > table_rows || std::max(h.longest(), w.longest()) > table_rows)
        return {};

    Windows l;
    l.rows = rows;
    l.count = t.count * h.count * w.count;
    const int64_t joint_rows = rows + int64_t(l.count) * text_rows;
    if (joint_rows > INT32_MAX / 2) return {};
    for (auto& axis : l.pos) axis.resize(size_t(rows) + text_rows);
    l.joint.reserve(joint_rows);
    l.restore.reserve(joint_rows);
    l.cu.reserve(size_t(l.count) + 1);
    l.cu.push_back(0);
    for (int32_t j = 0; j <= text_rows; ++j) l.text_cu.push_back(j * l.count);
    for (int32_t j = 0; j < text_rows; ++j)
        for (auto& axis : l.pos) axis[rows + j] = j;

    // Windows enumerate width, then height, then time.
    int32_t window = 0;
    for (int32_t iw = 0; iw < w.count; ++iw) {
        const int32_t x0 = w.edge(iw), dx = w.edge(iw + 1) - x0;
        for (int32_t ih = 0; ih < h.count; ++ih) {
            const int32_t y0 = h.edge(ih), dy = h.edge(ih + 1) - y0;
            for (int32_t it = 0; it < t.count; ++it, ++window) {
                const int32_t t0 = t.edge(it), dt = t.edge(it + 1) - t0;
                for (int32_t z = 0; z < dt; ++z)
                    for (int32_t y = 0; y < dy; ++y)
                        for (int32_t x = 0; x < dx; ++x) {
                            const int32_t raster = ((t0 + z) * height + y0 + y) * width + x0 + x;
                            l.joint.push_back(raster);
                            l.restore.push_back(raster);
                            // MM-RoPE starts local video time after the text sequence.
                            l.pos[0][raster] = text_rows + z;
                            l.pos[1][raster] = y;
                            l.pos[2][raster] = x;
                        }
                for (int32_t j = 0; j < text_rows; ++j) {
                    l.joint.push_back(rows + j);
                    l.restore.push_back(rows + text_rows + l.text_cu[j] + window);
                }
                l.max_seqlen = std::max(l.max_seqlen, dt * dy * dx + text_rows);
                l.cu.push_back(int32_t(l.joint.size()));
            }
        }
    }
    return l;
}

} // namespace seedvr2
