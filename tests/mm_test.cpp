/* mm_test.cpp -- the multimodal processor against the reference, number for number.
 *
 * Every expected value in mm_golden.h came out of transformers' own code (tests/mkgolden.py says
 * which function made which table): smart_resize in both forms, the frames a video keeps, the
 * patches of a picture and of a clip, the timestamps between a clip's groups, and get_rope_index's
 * positions over a prompt carrying both. A model reads its prompt through all of these at once, so
 * a mistake in any one is a model that still answers -- about a slightly different picture, or
 * with its positions a row off -- and nothing downstream of this file can tell.
 *
 * The pixel inputs are a splitmix hash of their coordinates rather than a ramp: a patch taken with
 * the wrong stride from a ramp is often another plausible ramp, and from this it is not.
 */
#include "rad_test.h"
#include "rad_types.h"
#include "mm/media.h"
#include "mm/processor.h"
#include "mm/resample.h"
#include "mm_golden.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <fstream>
#include <malloc.h>
#include <iterator>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::mm;

namespace {

uint8_t pix(uint64_t f, uint64_t y, uint64_t x, uint64_t c) {
    uint64_t z = f * 0x9E3779B97F4A7C15ull + y * 0xBF58476D1CE4E5B9ull + x * 0x94D049BB133111EBull +
                 c * 0x2545F4914F6CDD1Dull + 12345ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint8_t)((z ^ (z >> 31)) & 255);
}

Frame frame(int f, int h, int w) {
    Frame fr;
    fr.w = w;
    fr.h = h;
    fr.rgb.resize((size_t)w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                fr.rgb[((size_t)y * w + x) * 3 + c] = pix((uint64_t)f, (uint64_t)y, (uint64_t)x, (uint64_t)c);
    return fr;
}

uint64_t fnv(const std::vector<uint16_t>& v) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint16_t u : v)
        for (int b = 0; b < 2; ++b) h = (h ^ (uint8_t)(u >> (8 * b))) * 0x100000001b3ull;
    return h;
}

/* The Qwen3.8 processor configuration, as a container converted from the checkpoint states it. */
VisionConfig qwen_cfg() {
    VisionConfig c;
    c.patch = 16;
    c.temporal = 2;
    c.merge = 2;
    c.image_min_pixels = 65536;
    c.image_max_pixels = 16777216;
    c.video_min_pixels = 4096;
    c.video_max_pixels = 25165824;
    c.tok_image = 248056;
    c.tok_video = 248057;
    c.tok_start = 248053;
    c.tok_end = 248054;
    c.max_patches = 16384;
    return c;
}

}  /* namespace */

TEST(smart_resize_is_the_references_for_pictures) {
    for (const GoldImageResize& g : kGoldImageResize) {
        int64_t oh = 0, ow = 0;
        std::string why;
        CHECK_OK(smart_resize_image(g.h, g.w, 32, g.min_px, g.max_px, &oh, &ow, &why));
        if (oh != g.oh || ow != g.ow)
            std::fprintf(stderr, "    %lld x %lld in [%lld, %lld]: %lld x %lld, reference %lld x %lld\n",
                         (long long)g.h, (long long)g.w, (long long)g.min_px, (long long)g.max_px,
                         (long long)oh, (long long)ow, (long long)g.oh, (long long)g.ow);
        CHECK_EQ(oh, g.oh);
        CHECK_EQ(ow, g.ow);
    }
}

TEST(smart_resize_is_the_references_for_video) {
    for (const GoldVideoResize& g : kGoldVideoResize) {
        int64_t oh = 0, ow = 0;
        std::string why;
        CHECK_OK(smart_resize_video(g.t, g.h, g.w, 2, 32, g.min_px, g.max_px, &oh, &ow, &why));
        if (oh != g.oh || ow != g.ow)
            std::fprintf(stderr, "    %lld frames of %lld x %lld: %lld x %lld, reference %lld x %lld\n",
                         (long long)g.t, (long long)g.h, (long long)g.w, (long long)oh,
                         (long long)ow, (long long)g.oh, (long long)g.ow);
        CHECK_EQ(oh, g.oh);
        CHECK_EQ(ow, g.ow);
    }
}

TEST(the_frames_a_video_keeps_are_the_references) {
    for (const GoldSample& g : kGoldSample) {
        VideoInfo info;
        info.n_frames = g.total;
        info.fps = g.fps;
        const std::vector<int64_t> idx = sample_frames(info, 2.0, 4, 768);
        REQUIRE_EQ((int32_t)idx.size(), g.n);
        int off = 0;
        for (int32_t i = 0; i < g.n; ++i) off += idx[(size_t)i] != kGoldSampleIdx[g.first + i];
        if (off)
            std::fprintf(stderr, "    %lld frames at %g fps: %d of %d indices differ\n",
                         (long long)g.total, g.fps, off, g.n);
        CHECK_EQ(off, 0);
    }
}

TEST(a_picture_patchifies_as_the_reference_does) {
    Processor p;
    REQUIRE(p.init(qwen_cfg(), [](const std::string&) { return std::vector<int32_t>{ 1 }; }) >= 0);
    std::shared_ptr<Item> it;
    std::string why;
    CHECK_OK(p.image_from(frame(0, 256, 320), &it, &why));
    REQUIRE(it != nullptr);
    CHECK_EQ(it->grid_t, kGoldImageGrid[0]);
    CHECK_EQ(it->grid_h, kGoldImageGrid[1]);
    CHECK_EQ(it->grid_w, kGoldImageGrid[2]);
    REQUIRE_EQ(it->pixels.size(), (size_t)it->n_patch * 1536);
    for (int i = 0; i < 16; ++i) CHECK_EQ(it->pixels[(size_t)i], kGoldImageHead[i]);
    CHECK_EQ(fnv(it->pixels), kGoldImageFnv);

    /* <|vision_start|>, a pad a merged row, <|vision_end|>: the template's triple with the pad run
     * at its real length, which is what transformers substitutes. */
    const int32_t rows = (kGoldImageGrid[1] / 2) * (kGoldImageGrid[2] / 2);
    REQUIRE_EQ(it->expand.size(), (size_t)rows + 2);
    CHECK_EQ(it->expand.front(), 248053);
    CHECK_EQ(it->expand.back(), 248054);
    for (int32_t i = 1; i <= rows; ++i) CHECK_EQ(it->expand[(size_t)i], 248056);
    REQUIRE_EQ(it->seg_at.size(), (size_t)1);
    CHECK_EQ(it->seg_at[0], 1);
    CHECK_EQ(it->n_rows(), (int64_t)rows);
}

TEST(a_clip_patchifies_and_is_stamped_as_the_reference_does) {
    std::vector<std::string> stamps;
    Processor p;
    REQUIRE(p.init(qwen_cfg(), [&](const std::string& s) {
                stamps.push_back(s);
                return std::vector<int32_t>(s.size(), 7);   /* one token a byte: the length shows */
            }) >= 0);
    Video v;
    v.info.n_frames = 6;
    v.info.fps = 2.0;
    v.info.w = 96;
    v.info.h = 64;
    v.index = sample_frames(v.info, 2.0, 4, 768);
    for (int64_t i : v.index) v.frames.push_back(frame((int)i, 64, 96));
    std::shared_ptr<Item> it;
    std::string why;
    CHECK_OK(p.video_from(v, &it, &why));
    REQUIRE(it != nullptr);
    CHECK_EQ(it->grid_t, kGoldVideoGrid[0]);
    CHECK_EQ(it->grid_h, kGoldVideoGrid[1]);
    CHECK_EQ(it->grid_w, kGoldVideoGrid[2]);
    REQUIRE_EQ(it->pixels.size(), (size_t)it->n_patch * 1536);
    for (int i = 0; i < 16; ++i) CHECK_EQ(it->pixels[(size_t)i], kGoldVideoHead[i]);
    CHECK_EQ(fnv(it->pixels), kGoldVideoFnv);

    /* One stamp a group, in the reference's words and rounding: 0.25 s is "<0.2 seconds>". */
    const size_t n_stamps = sizeof(kGoldVideoStamps) / sizeof(kGoldVideoStamps[0]);
    REQUIRE_EQ(stamps.size(), n_stamps);
    for (size_t i = 0; i < n_stamps; ++i) CHECK_EQ(stamps[i], std::string(kGoldVideoStamps[i]));

    /* <stamp> <|vision_start|> pads <|vision_end|>, a group at a time, and nothing around them. */
    const int32_t rows = (kGoldVideoGrid[1] / 2) * (kGoldVideoGrid[2] / 2);
    size_t at = 0;
    REQUIRE_EQ(it->seg_at.size(), (size_t)kGoldVideoGrid[0]);
    for (int32_t g = 0; g < kGoldVideoGrid[0]; ++g) {
        at += stamps[(size_t)g].size();
        REQUIRE(at < it->expand.size());
        CHECK_EQ(it->expand[at], 248053);
        CHECK_EQ(it->seg_at[(size_t)g], (int32_t)(at + 1));
        for (int32_t r = 0; r < rows; ++r) CHECK_EQ(it->expand[at + 1 + (size_t)r], 248057);
        CHECK_EQ(it->expand[at + 1 + (size_t)rows], 248054);
        at += (size_t)rows + 2;
    }
    CHECK_EQ(at, it->expand.size());
}

TEST(the_rotary_layout_is_get_rope_index) {
    /* The prompt mkgolden.py built: an image of 2 x 3 merged rows in its vision pair, then a clip of
     * two groups of 2 x 4 rows, each group behind five tokens of timestamp. Only the placement and
     * the grids reach the layout, so the items carry nothing else. */
    auto img = std::make_shared<Item>();
    img->kind = Kind::Image;
    img->grid_t = 1; img->grid_h = 4; img->grid_w = 6;
    img->rows_h = 2; img->rows_w = 3; img->seg_rows = 6; img->n_seg = 1;
    img->seg_at = { 1 };
    auto vid = std::make_shared<Item>();
    vid->kind = Kind::Video;
    vid->grid_t = 2; vid->grid_h = 4; vid->grid_w = 8;
    vid->rows_h = 2; vid->rows_w = 4; vid->seg_rows = 8; vid->n_seg = 2;
    vid->seg_at = { kGoldRopeVideoSeg[0], kGoldRopeVideoSeg[1] };

    PromptMedia pm;
    Placed a; a.item = img; a.tok = kGoldRopeImageAt;
    Placed b; b.item = vid; b.tok = kGoldRopeVideoAt;
    pm.items = { a, b };
    pm.layout();
    REQUIRE_EQ(pm.rope.runs.size(), (size_t)3);

    int off = 0;
    for (int32_t i = 0; i < kGoldRopeN; ++i) {
        int32_t p[3];
        pm.rope.at(i, p);
        if (p[0] != kGoldRopeT[i] || p[1] != kGoldRopeH[i] || p[2] != kGoldRopeW[i]) {
            if (off < 4)
                std::fprintf(stderr, "    token %d: (%d, %d, %d), reference (%d, %d, %d)\n", i,
                             p[0], p[1], p[2], kGoldRopeT[i], kGoldRopeH[i], kGoldRopeW[i]);
            ++off;
        }
    }
    CHECK_EQ(off, 0);

    /* Generation continues from the reference's delta: position = index + delta, in all three. */
    CHECK_EQ(pm.rope.shift_at(kGoldRopeN), kGoldRopeDelta);
    int32_t p[3];
    pm.rope.at(kGoldRopeN + 5, p);
    CHECK_EQ(p[0], kGoldRopeN + 5 + kGoldRopeDelta);
    CHECK_EQ(p[1], p[0]);
    CHECK_EQ(p[2], p[0]);
}

/* THE DECODER ON EVERY FORMAT A REQUEST MAY CARRY. tests/data/media holds a solid red picture in
 * each still format media.cpp admits and a short solid red clip in each container and codec
 * (its README has the commands that made them); each must decode, at its size, to red. That is
 * also what holds a reduced FFmpeg build -- the container image's -- to the formats the server
 * accepts. A build without libavformat has no decoder, and the cases say so. */
namespace {

std::vector<uint8_t> media_file(const char* name) {
    std::ifstream f(std::string(RAD_MEDIA_FIXTURES) + "/" + name, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

/* Solid red through a YUV codec and back comes out near (254, 0, 0), not exactly. */
bool is_red(const Frame& f) {
    if (f.rgb.size() != (size_t)f.w * f.h * 3 || f.rgb.empty()) return false;
    for (size_t i = 0; i < f.rgb.size(); i += 3)
        if (f.rgb[i] < 200 || f.rgb[i + 1] > 60 || f.rgb[i + 2] > 60) return false;
    return true;
}

std::vector<int64_t> first_and_last(const VideoInfo& info, const void*) {
    if (info.n_frames <= 1) return {0};
    return {0, info.n_frames - 1};
}

}  /* namespace */

TEST(every_admitted_picture_format_decodes) {
    if (!decoder_available()) { std::printf("  SKIP no media decoder in this build\n"); return; }
    for (const char* name : { "red.png", "red.apng", "red.jpg", "red.webp", "red.gif", "red.bmp",
                              "red.tiff", "red.qoi", "red.ppm", "red.jls", "red.avif" }) {
        const std::vector<uint8_t> b = media_file(name);
        CHECK(!b.empty());
        Frame f;
        std::string why;
        const int rc = decode_image(b.data(), b.size(), int64_t(1) << 24, &f, &why);
        if (rc != RAD_OK) std::printf("  %s: %s\n", name, why.c_str());
        CHECK_EQ(rc, RAD_OK);
        const int want = std::string(name) == "red.avif" ? 64 : 32;
        CHECK_EQ(f.w, want);
        CHECK_EQ(f.h, want);
        CHECK(is_red(f));
    }
}

/* A PICTURE WIDER THAN A WHOLE NUMBER OF THE SCALER'S VECTORS: 4:2:0 at 1788 wide is converted to
 * RGB 12 bytes past 1788 x 3. Into a buffer of exactly that size those bytes were the next heap
 * chunk's header, and the server aborted at a later allocation (Codeberg #57). The mmap threshold
 * is raised so the RGB comes from the heap proper, as it does in a server that has freed large
 * buffers before; glibc then checks the neighbouring headers on every free below. */
TEST(a_picture_of_an_awkward_width_converts_inside_its_buffer) {
    if (!decoder_available()) { std::printf("  SKIP no media decoder in this build\n"); return; }
    const std::vector<uint8_t> b = media_file("red-1788x282.jpg");
    REQUIRE(!b.empty());
    mallopt(M_MMAP_THRESHOLD, 64 << 20);
    for (int i = 0; i < 8; ++i) {
        Frame f;
        std::string why;
        const int rc = decode_image(b.data(), b.size(), int64_t(1) << 24, &f, &why);
        if (rc != RAD_OK) std::printf("  %s\n", why.c_str());
        CHECK_EQ(rc, RAD_OK);
        CHECK_EQ(f.w, 1788);
        CHECK_EQ(f.h, 282);
        CHECK(is_red(f));
        std::vector<uint8_t> behind(4096, 1);
        CHECK_EQ(behind[0], 1);
    }
    mallopt(M_MMAP_THRESHOLD, 128 << 10);
}

TEST(every_admitted_video_format_decodes) {
    if (!decoder_available()) { std::printf("  SKIP no media decoder in this build\n"); return; }
    for (const char* name : { "red-h264.mp4", "red-hevc.mp4", "red-av1.mp4", "red-vp8.webm",
                              "red-vp9.webm", "red-h264.mkv", "red-h264.ts", "red-mpeg4.avi",
                              "red-theora.ogv" }) {
        const std::vector<uint8_t> b = media_file(name);
        CHECK(!b.empty());
        Video v;
        std::string why;
        const int rc = decode_video(b.data(), b.size(), first_and_last, nullptr, int64_t(1) << 24,
                                    &v, &why);
        if (rc != RAD_OK) std::printf("  %s: %s\n", name, why.c_str());
        CHECK_EQ(rc, RAD_OK);
        CHECK(v.info.n_frames >= 1);
        CHECK(!v.frames.empty());
        CHECK_EQ(v.frames.size(), v.index.size());
        for (const Frame& f : v.frames) {
            CHECK_EQ(f.w, 64);
            CHECK_EQ(f.h, 64);
            CHECK(is_red(f));
        }
    }
}

/* THE BANDS ARE CHECKED AS A WHOLE, because the command line can replace one end of a band and
 * leave the other to the container: a minimum stated alone can land above the container's maximum. */
TEST(a_media_configuration_with_an_empty_band_names_it) {
    mm::VisionConfig c;
    c.image_min_pixels = 65536;
    c.image_max_pixels = 16777216;
    c.video_min_pixels = 4096;
    c.video_max_pixels = 25165824;
    std::string why;
    CHECK_EQ(c.check(&why), RAD_OK);

    mm::VisionConfig b = c;
    b.image_min_pixels = 32 << 20;
    CHECK_EQ(b.check(&why), RAD_E_INVAL);
    CHECK(why.find("image_max_pixels") != std::string::npos);
    b = c;
    b.video_max_pixels = 1000;
    CHECK_EQ(b.check(&why), RAD_E_INVAL);
    CHECK(why.find("video_max_pixels") != std::string::npos);
    b = c;
    b.fps = 0.0;
    CHECK_EQ(b.check(&why), RAD_E_INVAL);
    b = c;
    b.min_frames = 10;
    b.max_frames = 5;
    CHECK_EQ(b.check(&why), RAD_E_INVAL);
    CHECK(why.find("max_frames") != std::string::npos);
}

/* THE AUDIO FRONT END IS THE REFERENCE'S. Gemma4AudioFeatureExtractor (transformers 5.18) on a
 * 16037-sample tone (0.5 sin 440 Hz + 0.25 sin 3 kHz at 16 kHz): 100 real frames, and these
 * log-mel values. The front end stores bf16, so each is checked to bf16's resolution. */
TEST(the_audio_front_end_is_the_references) {
    mm::AudioConfig c;
    c.rate = 16000; c.frame_length = 320; c.hop = 160; c.fft = 512; c.n_mels = 128;
    c.min_freq = 0.0; c.max_freq = 8000.0; c.mel_floor = 1e-3;
    c.max_samples = 480000;
    c.tok_audio = 258881; c.tok_start = 256000; c.tok_end = 258883;
    c.merge = 4; c.max_frames = 3000;
    mm::Processor p;
    CHECK_EQ(p.init_audio(c), RAD_OK);
    const int n = 16037;
    std::vector<float> x((size_t)n);
    for (int i = 0; i < n; ++i) {
        const float t = (float)i / 16000.0f;
        x[(size_t)i] = 0.5f * std::sin(2.0f * 3.14159265358979f * 440.0f * t) +
                       0.25f * std::sin(2.0f * 3.14159265358979f * 3000.0f * t);
    }
    std::shared_ptr<mm::Item> it;
    std::string why;
    CHECK_EQ(p.audio_from(x, &it, &why), RAD_OK);
    CHECK(it != nullptr);
    if (!it) return;
    CHECK_EQ(it->valid, 100);
    CHECK_EQ(it->seg_rows, 25);
    CHECK_EQ(it->grid_h, 100);
    CHECK_EQ(it->expand.size(), (size_t)27);
    CHECK_EQ(it->expand.front(), 256000);
    CHECK_EQ(it->expand.back(), 258883);
    struct Want { int frame, bin; float v; };
    const Want want[] = { { 0, 0, -6.907755374908447f }, { 0, 14, 0.5496962070465088f },
                          { 1, 14, -2.903297185897827f }, { 50, 14, -2.905748128890991f },
                          { 50, 96, -5.7037482261657715f }, { 99, 14, -2.902763605117798f },
                          { 99, 127, -5.386524200439453f } };
    for (const Want& w : want) {
        const float got = rad_bf16_to_f32(it->pixels[(size_t)(w.frame * 128 + w.bin)]);
        CHECK_NEAR(got, w.v, 0.008f * std::max(1.0f, std::fabs(w.v)));
    }
    /* A clip shorter than one real frame is <boa><eoa> and nothing to encode. */
    std::vector<float> tiny(150, 0.1f);
    CHECK_EQ(p.audio_from(tiny, &it, &why), RAD_OK);
    CHECK_EQ(it->seg_rows, 0);
    CHECK(it->encoded);
    CHECK_EQ(it->expand.size(), (size_t)2);
}

/* QWEN3-ASR'S FRONT END IS THE REFERENCE'S, AND ITS CHUNKS ARE STAGED APART. Qwen3ASRFeatureExtractor
 * (transformers 5.18) on the same two-tone signal: 23456 samples are 146 real frames, one whole
 * chunk of 100 and one of 46, which the encoder keeps 13 and 6 rows of -- so 19 placeholders and
 * 104 + 48 staged frames, the whole chunk's last four read as zero. 3000 samples are zero-padded to
 * the extractor's 8000 first: 50 frames, 7 rows, and the padding's frames sit at the clip's floor
 * (its maximum less 8, then (x + 4) / 4). */
TEST(the_qwen3_asr_front_end_is_the_references) {
    mm::AudioConfig c;
    c.family = mm::AudioFamily::Qwen3ASR;
    c.rate = 16000; c.frame_length = 400; c.hop = 160; c.fft = 400; c.n_mels = 128;
    c.min_freq = 0.0; c.max_freq = 8000.0; c.min_samples = 8000; c.chunk = 100;
    c.tok_audio = 151676; c.tok_start = 151669; c.tok_end = 151670;
    c.merge = 8; c.max_frames = 3120;
    mm::Processor p;
    CHECK_EQ(p.init_audio(c), RAD_OK);
    CHECK_EQ(p.audio_config().max_samples, (int64_t)480000);
    auto tone = [](int n) {
        std::vector<float> x((size_t)n);
        for (int i = 0; i < n; ++i) {
            const float t = (float)i / 16000.0f;
            x[(size_t)i] = 0.5f * std::sin(2.0f * 3.14159265358979f * 440.0f * t) +
                           0.25f * std::sin(2.0f * 3.14159265358979f * 3000.0f * t);
        }
        return x;
    };
    struct Want { int frame, bin; float v; };
    auto staged_at = [](int frame) { return (frame / 100) * 104 + frame % 100; };
    std::shared_ptr<mm::Item> it;
    std::string why;

    CHECK_EQ(p.audio_from(tone(23456), &it, &why), RAD_OK);
    CHECK(it != nullptr);
    if (!it) return;
    CHECK_EQ(it->valid, 146);
    CHECK_EQ(it->seg_rows, 19);
    CHECK_EQ(it->grid_h, 152);
    CHECK_EQ(it->n_seg, 1);
    CHECK_EQ(it->expand.size(), (size_t)21);
    CHECK_EQ(it->expand.front(), 151669);
    CHECK_EQ(it->expand[1], 151676);
    CHECK_EQ(it->expand.back(), 151670);
    const Want want[] = { { 0, 18, 0.7657754421234131f }, { 1, 18, 1.4826123714447021f },
                          { 50, 17, 1.3374924659729004f }, { 50, 18, 1.4853556156158447f },
                          { 50, 88, 1.16568124294281f }, { 99, 88, 1.1656821966171265f },
                          { 100, 18, 1.485356092453003f }, { 145, 18, 1.485353708267212f },
                          { 145, 89, -0.5146430730819702f }, { 144, 19, 1.2752504348754883f },
                          { 70, 0, -0.5146430730819702f } };
    for (const Want& w : want) {
        const float got = rad_bf16_to_f32(it->pixels[(size_t)(staged_at(w.frame) * 128 + w.bin)]);
        CHECK_NEAR(got, w.v, 0.008f * std::max(1.0f, std::fabs(w.v)));
    }
    /* The whole chunk's alignment frames are zeros and read as zero; the next chunk reads from its
     * first frame; the last chunk's padding past its 46 real frames is the reference's zeros. */
    for (int f = 100; f < 104; ++f)
        for (int b = 0; b < 128; ++b) CHECK_EQ(it->pixels[(size_t)(f * 128 + b)], 0);
    std::vector<int32_t> planes(4 * 152);
    it->coords(0, 152, planes.data());
    for (int f = 0; f < 152; ++f) {
        CHECK_EQ(planes[(size_t)f], f);
        CHECK_EQ(planes[(size_t)(152 + f)], (f >= 100 && f < 104) ? 0 : 1);
        CHECK_EQ(planes[(size_t)(2 * 152 + f)], 146);
        CHECK_EQ(planes[(size_t)(3 * 152 + f)], 152);
    }
    for (int f = 104 + 46; f < 152; ++f) CHECK_EQ(it->pixels[(size_t)(f * 128 + 18)], 0);

    CHECK_EQ(p.audio_from(tone(3000), &it, &why), RAD_OK);
    CHECK_EQ(it->valid, 50);
    CHECK_EQ(it->seg_rows, 7);
    CHECK_EQ(it->grid_h, 56);
    const Want short_want[] = { { 0, 18, 0.7657754421234131f }, { 1, 18, 1.4826123714447021f },
                                { 49, 18, -0.5146448612213135f }, { 49, 89, -0.5146448612213135f },
                                { 48, 19, -0.5146448612213135f } };
    for (const Want& w : short_want) {
        const float got = rad_bf16_to_f32(it->pixels[(size_t)(w.frame * 128 + w.bin)]);
        CHECK_NEAR(got, w.v, 0.008f * std::max(1.0f, std::fabs(w.v)));
    }
    /* Longer than one pass is refused, not cut: the reference does not truncate. */
    CHECK_EQ(p.audio_from(std::vector<float>(480001, 0.0f), &it, &why), RAD_E_INVAL);
    CHECK(why.find("longer than one audio encoder pass") != std::string::npos);
}

/* A WHOLE CHUNK KEEPS 13 ROWS: three convolutions of kernel 3, stride 2, padding 1 -- and the
 * chunk shorter than that keeps what the reference's _post_cnn_length gives it. */
TEST(a_chunk_keeps_the_rows_three_convolutions_leave) {
    CHECK_EQ(mm::AudioConfig::chunk_rows(100), 13);
    CHECK_EQ(mm::AudioConfig::chunk_rows(97), 13);
    CHECK_EQ(mm::AudioConfig::chunk_rows(96), 12);
    CHECK_EQ(mm::AudioConfig::chunk_rows(46), 6);
    CHECK_EQ(mm::AudioConfig::chunk_rows(1), 1);
    CHECK_EQ(mm::AudioConfig::chunk_rows(0), 0);
}

/* A STREAM RESAMPLES AS ONE PIECE WOULD, and cleanly: a tone under the lower Nyquist frequency
 * comes through at its frequency and level, one over it is taken out rather than folded back, a
 * constant stays that constant, and pushing the stream in pieces changes no sample. */
TEST(a_resampled_stream_is_its_tone_whether_pushed_whole_or_in_pieces) {
    auto tone = [](double hz, int32_t rate, size_t n) {
        std::vector<float> x(n);
        for (size_t i = 0; i < n; ++i)
            x[i] = (float)(0.5 * std::sin(2.0 * M_PI * hz * (double)i / rate));
        return x;
    };
    const std::vector<float> in = tone(1000.0, 24000, 24000);
    mm::Resampler whole(24000, 16000), parts(24000, 16000);
    std::vector<float> a, b;
    whole.push(in.data(), in.size(), &a);
    whole.flush(&a);
    for (size_t i = 0, k = 1; i < in.size(); i += k, k = k % 997 + 13)
        parts.push(in.data() + i, std::min(k, in.size() - i), &b);
    parts.flush(&b);
    CHECK_EQ(a.size(), (size_t)16000);
    CHECK(a == b);
    const std::vector<float> want = tone(1000.0, 16000, 16000);
    double err = 0.0;
    for (size_t i = 200; i < 15800; ++i) err = std::max(err, (double)std::fabs(a[i] - want[i]));
    CHECK(err < 2e-3);

    /* 10 kHz is past 16 kHz's Nyquist frequency: gone, not folded back to 6 kHz. */
    const std::vector<float> high = tone(10000.0, 24000, 24000);
    mm::Resampler down(24000, 16000);
    std::vector<float> c;
    down.push(high.data(), high.size(), &c);
    down.flush(&c);
    double rms = 0.0;
    for (size_t i = 200; i + 200 < c.size(); ++i) rms += (double)c[i] * c[i];
    rms = std::sqrt(rms / (double)(c.size() - 400));
    CHECK(rms < 0.005);   /* it went in at 0.35 */

    /* Up from 8 kHz: a constant is that constant, and the length doubles. */
    const std::vector<float> dc(4000, 0.25f);
    mm::Resampler up(8000, 16000);
    std::vector<float> u;
    up.push(dc.data(), dc.size(), &u);
    up.flush(&u);
    CHECK_EQ(u.size(), (size_t)8000);
    for (size_t i = 100; i < 7900; ++i) CHECK_NEAR(u[i], 0.25f, 1e-4f);

    mm::Resampler same(16000, 16000);
    std::vector<float> p;
    same.push(in.data(), 100, &p);
    CHECK(std::equal(p.begin(), p.end(), in.begin()) && p.size() == 100);
    CHECK(mm::Resampler::takes(24000) && mm::Resampler::takes(44100));
    CHECK(!mm::Resampler::takes(23999));
}

RAD_TEST_MAIN()
