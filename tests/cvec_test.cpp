/* cvec_test.cpp -- the control vector's loader (core/cvec.h).
 *
 * The vector is the published package's format: a GGUF `controlvector` with one unit f32
 * `direction.<l>` per layer and three metadata keys. These cases write such a file, then check
 * both what the loader accepts and, just as important, what it refuses: a vector from another
 * architecture, one of the wrong width, and a layer range with a gap must stop startup rather than
 * steer a model along a direction that does not describe its residual stream.
 *
 * The compatibility question the port turns on is answered here rather than assumed: the file's
 * directions are 2560 wide and a Flash-Next container's stream is 2560, and the file states
 * `qwen4exp` as its architecture hint.
 */
#include "rad_test.h"

#include "cvec.h"
#include "rad_core.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace {

/* A minimal GGUF writer, just enough for a control vector: the header, a string/int KV table, one
 * F32 one-dimensional tensor per direction, and the data blob at the file's alignment. */
struct GgufWriter {
    struct T { std::string name; std::vector<float> data; int64_t ne1 = 0; };
    std::vector<std::pair<std::string, std::string>> strs;
    std::vector<std::pair<std::string, int32_t>> ints;
    std::vector<T> tensors;

    static void u32(std::string& out, uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back((char) ((v >> (8 * i)) & 0xff));
    }
    static void u64(std::string& out, uint64_t v) {
        for (int i = 0; i < 8; ++i) out.push_back((char) ((v >> (8 * i)) & 0xff));
    }
    static void str(std::string& out, const std::string& s) {
        u64(out, s.size());
        out += s;
    }

    void write(const std::string& path, uint64_t alignment = 32) const {
        std::string h;
        h += "GGUF";
        u32(h, 3);
        u64(h, tensors.size());
        u64(h, strs.size() + ints.size() + 1);   /* + general.alignment */
        for (const auto& [k, v] : strs) {
            str(h, k);
            u32(h, 8);   /* GGUF_STR */
            str(h, v);
        }
        for (const auto& [k, v] : ints) {
            str(h, k);
            u32(h, 5);   /* GGUF_I32 */
            u32(h, (uint32_t) v);
        }
        str(h, "general.alignment");
        u32(h, 4);   /* GGUF_U32 */
        u32(h, (uint32_t) alignment);

        uint64_t off = 0;
        std::string dir;
        for (const T& t : tensors) {
            str(dir, t.name);
            if (t.ne1 > 0) {
                u32(dir, 2);                                       /* n_dims */
                u64(dir, (uint64_t) (t.data.size() / (size_t) t.ne1)); /* ne[0] */
                u64(dir, (uint64_t) t.ne1);                        /* ne[1] */
            } else {
                u32(dir, 1);                        /* n_dims */
                u64(dir, (uint64_t) t.data.size()); /* ne[0] */
            }
            u32(dir, 0);                        /* ggml type 0 = F32 */
            const uint64_t padded = t.data.size() * 4;
            u64(dir, off);
            off += (padded + alignment - 1) / alignment * alignment;
        }
        h += dir;
        while (h.size() % alignment) h.push_back('\0');
        for (const T& t : tensors) {
            h.append((const char*) t.data.data(), t.data.size() * 4);
            while (h.size() % alignment) h.push_back('\0');
        }
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(h.data(), (std::streamsize) h.size());
    }
};

/* A vector with the published package's shape: `layers` directions of `n` values, each a unit
 * vector, plus the metadata its header carries. */
GgufWriter make_vector(int64_t n, int layers, const char* arch = "controlvector",
                       const char* hint = "qwen4exp") {
    GgufWriter w;
    w.strs.push_back({ "general.architecture", arch });
    w.strs.push_back({ "controlvector.model_hint", hint });
    w.ints.push_back({ "controlvector.layer_count", (int32_t) layers });
    for (int l = 1; l <= layers; ++l) {
        std::vector<float> d((size_t) n);
        for (int64_t i = 0; i < n; ++i) d[(size_t) i] = (float) std::sin(0.001 * (double) (l + 1) *
                                                                       (double) i + 0.1 * l);
        double ss = 0.0;
        for (float v : d) ss += (double) v * v;
        const float inv = (float) (1.0 / std::sqrt(ss));
        for (float& v : d) v *= inv;
        w.tensors.push_back({ "direction." + std::to_string(l), std::move(d) });
    }
    return w;
}

struct Loaded {
    rad::ControlVector cv;
    std::string err;
    int rc = 0;
};

/* A vector file, optionally with the package's JSON beside it (which is where the operation's
 * parameters live: there is no flag for them). */
Loaded load(const GgufWriter& w, int64_t n_embd, int64_t model_layers, const std::string& leaf,
            const std::string& json = std::string(), int64_t n_hc = 1) {
    const std::string path = radtest::tmp_path(leaf);
    w.write(path);
    if (!json.empty()) {
        const std::string side = path.substr(0, path.find_last_of('.')) + ".json";
        std::ofstream f(side, std::ios::binary | std::ios::trunc);
        f << json;
    }
    Loaded out;
    out.rc = rad::control_vector_load(path, "qwen4exp", n_embd, model_layers, &out.cv, &out.err,
                                      {}, n_hc);
    return out;
}

}  // namespace

TEST(the_published_shape_loads_and_is_normalised) {
    /* 47 directions of 2560 for a 48-layer model with the published package's JSON beside it:
     * its range, 4..44, steers. */
    const char* kPublished = R"({"mode":"project","scale":1.0,"layer_range":[4,44]})";
    const Loaded f = load(make_vector(2560, 47), 2560, 48, "flash-next.gguf", kPublished);
    CHECK_OK(f.rc);
    CHECK_EQ(f.cv.n_embd, (int64_t) 2560);
    CHECK_EQ(f.cv.first, 4);
    CHECK_EQ(f.cv.last, 44);
    /* Indexed by layer, so row 0 exists (the format has no direction for it) and 47 rows follow. */
    CHECK_EQ(f.cv.n_layers, (int64_t) 48);
    CHECK_EQ(f.cv.n_dirs, (int64_t) 47);

    for (int l = 1; l <= 47; ++l) {
        double ss = 0.0;
        for (int64_t i = 0; i < 2560; ++i)
            ss += (double) f.cv.dir[(size_t) (l * 2560 + i)] *
                  (double) f.cv.dir[(size_t) (l * 2560 + i)];
        CHECK_NEAR(std::sqrt(ss), 1.0, 1e-5);
        /* Unit rows, so the stored norm -- what llama.cpp keeps as `scales[il]` -- is 1 where the
         * range steers, and 0 outside it: the plugin declares an op exactly where it is nonzero. */
        CHECK_NEAR(f.cv.scales[(size_t) l], (l >= 4 && l <= 44) ? 1.0f : 0.0f, 1e-5);
    }
    /* Outside the range nothing is steered: no op, and the scale says so too. */
    CHECK_EQ(f.cv.covers(3), false);
    CHECK_EQ(f.cv.covers(4), true);
    CHECK_EQ(f.cv.covers(44), true);
    CHECK_EQ(f.cv.covers(45), false);

    /* The cache partition: nonzero with a vector loaded, and stable across loads of one file. */
    const Loaded again = load(make_vector(2560, 47), 2560, 48, "flash-next-2.gguf", kPublished);
    CHECK_OK(again.rc);
    CHECK(rad::control_vector_salt(f.cv) != 0);
    CHECK_EQ(rad::control_vector_salt(f.cv), rad::control_vector_salt(again.cv));
}

TEST(a_vector_for_another_architecture_is_refused) {
    /* A direction inferred from another model's residual basis is noise here. The hint is the one
     * place the file names its architecture, so it is checked when present. */
    const Loaded l = load(make_vector(2560, 47, "controlvector", "gemma4"), 2560, 48,
                          "wrong-arch.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("gemma4") != std::string::npos);
}

TEST(a_vector_of_the_wrong_width_is_refused) {
    /* 2048-wide directions in a 2560-wide model: the kernel would read past the row. */
    const Loaded l = load(make_vector(2048, 47), 2560, 48, "wrong-width.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("2560") != std::string::npos);
}

TEST(a_layer_range_with_a_gap_is_refused) {
    /* A vector with no direction for layer 30 while the range covers it would serve a model that
     * is silently unsteered on that layer -- a different model from the one the file describes. */
    GgufWriter w = make_vector(2560, 47);
    std::vector<GgufWriter::T> kept;
    for (auto& t : w.tensors)
        if (t.name != "direction.30") kept.push_back(t);
    w.tensors = std::move(kept);
    const Loaded l = load(w, 2560, 48, "gap.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("30") != std::string::npos);
}

TEST(not_a_control_vector_is_refused) {
    const Loaded l = load(make_vector(2560, 47, "qwen4exp", "qwen4exp"), 2560, 48,
                          "wrong-kind.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("controlvector") != std::string::npos);
}

/* The operation's parameters come from the package's own JSON, not a command line. A JSON that
 * states a range or scale is honoured; without one every direction the file carries steers at
 * scale 1; one that names another mode, or is not JSON, is refused by name. */
TEST(the_packages_json_sets_the_range_and_scale) {
    const Loaded a = load(make_vector(2560, 47), 2560, 48, "json-range.gguf",
                          R"({"mode":"project","scale":0.5,"layer_range":[8,20]})");
    CHECK_OK(a.rc);
    CHECK_EQ(a.cv.first, 8);
    CHECK_EQ(a.cv.last, 20);
    CHECK_NEAR(a.cv.scales[(size_t) 8], 0.5f, 1e-5);
    CHECK_EQ(a.cv.covers(7), false);
    CHECK_EQ(a.cv.covers(21), false);
    CHECK_EQ(a.cv.scales[(size_t) 7], 0.0f);
    CHECK_EQ(a.cv.scales[(size_t) 21], 0.0f);

    /* Additive mode loads with its range and scale; an unknown mode is refused. */
    const Loaded b = load(make_vector(2560, 47), 2560, 48, "json-add.gguf",
                          R"({"mode":"add","scale":0.1,"layer_range":[16,32]})");
    CHECK_OK(b.rc);
    CHECK(b.cv.mode == rad::CvecMode::Add);
    CHECK_EQ(b.cv.first, 16);
    CHECK_EQ(b.cv.last, 32);
    CHECK_NEAR(b.cv.scales[(size_t) 16], 0.1f, 1e-5);

    const Loaded u = load(make_vector(2560, 47), 2560, 48, "json-badmode.gguf",
                          R"({"mode":"rotate","scale":0.1,"layer_range":[16,32]})");
    CHECK(u.rc < 0);
    CHECK(u.err.find("'rotate'") != std::string::npos);

    /* Not JSON. */
    const Loaded c = load(make_vector(2560, 47), 2560, 48, "json-broken.gguf", "{ not json");
    CHECK(c.rc < 0);
    CHECK(c.err.find("json-broken.json") != std::string::npos);

    /* No JSON: every direction the file carries, 1..47, at scale 1. No model's layer count picks
     * a range. */
    const Loaded d = load(make_vector(2560, 47), 2560, 48, "json-none.gguf");
    CHECK_OK(d.rc);
    CHECK_EQ(d.cv.first, 1);
    CHECK_EQ(d.cv.last, 47);
    CHECK_NEAR(d.cv.scales[(size_t) 1], 1.0f, 1e-5);
    CHECK_NEAR(d.cv.scales[(size_t) 47], 1.0f, 1e-5);
}

TEST(a_unit_vector_gives_scale_one_at_every_steered_layer) {
    const std::string path = radtest::tmp_path("scaled.gguf");
    make_vector(2560, 47).write(path);
    rad::ControlVector cv;
    std::string why;
    CHECK_OK(rad::control_vector_load(path, "qwen4exp", 2560, 48, &cv, &why));
    CHECK_NEAR(cv.scales[(size_t) 4], 1.0f, 1e-5);
    CHECK_NEAR(cv.scales[(size_t) 44], 1.0f, 1e-5);
}

/* Discovery is the branch's policy -- a file beside the model makes the capability available -- so
 * the order it searches in is part of the contract: the container's sidecar, then its directory,
 * then each `$RADIANCE_HOME/vectors`, with an empty file skipped rather than reported as found. */
TEST(discovery_finds_the_sidecar_then_the_directory_then_the_home) {
    const std::string dir   = radtest::tmpdir();
    const std::string model = dir + "/model.gguf";
    const std::string home  = dir + "/home";
    const std::string hvec  = home + "/vectors/qwen4exp-control-vector.gguf";
    std::string found, tried;

    /* Nothing anywhere: no answer, and the candidates are named for the log line. */
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK(found.empty());
    CHECK(tried.find(dir + "/model.control-vector.gguf") != std::string::npos);

    /* A home's vectors/ entry is the last candidate, and an empty file there is not a vector (the
     * loader would refuse it), so discovery keeps looking rather than reporting it. */
    std::filesystem::create_directories(home + "/vectors");
    std::ofstream(hvec, std::ios::binary).close();
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK(found.empty());
    make_vector(2560, 47).write(hvec);
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK_EQ(found, hvec);

    /* The container's directory beats every home; the sidecar beats the directory. */
    make_vector(2560, 47).write(dir + "/control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK_EQ(found, dir + "/control-vector.gguf");
    make_vector(2560, 47).write(dir + "/model.control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK_EQ(found, dir + "/model.control-vector.gguf");

    /* Homes separated by `:` are searched in order: one without a vector defers to the next. */
    const std::string dir2 = dir + "/two";
    std::filesystem::create_directories(dir2 + "/vectors");
    make_vector(2560, 47).write(dir2 + "/vectors/qwen4exp-control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(dir2 + "/m.gguf", "qwen4exp", dir + "/none:" + dir2,
                                          &found, &tried));
    CHECK_EQ(found, dir2 + "/vectors/qwen4exp-control-vector.gguf");
}

/* The range is the package's, and it must lie inside the container. Twenty directions fit a
 * 32-layer model; a JSON naming 4..40 does not. */
TEST(a_layer_range_past_the_model_is_refused) {
    const Loaded l = load(make_vector(2560, 20), 2560, 32, "range-past.gguf",
                          R"({"mode":"project","scale":1.0,"layer_range":[4,40]})");
    CHECK(l.rc < 0);
    CHECK(l.err.find("runs past") != std::string::npos);
}

/* A layer index the table cannot hold: a 48-layer model's table is rows 0..47, indexed by layer, so
 * direction.48 names one row past it -- as does a JSON range ending at 48. Both are refused rather
 * than writing or reading past the table. */
TEST(a_layer_at_the_models_own_count_is_refused) {
    const Loaded a = load(make_vector(2560, 48), 2560, 48, "layer-48.gguf");
    CHECK(a.rc < 0);
    CHECK(a.err.find("outside") != std::string::npos);

    const Loaded b = load(make_vector(2560, 47), 2560, 48, "range-to-48.gguf",
                          R"({"mode":"project","scale":1.0,"layer_range":[4,48]})");
    CHECK(b.rc < 0);
    CHECK(b.err.find("runs past") != std::string::npos);
}

/* ------------------------------------------------------------------ uploads and loader hardening */
namespace {

std::vector<uint8_t> bytes_of(const GgufWriter& w, const std::string& leaf) {
    const std::string path = radtest::tmp_path(leaf);
    w.write(path);
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

int load_bytes(std::vector<uint8_t> b, int64_t n, int64_t layers, rad::ControlVector* cv,
               std::string* why, const rad::CvecTune& t = {}) {
    return rad::control_vector_load_bytes(std::move(b), "upload", "qwen4exp", n, layers, cv, why, t);
}

rad::CvecTune tune(int first, int last, float strength) {
    rad::CvecTune t;
    t.first = first;
    t.last = last;
    t.strength = strength;
    return t;
}

/* A loaded vector of 8-wide directions for a 4-layer model, direction l the basis vector
 * l - 1 + shift, of length `len`. */
rad::ControlVector small_vector(int shift, float len = 1.0f, float strength = 1.0f) {
    GgufWriter w = make_vector(8, 3);
    for (size_t t = 0; t < w.tensors.size(); ++t) {
        std::vector<float>& d = w.tensors[t].data;
        d.assign(8, 0.0f);
        d[(t + (size_t) shift) % 8] = len;
    }
    rad::ControlVector cv;
    std::string why;
    CHECK_OK(load_bytes(bytes_of(w, "small.gguf"), 8, 4, &cv, &why, tune(1, 3, strength)));
    return cv;
}

}  // namespace

TEST(bytes_load_as_the_file_does_and_the_request_states_the_range) {
    const GgufWriter w = make_vector(64, 7);
    const Loaded file = load(w, 64, 8, "as-bytes.gguf",
                             R"({"mode":"project","scale":0.5,"layer_range":[2,5]})");
    CHECK_OK(file.rc);
    rad::ControlVector cv;
    std::string why;
    CHECK_OK(load_bytes(bytes_of(w, "as-bytes-2.gguf"), 64, 8, &cv, &why, tune(2, 5, 0.5f)));
    CHECK(cv.dir == file.cv.dir);
    CHECK(cv.scales == file.cv.scales);
    CHECK(cv.norms == file.cv.norms);
    CHECK_EQ(rad::control_vector_salt(cv), rad::control_vector_salt(file.cv));
    /* The caller's range and strength stand in place of the package JSON's. */
    rad::ControlVector over;
    const std::string path = radtest::tmp_path("as-bytes.gguf");
    CHECK_OK(rad::control_vector_load_upload(path, "qwen4exp", 64, 8, &over, &why, tune(3, 4, 2.0f)));
    CHECK_EQ(over.first, 3);
    CHECK_EQ(over.last, 4);
    CHECK_EQ(over.user_scale, 2.0f);
    CHECK_OK(rad::control_vector_load_upload(path, "qwen4exp", 64, 8, &over, &why));
    CHECK_EQ(over.first, 2);
    CHECK_EQ(over.user_scale, 0.5f);
}

TEST(hostile_uploads_are_refused) {
    rad::ControlVector cv;
    std::string why;
    const std::vector<uint8_t> good = bytes_of(make_vector(8, 3), "hostile.gguf");
    CHECK_OK(load_bytes(good, 8, 4, &cv, &why));
    CHECK(load_bytes({}, 8, 4, &cv, &why) < 0);
    CHECK(load_bytes(std::vector<uint8_t>(64, 'x'), 8, 4, &cv, &why) < 0);
    for (size_t cut : { (size_t) 3, (size_t) 10, (size_t) 24, good.size() / 2, good.size() - 40 })
        CHECK(load_bytes(std::vector<uint8_t>(good.begin(), good.begin() + (std::ptrdiff_t) cut), 8, 4,
                         &cv, &why) < 0);
    std::vector<uint8_t> counts = good;               /* an absurd tensor count */
    std::memset(counts.data() + 8, 0xff, 8);
    CHECK(load_bytes(counts, 8, 4, &cv, &why) < 0);
    std::vector<uint8_t> big = good;
    big.resize((size_t) rad::kCvecUploadMaxBytes + 1);
    CHECK(load_bytes(big, 8, 4, &cv, &why) < 0);
    CHECK(why.find("MiB") != std::string::npos);
    CHECK(load_bytes(good, 16, 4, &cv, &why) < 0);    /* width */
    CHECK(load_bytes(good, 8, 3, &cv, &why) < 0);     /* more layers than the model */
    for (const char* name : { "direction.01", "direction.1x", "direction.+1", "direction. 1",
                              "direction.", "direction.0", "direction.4", "direction.9999999999",
                              "weights.1" }) {
        GgufWriter w = make_vector(8, 3);
        w.tensors[0].name = name;
        CHECK(load_bytes(bytes_of(w, "name.gguf"), 8, 4, &cv, &why, tune(2, 3, 1.0f)) < 0);
    }
    const float inf = std::numeric_limits<float>::infinity();
    for (const float bad : { std::numeric_limits<float>::quiet_NaN(), inf, -inf }) {
        GgufWriter w = make_vector(8, 3);
        w.tensors[2].data[5] = bad;                   /* refused outside the range too */
        CHECK(load_bytes(bytes_of(w, "nan.gguf"), 8, 4, &cv, &why, tune(1, 2, 1.0f)) < 0);
    }
    for (const float len : { 0.0f, 1e-44f }) {        /* no direction, and none f32 can normalise */
        GgufWriter w = make_vector(8, 3);
        w.tensors[0].data.assign(8, 0.0f);
        w.tensors[0].data[0] = len;
        CHECK(load_bytes(bytes_of(w, "zero.gguf"), 8, 4, &cv, &why) < 0);
    }
    for (const float s : { 0.0f, -1.0f, rad::kCvecMaxStrength + 0.5f, inf,
                           std::numeric_limits<float>::quiet_NaN() })
        CHECK(load_bytes(good, 8, 4, &cv, &why, tune(1, 3, s)) < 0);
    CHECK(load_bytes(good, 8, 4, &cv, &why, tune(3, 2, 1.0f)) < 0);
    CHECK(load_bytes(good, 8, 4, &cv, &why, tune(0, 3, 1.0f)) < 0);
    CHECK(load_bytes(good, 8, 4, &cv, &why, tune(1, 4, 1.0f)) < 0);
}

TEST(a_path_upload_takes_only_a_small_regular_file) {
    rad::ControlVector cv;
    std::string why;
    const std::string dir = radtest::tmpdir();
    CHECK(rad::control_vector_load_upload(dir + "/none.gguf", "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(rad::control_vector_load_upload(dir, "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(why.find("regular file") != std::string::npos);
    const std::string fifo = radtest::tmp_path("cvec.fifo");
    std::filesystem::remove(fifo);
    REQUIRE_EQ(::mkfifo(fifo.c_str(), 0600), 0);
    CHECK(rad::control_vector_load_upload(fifo, "qwen4exp", 8, 4, &cv, &why) < 0);   /* no hang */
    std::filesystem::remove(fifo);
    const std::string big = radtest::tmp_path("big.gguf");
    std::ofstream(big, std::ios::binary) << std::string((size_t) rad::kCvecUploadMaxBytes + 1, 'x');
    CHECK(rad::control_vector_load_upload(big, "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(why.find("MiB") != std::string::npos);
    const std::string blocked = radtest::tmp_path("blocked.gguf");
    make_vector(8, 3).write(blocked);
    const std::string side = radtest::tmp_path("blocked.json");
    std::filesystem::remove(side);
    REQUIRE_EQ(::mkfifo(side.c_str(), 0600), 0);
    CHECK(rad::control_vector_load_upload(blocked, "qwen4exp", 8, 4, &cv, &why) < 0);
    std::filesystem::remove(side);
    CHECK_OK(rad::control_vector_load_upload(blocked, "qwen4exp", 8, 4, &cv, &why));
}

/* A folded row is the unit direction at length sqrt(|d| * strength), so a kernel at scale 1
 * removes what the single vector's scale |d| * strength removes; rows outside the range are zero. */
TEST(folding_carries_the_strength_and_range_in_the_rows) {
    for (const float len : { 1.0f, 0.25f, 3.0f })
        for (const float strength : { 1.0f, 0.5f, 7.0f }) {
            const rad::ControlVector base = small_vector(0, len, strength);
            rad::ControlVector cv = base;
            cv.first = 2;
            cv.last = 2;
            std::vector<float> rows;
            std::string why;
            CHECK_OK(rad::control_vector_fold(cv, &rows, &why));
            REQUIRE_EQ(rows.size(), (size_t) 32);
            for (int64_t l = 0; l < 4; ++l) {
                double ss = 0.0;
                for (int64_t i = 0; i < 8; ++i) ss += (double) rows[(size_t) (l * 8 + i)] *
                                                      rows[(size_t) (l * 8 + i)];
                CHECK_NEAR(ss, l == 2 ? (double) base.scales[(size_t) l] : 0.0, 1e-5);
            }
        }
    std::vector<float> rows;
    std::string why;
    rad::ControlVector cv = small_vector(0);
    cv.user_scale = rad::kCvecMaxStrength + 0.5f;     /* the cap is the admin routes', below */
    CHECK_OK(rad::control_vector_fold(cv, &rows, &why));
    cv.user_scale = std::numeric_limits<float>::infinity();
    CHECK(rad::control_vector_fold(cv, &rows, &why) < 0);
    cv.user_scale = 0.0f;
    CHECK(rad::control_vector_fold(cv, &rows, &why) < 0);
    cv.user_scale = 1.0f;
    cv.norms[2] = 0.0f;
    CHECK(rad::control_vector_fold(cv, &rows, &why) < 0);
}

/* A file the deployment found keeps what it always accepted; the same bytes brought by an admin
 * request are held to more. */
TEST(a_found_file_loads_as_before_and_an_upload_is_stricter) {
    GgufWriter odd = make_vector(8, 3);
    odd.tensors.push_back({ "direction.2x", std::vector<float>(8, 1.0f) });
    const Loaded found = load(odd, 8, 4, "odd-name.gguf");
    CHECK_OK(found.rc);
    CHECK_EQ(found.cv.last, 3);
    rad::ControlVector cv;
    std::string why;
    const std::string path = radtest::tmp_path("odd-name.gguf");
    CHECK(rad::control_vector_load_upload(path, "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(why.find("direction.2x") != std::string::npos);

    const Loaded strong = load(make_vector(8, 3), 8, 4, "strong.gguf",
                               R"({"mode":"project","scale":40.0})");
    CHECK_OK(strong.rc);
    const std::string spath = radtest::tmp_path("strong.gguf");
    CHECK(rad::control_vector_load_upload(spath, "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(why.find("at most 16") != std::string::npos);
    CHECK_OK(rad::control_vector_load_upload(spath, "qwen4exp", 8, 4, &cv, &why,
                                             tune(1, 3, 2.0f)));
    /* Seeded from that file, the slot re-tunes its range at the file's strength, and a re-tune
     * that states a strength is held to the cap. */
    rad::CvecSlots slots(1, "qwen4exp", 8, 4, rad::control_vector_base_scales(strong.cv));
    CHECK_OK(slots.seed("default", strong.cv, &why));
    const auto write = [](int, const std::vector<float>&, std::string*) { return (int) RAD_OK; };
    rad::CvecTune range;
    range.first = 2;
    CHECK_OK(slots.retune("default", range, write, &why));
    CHECK_EQ(slots.retune("default", tune(1, 3, 40.0f), write, &why), (int) RAD_E_INVAL);
}

TEST(slot_names_are_plain_and_never_the_booleans_words) {
    for (const char* ok : { "default", "a", "refusal-v2.1_x", "True", "0" })
        CHECK(rad::control_vector_name_ok(ok));
    for (const char* bad : { "", "true", "false", "on", "off", "a b", "a/b", "a:b", "\xc3\xa9" })
        CHECK(!rad::control_vector_name_ok(bad));
    CHECK(rad::control_vector_name_ok(std::string(64, 'a')));
    CHECK(!rad::control_vector_name_ok(std::string(65, 'a')));
}

/* The single vector's salt is the hash it was before slots existed (the value upstream d8af833a
 * computes for this file). */
static constexpr uint64_t GOLDEN_SALT = 0xc9366479b9e25373ull;
TEST(the_single_vector_salt_is_unchanged) {
    const uint64_t salt = rad::control_vector_salt(small_vector(0));
    fprintf(stderr, "    golden salt %016llx\n", (unsigned long long) salt);
    CHECK_EQ(salt, GOLDEN_SALT);
}

/* ------------------------------------------------------------------ the slot table */
namespace {

using Slots = rad::CvecSlots;
constexpr std::chrono::milliseconds kNoWait{0};

/* A table of `n` slots over a host copy, written as the engine writes the cards. */
struct Table {
    Slots              slots;
    std::vector<float> card;
    int                writes = 0, answer = RAD_OK;
    explicit Table(int n) : slots(n, "qwen4exp", 8, 4), card((size_t) n * 32, 0.0f) {}
    Slots::Writer writer() {
        return [this](int slot, const std::vector<float>& rows, std::string* err) {
            ++writes;
            if (answer != RAD_OK) {
                if (err) *err = "injected";
                return answer;
            }
            std::copy(rows.begin(), rows.end(), card.begin() + (std::ptrdiff_t) slot * 32);
            return (int) RAD_OK;
        };
    }
    int put(const std::string& name, const rad::ControlVector& cv) {
        std::string why;
        return slots.install(name, cv, writer(), &why);
    }
    uint64_t salt(const std::string& name) {
        Slots::Lease l;
        std::string why;
        return slots.acquire(name, &l, &why, kNoWait) == RAD_OK ? l.salt : 0;
    }
};

}  // namespace

TEST(a_slot_table_must_fit_a_rows_int32_switch) {
    CHECK(Slots::fits(4, 48, 2560));
    CHECK(Slots::fits(64, 48, 2560));
    CHECK(!Slots::fits(65, 48, 2560));
    CHECK(!Slots::fits(0, 48, 2560));
    CHECK(!Slots::fits(2, 1 << 15, 1 << 15));          /* 2^31 elements */
    CHECK(!Slots::fits(64, INT64_MAX / 2, 8));
    CHECK(Slots::fits(1, 1, (int64_t) INT32_MAX - 1));
    CHECK(!Slots::fits(1, 1, (int64_t) INT32_MAX));
}

TEST(a_request_claims_a_slot_by_name_and_its_block_offset) {
    Table t(3);
    CHECK_OK(t.put("default", small_vector(0)));
    CHECK_OK(t.put("b", small_vector(1)));
    CHECK_OK(t.put("c", small_vector(2)));
    CHECK_EQ(t.put("d", small_vector(3)), (int) RAD_E_FULL);
    Slots::Lease a, b, c, none;
    std::string why;
    CHECK_OK(t.slots.acquire("default", &a, &why));
    CHECK_OK(t.slots.acquire("b", &b, &why));
    CHECK_OK(t.slots.acquire("c", &c, &why));
    CHECK_EQ(a.offset, 0);
    CHECK_EQ(b.offset, 32);
    CHECK_EQ(c.offset, 64);
    CHECK(a.salt && b.salt && a.salt != b.salt);
    CHECK(a.hold != nullptr && b.hold != nullptr && c.hold != nullptr);
    CHECK_EQ(t.slots.acquire("d", &none, &why), (int) RAD_E_NOTFOUND);
    CHECK(!none.hold);
    CHECK_EQ(t.slots.in_use("b"), 1);
    std::shared_ptr<void> copy = b.hold;
    b.hold.reset();
    CHECK_EQ(t.slots.in_use("b"), 1);                  /* the n choices share one claim */
    copy.reset();
    CHECK_EQ(t.slots.in_use("b"), 0);
}

TEST(a_slot_in_use_is_neither_written_retuned_nor_removed) {
    Table t(2);
    CHECK_OK(t.put("default", small_vector(0)));
    Slots::Lease l;
    std::string why;
    CHECK_OK(t.slots.acquire("default", &l, &why));
    const std::vector<float> before = t.card;
    const int writes = t.writes;
    CHECK_EQ(t.put("default", small_vector(1)), (int) RAD_E_STATE);
    CHECK_EQ(t.slots.retune("default", tune(1, 2, 2.0f), t.writer(), &why), (int) RAD_E_STATE);
    CHECK_EQ(t.slots.remove("default", &why), (int) RAD_E_STATE);
    CHECK_EQ(t.writes, writes);
    CHECK(t.card == before);
    CHECK_OK(t.put("other", small_vector(1)));         /* another slot is free to change */
    l.hold.reset();
    CHECK_OK(t.put("default", small_vector(1)));
    CHECK(t.salt("default") != l.salt);
}

TEST(the_salt_follows_the_slots_bytes) {
    Table t(2);
    CHECK_OK(t.put("default", small_vector(0)));
    const uint64_t first = t.salt("default");
    std::string why;
    CHECK_OK(t.slots.retune("default", tune(1, 3, 2.0f), t.writer(), &why));
    CHECK(t.salt("default") != first);
    CHECK_OK(t.slots.retune("default", tune(2, 3, 1.0f), t.writer(), &why));
    CHECK(t.salt("default") != first);
    CHECK_EQ(t.card[0 * 32 + 1 * 8 + 0], 0.0f);        /* layer 1 now outside the range */
    CHECK_OK(t.slots.retune("default", tune(1, 3, 1.0f), t.writer(), &why));
    CHECK_EQ(t.salt("default"), first);                /* the same bytes find their cache */
    CHECK_OK(t.put("same", small_vector(0)));
    CHECK_EQ(t.salt("same"), first);
}

TEST(a_bad_change_leaves_the_slot_as_it_was) {
    Table t(1);
    CHECK_OK(t.put("default", small_vector(0)));
    const std::vector<float> before = t.card;
    const uint64_t salt = t.salt("default");
    const int writes = t.writes;
    std::string why;
    CHECK_EQ(t.slots.retune("default", tune(3, 1, 1.0f), t.writer(), &why), (int) RAD_E_INVAL);
    CHECK_EQ(t.slots.retune("default", tune(1, 3, 99.0f), t.writer(), &why), (int) RAD_E_INVAL);
    CHECK_EQ(t.slots.retune("none", tune(1, 3, 1.0f), t.writer(), &why), (int) RAD_E_NOTFOUND);
    CHECK_EQ(t.put("true", small_vector(1)), (int) RAD_E_INVAL);
    rad::ControlVector wide = small_vector(1);
    wide.n_embd = 16;
    CHECK_EQ(t.put("default", wide), (int) RAD_E_INVAL);
    CHECK_EQ(t.writes, writes);
    /* A writer that declines (a parked or stopping engine) wrote nothing. */
    t.answer = RAD_E_STATE;
    CHECK_EQ(t.put("default", small_vector(1)), (int) RAD_E_STATE);
    CHECK_EQ(t.salt("default"), salt);
    CHECK(t.card == before);
    CHECK_OK(t.slots.remove("default", &why));
    CHECK_EQ(t.put("new", small_vector(1)), (int) RAD_E_STATE);
    CHECK(!t.slots.has("new"));                        /* and took no slot */
    CHECK_EQ(t.slots.remove("default", &why), (int) RAD_E_NOTFOUND);
}

TEST(the_default_goes_on_only_over_a_ready_slot_and_keeps_it) {
    Table t(2);
    std::atomic<bool> on{false};
    std::string why;
    CHECK_EQ(t.slots.enable_default(&on, &why), (int) RAD_E_STATE);     /* empty */
    CHECK_OK(t.put("b", small_vector(1)));
    CHECK_EQ(t.slots.enable_default(&on, &why), (int) RAD_E_STATE);
    int during = RAD_OK;
    CHECK_OK(t.slots.install("default", small_vector(0),
                             [&](int, const std::vector<float>&, std::string*) {
                                 std::string e;
                                 during = t.slots.enable_default(&on, &e);
                                 return (int) RAD_OK;
                             }, &why));
    CHECK_EQ(during, (int) RAD_E_STATE);                                /* being written */
    CHECK(!on);
    CHECK_OK(t.slots.enable_default(&on, &why));
    CHECK(on);
    CHECK_EQ(t.slots.remove("default", &why, &on), (int) RAD_E_STATE);
    CHECK(t.slots.has("default"));
    CHECK_OK(t.slots.remove("b", &why, &on));
    /* A failed write leaves the default on; it cannot be turned on again, nor the slot deleted,
     * until the default is off. */
    t.answer = RAD_E_DEVICE;
    CHECK_EQ(t.put("default", small_vector(2)), (int) RAD_E_DEVICE);
    CHECK(on);
    CHECK_EQ(t.slots.remove("default", &why, &on), (int) RAD_E_STATE);
    on = false;
    CHECK_EQ(t.slots.enable_default(&on, &why), (int) RAD_E_STATE);
    CHECK(!on);
    CHECK_OK(t.slots.remove("default", &why, &on));
}

TEST(a_failed_copy_leaves_the_slot_unusable_until_uploaded_again) {
    Table t(1);
    CHECK_OK(t.put("default", small_vector(0)));
    t.answer = RAD_E_DEVICE;
    CHECK_EQ(t.put("default", small_vector(1)), (int) RAD_E_DEVICE);
    Slots::Lease l;
    std::string why;
    CHECK_EQ(t.slots.acquire("default", &l, &why, kNoWait), (int) RAD_E_STATE);
    CHECK(why.find("failed") != std::string::npos);
    CHECK(t.slots.json().find("\"failed\"") != std::string::npos);
    /* Not the parameters of the version the failed write replaced. */
    CHECK(t.slots.json().find("\"first\"") == std::string::npos);
    CHECK(t.slots.json().find("\"strength\"") == std::string::npos);
    t.answer = RAD_OK;
    CHECK_EQ(t.slots.retune("default", tune(1, 3, 2.0f), t.writer(), &why), (int) RAD_E_STATE);
    CHECK_OK(t.put("default", small_vector(1)));
    CHECK_OK(t.slots.acquire("default", &l, &why, kNoWait));
    l.hold.reset();
    t.answer = RAD_E_DEVICE;
    CHECK_EQ(t.put("default", small_vector(2)), (int) RAD_E_DEVICE);
    CHECK_OK(t.slots.remove("default", &why));         /* or deleted */
}

/* A request naming a slot being written waits for it, bounded, and then sees the new version
 * whole. Closing the table wakes it. */
TEST(a_request_waits_for_a_slot_being_written) {
    Table t(2);
    CHECK_OK(t.put("default", small_vector(0)));
    CHECK_OK(t.put("idle", small_vector(2)));
    const uint64_t old = t.salt("default");
    for (const bool existing : { true, false }) {
        const std::string name = existing ? "default" : "fresh";
        if (!existing) { std::string why; CHECK_OK(t.slots.remove("idle", &why)); }
        std::atomic<bool> writing{false}, release{false};
        std::thread admin([&] {
            std::string why;
            CHECK_OK(t.slots.install(name, small_vector(1), [&](int, const std::vector<float>&,
                                                                 std::string*) {
                writing = true;
                while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return (int) RAD_OK;
            }, &why));
        });
        while (!writing) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        Slots::Lease l;
        std::string why;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK_EQ(t.slots.acquire(name, &l, &why, std::chrono::milliseconds(60)), (int) RAD_E_STATE);
        CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(60));
        std::atomic<int> got{1};
        Slots::Lease waited;
        std::thread request([&] {
            std::string w;
            got = t.slots.acquire(name, &waited, &w, std::chrono::milliseconds(20000));
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK_EQ(got.load(), 1);
        release = true;
        admin.join();
        request.join();
        CHECK_EQ(got.load(), (int) RAD_OK);
        if (existing) CHECK(waited.salt != old);
    }
}

TEST(a_closed_table_refuses_and_a_claim_may_outlive_the_table) {
    Slots::Lease kept;
    {
        Table t(1);
        CHECK_OK(t.put("default", small_vector(0)));
        std::string why;
        CHECK_OK(t.slots.acquire("default", &kept, &why));
        t.slots.close();
        Slots::Lease l;
        CHECK_EQ(t.slots.acquire("default", &l, &why), (int) RAD_E_STATE);
        CHECK_EQ(t.put("default", small_vector(1)), (int) RAD_E_STATE);
        CHECK_EQ(t.slots.remove("default", &why), (int) RAD_E_STATE);
    }
    kept.hold.reset();                                 /* releases into live memory */
}

/* Claims racing installs: a claim's salt is always that of the bytes on the card, for as long as
 * it is held. */
TEST(no_claim_ever_sees_a_slot_change_under_it) {
    Table t(1);
    const rad::ControlVector v[2] = { small_vector(0), small_vector(1) };
    CHECK_OK(t.put("default", v[0]));
    const uint64_t s0 = t.salt("default");
    CHECK_OK(t.put("default", v[1]));
    const uint64_t s1 = t.salt("default");
    std::atomic<bool> stop{false};
    std::atomic<int> torn{0}, claims{0}, installs{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i)
        readers.emplace_back([&] {
            while (!stop) {
                Slots::Lease l;
                std::string why;
                if (t.slots.acquire("default", &l, &why, std::chrono::milliseconds(1000)) != RAD_OK)
                    continue;
                ++claims;
                /* Basis vector 0 or 1 in layer 1 says which version the card holds. */
                for (int k = 0; k < 50; ++k) {
                    const uint64_t want = t.card[8] != 0.0f ? s0 : s1;
                    if (want != l.salt) ++torn;
                }
                l.hold.reset();
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        });
    for (int i = 0; i < 400000 && (installs < 100 || claims < 100) ; ++i) {
        if (t.put("default", v[i & 1]) == RAD_OK) ++installs;
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    stop = true;
    for (std::thread& r : readers) r.join();
    CHECK_EQ(torn.load(), 0);
    CHECK(installs.load() > 0);
    CHECK(claims.load() > 0);
}

/* ------------------------------------------------------------------ the kernel check */
TEST(slots_need_every_hc_project_row_to_take_an_offset) {
    RadKernelInfo with{}, without{};
    with.name = "new_hc_project";
    with.capabilities = RAD_KERNEL_CAP_CVEC_ROW_OFFSET;
    without.name = "old_hc_project";
    without.capabilities = RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT;
    rad::KernelRow good{ &with, "libnew", 0, 0 }, old{ &without, "libold", 0, 0 };
    rad::Program p;
    p.ops.emplace_back();
    rad::OpInfo other;
    other.op = "hc_write";
    other.bands.emplace_back();
    other.bands[0].dom[RAD_DOMAIN_DEVICE].row = &old;
    p.ops.push_back(other);
    rad::OpInfo op;
    op.op = "hc_project";
    op.bands.resize(2);
    for (rad::Band& b : op.bands) {
        b.dom[RAD_DOMAIN_DEVICE].row = &good;
        b.dom[RAD_DOMAIN_HOST].row = &good;
    }
    p.ops.push_back(op);
    p.ops.push_back(op);
    std::string why;
    CHECK_OK(rad::control_vector_check_kernels(p, &why));
    for (size_t o : { (size_t) 2, (size_t) 3 })
        for (int band = 0; band < 2; ++band)
            for (int dom = 0; dom < RAD_N_DOMAINS; ++dom) {
                rad::Program q = p;
                q.ops[o].bands[(size_t) band].dom[dom].row = &old;
                why.clear();
                CHECK_EQ(rad::control_vector_check_kernels(q, &why), (int) RAD_E_UNSUPPORTED);
                CHECK(why.find("old_hc_project") != std::string::npos);
                CHECK(why.find("libold") != std::string::npos);
            }
    /* RAD_KERNEL_CAP_CVEC_ADD is checked independently so project-only setups do not require it. */
    why.clear();
    CHECK_EQ(rad::control_vector_check_kernels(p, &why, RAD_KERNEL_CAP_CVEC_ADD),
             (int) RAD_E_UNSUPPORTED);
    CHECK(why.find("additive") != std::string::npos);
    with.capabilities |= RAD_KERNEL_CAP_CVEC_ADD;
    CHECK_OK(rad::control_vector_check_kernels(p, &why, RAD_KERNEL_CAP_CVEC_ADD));
}

TEST(additive_mode_folds_linearly_supports_negative_strength_and_isolates_salts) {
    /* Package JSON with mode "add" and negative scale loads cleanly. */
    const Loaded add_neg = load(make_vector(8, 3), 8, 4, "add-neg.gguf",
                                R"({"mode":"add","layer_range":[1,3],"scale":-1.5})");
    CHECK_OK(add_neg.rc);
    CHECK(add_neg.cv.mode == rad::CvecMode::Add);
    CHECK_NEAR(add_neg.cv.user_scale, -1.5, 1e-6);

    /* Base scales stay positive even when seeded from a negative additive startup vector, so
     * project-mode slots folded against the same table never see a negative base scale. */
    const std::vector<float> base = rad::control_vector_base_scales(add_neg.cv);
    for (int64_t l = 1; l < 4; ++l) CHECK(base[(size_t) l] > 0.0f);

    std::vector<float> rows;
    std::string why;
    CHECK_OK(rad::control_vector_fold(add_neg.cv, &rows, &why, &base));
    /* Layer 1..3 folded against |scales[l]| must be -dir[l] (scale * (-dir) = -|scale| * dir). */
    for (int64_t l = 1; l <= 3; ++l)
        for (int64_t i = 0; i < 8; ++i)
            CHECK_NEAR(rows[(size_t) (l * 8 + i)], -add_neg.cv.dir[(size_t) (l * 8 + i)], 1e-6);

    /* A project vector folded against those same base scales succeeds cleanly. */
    rad::ControlVector proj = small_vector(1);
    CHECK_OK(rad::control_vector_fold(proj, &rows, &why, &base));

    /* Single-vector salt differs between project and add even for identical directions & scale. */
    rad::ControlVector as_add = small_vector(0);
    as_add.mode = rad::CvecMode::Add;
    CHECK(rad::control_vector_salt(as_add) != rad::control_vector_salt(small_vector(0)));
    CHECK_EQ(rad::control_vector_salt(small_vector(0)), GOLDEN_SALT);

    /* Slot table: mode propagates through acquire, info, json, retune, and salts stay distinct. */
    Table t(3);
    CHECK_OK(t.put("proj", small_vector(0)));
    CHECK_OK(t.put("add", as_add));
    Slots::Lease lp, la;
    CHECK_OK(t.slots.acquire("proj", &lp, &why));
    CHECK_OK(t.slots.acquire("add", &la, &why));
    CHECK(lp.mode == rad::CvecMode::Project);
    CHECK(la.mode == rad::CvecMode::Add);
    CHECK(lp.salt != la.salt);
    lp.hold.reset();
    la.hold.reset();

    int first = 0, last = 0;
    float strength = 0.0f;
    std::string src;
    rad::CvecMode mode = rad::CvecMode::Project;
    CHECK(t.slots.info("add", &first, &last, &strength, &src, &mode));
    CHECK(mode == rad::CvecMode::Add);
    CHECK(t.slots.json().find("\"mode\":\"add\"") != std::string::npos);

    /* Retuning an additive slot to negative strength works; switching it to project while negative
     * is refused, and switching with a positive strength succeeds. */
    rad::CvecTune neg;
    neg.strength = -2.0f;
    CHECK_OK(t.slots.retune("add", neg, t.writer(), &why));
    rad::CvecTune to_proj;
    to_proj.mode = rad::CvecMode::Project;
    CHECK_EQ(t.slots.retune("add", to_proj, t.writer(), &why), (int) RAD_E_INVAL);
    to_proj.strength = 1.5f;
    CHECK_OK(t.slots.retune("add", to_proj, t.writer(), &why));

    /* When kernels lack RAD_KERNEL_CAP_CVEC_ADD, slots refuse additive install/retune while
     * continuing to serve project vectors. */
    t.slots.set_allow_add(false);
    CHECK_EQ(t.put("blocked", as_add), (int) RAD_E_UNSUPPORTED);
    rad::CvecTune to_add;
    to_add.mode = rad::CvecMode::Add;
    CHECK_EQ(t.slots.retune("proj", to_add, t.writer(), &why), (int) RAD_E_UNSUPPORTED);
    CHECK_OK(t.put("ok_proj", small_vector(2)));
}

TEST(combine_salt_is_nonzero_distinct_and_order_sensitive) {
    const uint64_t a = 0x1111222233334445ull;
    const uint64_t b = 0x9999888877776667ull;
    CHECK_EQ(rad::control_vector_combine_salt(a, 0), a);
    const uint64_t ab = rad::control_vector_combine_salt(a, b);
    const uint64_t ba = rad::control_vector_combine_salt(b, a);
    const uint64_t aa = rad::control_vector_combine_salt(a, a);
    CHECK(ab != 0);
    CHECK(ba != 0);
    CHECK(aa != 0);
    CHECK(ab != a && ab != b);
    CHECK(ba != a && ba != b);
    CHECK(ab != ba);
    CHECK(aa != a && aa != ab);
    CHECK_EQ(ab, rad::control_vector_combine_salt(a, b));
}

TEST(per_stream_hc_vectors_load_fold_and_coexist_with_broadcast_slots) {
    /* Verify native per-stream [hc * D] GGUFs for hc=4 and hc=8 (with stream 2 zeroed to simulate
     * an orthogonal stream), backward-compatible [D] broadcast GGUFs, mixed-slot CvecSlots, and
     * per-stream CAST [hc * D, E] packages (zero ABI break via cast_flags bits 14..15). */
    const int64_t D = 8, L = 4;

    for (const int64_t hc : { (int64_t) 4, (int64_t) 8 }) {
        GgufWriter w_ps;
        w_ps.strs.push_back({ "general.architecture", "controlvector" });
        w_ps.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
        w_ps.ints.push_back({ "controlvector.layer_count", (int32_t) (L - 1) });
        for (int l = 1; l < L; ++l) {
            std::vector<float> d((size_t) (hc * D), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                if (s == 2) continue;  /* stream 2 intentionally zero (orthogonal stream untouched) */
                /* Distinct axis per stream: stream s has magnitude (1.0 if s!=1 else 0.5). */
                d[(size_t) (s * D + (s % D))] = (s == 1) ? 0.5f : 1.0f;
            }
            w_ps.tensors.push_back({ "direction." + std::to_string(l), std::move(d), 0 });
        }

        /* Refused when model has hc=1. */
        const Loaded bad_hc1 = load(w_ps, D, L, "ps-bad-hc1-" + std::to_string(hc) + ".gguf",
                                    R"({"mode":"add","layer_range":[1,3],"scale":2.0})", 1);
        CHECK_EQ(bad_hc1.rc, (int) RAD_E_INVAL);

        /* Add mode loads cleanly at hc, preserves exact per-stream amplitudes & zero stream 2. */
        const Loaded ps_add = load(w_ps, D, L, "ps-add-" + std::to_string(hc) + ".gguf",
                                   R"({"mode":"add","layer_range":[1,3],"scale":2.0})", hc);
        CHECK_OK(ps_add.rc);
        CHECK_EQ(ps_add.cv.dir_streams, hc);
        CHECK_EQ(ps_add.cv.dir_width(), hc * D);
        CHECK_NEAR(ps_add.cv.scales[1], 2.0f, 1e-6);
        /* Effective additive delta = scales[l] * dir[l, s, i] == scale * raw[s, i]. */
        CHECK_NEAR(ps_add.cv.scales[1] * ps_add.cv.dir[(size_t) (1 * hc * D + 0 * D + 0)], 2.0f, 1e-6);
        CHECK_NEAR(ps_add.cv.scales[1] * ps_add.cv.dir[(size_t) (1 * hc * D + 1 * D + 1)], 1.0f, 1e-6);
        for (int64_t i = 0; i < D; ++i)
            CHECK_NEAR(ps_add.cv.dir[(size_t) (1 * hc * D + 2 * D + i)], 0.0f, 1e-6);
        CHECK_NEAR(ps_add.cv.scales[1] * ps_add.cv.dir[(size_t) (1 * hc * D + 3 * D + 3)], 2.0f, 1e-6);

        /* Project mode normalizes per-stream so scale * (h_s . d_s) * d_s = scale * norm_s * (h_s . u_s) * u_s. */
        const Loaded ps_proj = load(w_ps, D, L, "ps-proj-" + std::to_string(hc) + ".gguf",
                                    R"({"mode":"project","layer_range":[1,3],"scale":1.5})", hc);
        CHECK_OK(ps_proj.rc);
        CHECK_EQ(ps_proj.cv.dir_streams, hc);
        /* Stream 0 (norm 1.0) => d_0^2 * scale_l == 1.5; stream 1 (norm 0.5) => d_1^2 * scale_l == 0.75; stream 2 == 0. */
        const float d0 = ps_proj.cv.dir[(size_t) (1 * hc * D + 0 * D + 0)];
        const float d1 = ps_proj.cv.dir[(size_t) (1 * hc * D + 1 * D + 1)];
        const float d2 = ps_proj.cv.dir[(size_t) (1 * hc * D + 2 * D + 2)];
        CHECK_NEAR(ps_proj.cv.scales[1] * d0 * d0, 1.5f, 1e-5);
        CHECK_NEAR(ps_proj.cv.scales[1] * d1 * d1, 0.75f, 1e-5);
        CHECK_NEAR(d2, 0.0f, 1e-6);

        /* RadControlVector view sets bit 14 (dir_per_stream) while keeping bit 0 (CAST) clear. */
        float dummy = 0.0f;
        const RadControlVector view = rad::control_vector_view(ps_add.cv, &dummy, nullptr);
        CHECK_EQ(view.cast_flags & 1u, 0u);
        CHECK_EQ((view.cast_flags >> 14) & 1u, 1u);
        CHECK_EQ((view.cast_flags >> 15) & 1u, 0u);
    }

    /* Mixed widths in the same GGUF are refused cleanly. */
    {
        GgufWriter w_mix;
        w_mix.strs.push_back({ "general.architecture", "controlvector" });
        w_mix.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
        w_mix.tensors.push_back({ "direction.1", std::vector<float>((size_t) D, 1.0f), 0 });
        w_mix.tensors.push_back({ "direction.2", std::vector<float>((size_t) (4 * D), 1.0f), 0 });
        const Loaded res = load(w_mix, D, L, "ps-mixed-bad.gguf",
                                R"({"mode":"add","layer_range":[1,2],"scale":1.0})", 4);
        CHECK_EQ(res.rc, (int) RAD_E_INVAL);
    }

    /* CvecSlots with n_hc=4 hosts BOTH a legacy [D] broadcast vector (replicated to all 4 streams)
     * AND a native [4*D] per-stream vector side-by-side in separate slots! */
    {
        const int64_t hc = 4;
        std::vector<float> base((size_t) L, 1.0f);
        base[0] = 0.0f;
        rad::CvecSlots slots(4, "qwen4exp", D, L, base, true, hc);
        CHECK_EQ(slots.n_hc(), hc);
        CHECK_EQ(slots.block_elems(), L * hc * D);

        std::vector<float> card((size_t) (4 * slots.block_elems()), 0.0f);
        auto writer = [&](int slot, const std::vector<float>& rows, std::string*) -> int {
            CHECK_EQ((int64_t) rows.size(), slots.block_elems());
            std::copy(rows.begin(), rows.end(), card.begin() + (std::ptrdiff_t) (slot * slots.block_elems()));
            return RAD_OK;
        };

        /* Slot 0: legacy [D] broadcast vector. */
        const Loaded bcast = load(make_vector(D, L - 1), D, L, "slot-bcast.gguf",
                                  R"({"mode":"add","layer_range":[1,3],"scale":1.0})", hc);
        CHECK_OK(bcast.rc);
        CHECK_EQ(bcast.cv.dir_streams, 1);
        std::string why;
        CHECK_OK(slots.install("legacy", bcast.cv, writer, &why));
        /* Every stream s=0..3 in slot 0 must carry the exact same [D] vector. */
        for (int64_t s = 1; s < hc; ++s)
            for (int64_t i = 0; i < D; ++i)
                CHECK_NEAR(card[(size_t) (1 * hc * D + s * D + i)],
                           card[(size_t) (1 * hc * D + 0 * D + i)], 1e-6);

        /* Slot 1: native [4*D] per-stream vector (stream 2 zeroed). */
        GgufWriter w_ps;
        w_ps.strs.push_back({ "general.architecture", "controlvector" });
        w_ps.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
        for (int l = 1; l < L; ++l) {
            std::vector<float> d((size_t) (hc * D), 0.0f);
            d[(size_t) (0 * D + 0)] =  1.0f;
            d[(size_t) (1 * D + 0)] = -2.0f;
            /* stream 2 = 0 */
            d[(size_t) (3 * D + 0)] =  3.0f;
            w_ps.tensors.push_back({ "direction." + std::to_string(l), std::move(d), 0 });
        }
        const Loaded ps = load(w_ps, D, L, "slot-ps.gguf",
                               R"({"mode":"add","layer_range":[1,3],"scale":1.0})", hc);
        CHECK_OK(ps.rc);
        CHECK_EQ(ps.cv.dir_streams, hc);
        CHECK_OK(slots.install("perstream", ps.cv, writer, &why));
        const int64_t off1 = slots.block_elems() + 1 * hc * D;
        CHECK_NEAR(card[(size_t) (off1 + 0 * D + 0)],  1.0f, 1e-6);
        CHECK_NEAR(card[(size_t) (off1 + 1 * D + 0)], -2.0f, 1e-6);
        CHECK_NEAR(card[(size_t) (off1 + 2 * D + 0)],  0.0f, 1e-6);
        CHECK_NEAR(card[(size_t) (off1 + 3 * D + 0)],  3.0f, 1e-6);
    }

    /* Native per-stream CAST package: direction.<l> [hc * D, E] loads for hc=4, sets cast_flags bit 15,
     * preserves top2_min_score & soft_margin bits, and is refused at hc=1. */
    {
        const int64_t hc = 4, R = 2, E = 2;
        GgufWriter w_cast;
        w_cast.strs.push_back({ "general.architecture", "controlvector" });
        w_cast.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
        w_cast.tensors.push_back({ "router.mu", std::vector<float>((size_t) D, 0.0f), 0 });
        w_cast.tensors.push_back({ "router.w",  std::vector<float>((size_t) (R * D), 0.25f), R });
        for (int l = 1; l < L; ++l) {
            std::vector<float> d((size_t) (E * hc * D), 0.0f);
            /* Expert 0: distinct values per stream (stream 2 == 0). */
            d[(size_t) ((0 * hc + 0) * D + 0)] =  1.0f;
            d[(size_t) ((0 * hc + 1) * D + 0)] =  2.0f;
            d[(size_t) ((0 * hc + 3) * D + 0)] = -4.0f;
            /* Expert 1: distinct values on channel 1. */
            d[(size_t) ((1 * hc + 0) * D + 1)] =  0.5f;
            d[(size_t) ((1 * hc + 3) * D + 1)] =  1.5f;
            w_cast.tensors.push_back({ "direction." + std::to_string(l), std::move(d), E });
        }
        const char* kCastJson = R"({
            "mode": "cast", "scale": 2.0, "layer_range": [1, 3],
            "cast": {
                "router_layer": 1, "n_routes": 2, "n_experts": 2,
                "router_bias": [0.0, 0.0],
                "route_map": [[0, 0, 0], [1, 1, 1]],
                "route_names": ["r0", "r1"], "expert_names": ["e0", "e1"],
                "soft_margin": 0.45, "top2_min_score": 0.35
            }
        })";
        const Loaded bad1 = load(w_cast, D, L, "cast-ps-hc1.gguf", kCastJson, 1);
        CHECK_EQ(bad1.rc, (int) RAD_E_INVAL);

        const Loaded ok4 = load(w_cast, D, L, "cast-ps-hc4.gguf", kCastJson, hc);
        REQUIRE_OK(ok4.rc);
        CHECK(ok4.cv.has_cast());
        CHECK_EQ(ok4.cv.cast_dir_streams, hc);
        CHECK_EQ(ok4.cv.cast_dir_width(), hc * D);
        CHECK_NEAR(ok4.cv.cast_dir_data[(size_t) ((1 * E + 0) * hc * D + 0 * D + 0)],  2.0f, 1e-6);
        CHECK_NEAR(ok4.cv.cast_dir_data[(size_t) ((1 * E + 0) * hc * D + 1 * D + 0)],  4.0f, 1e-6);
        CHECK_NEAR(ok4.cv.cast_dir_data[(size_t) ((1 * E + 0) * hc * D + 2 * D + 0)],  0.0f, 1e-6);
        CHECK_NEAR(ok4.cv.cast_dir_data[(size_t) ((1 * E + 0) * hc * D + 3 * D + 0)], -8.0f, 1e-6);

        rad::CastDevice dev{};
        float dummy = 0.0f;
        dev.base = &dummy;
        const RadControlVector view = rad::control_vector_view(ok4.cv, &dummy, &dev);
        CHECK_EQ(view.cast_flags & 1u, 1u);
        CHECK_EQ((view.cast_flags >> 1) & 0x1FFFu, 350u);
        CHECK_EQ((view.cast_flags >> 14) & 1u, 0u);
        CHECK_EQ((view.cast_flags >> 15) & 1u, 1u);
        CHECK_EQ(view.cast_flags >> 16, 450u);
    }
}

TEST(cast_v3_plus_geom_ood_and_pid_loader_and_commit) {
    /* Verify CAST v3+ GGUF+JSON loading for all 3 upgrades with ZERO ABI break:
     *   1. Per-expert steering geometry (`additive` | `norm_preserving` | `clamped_norm_preserving`)
     *      + scalar/per-expert/per-layer-per-stream `target_proj.<l>` packed in `cast_rmap` tail.
     *   2. Rank-R `router.ood_basis` + `ood_max_dist` packed into `cast_router_data` + `cast_flags[29..31]`.
     *   3. Commit-only Leaky-PID multi-gate (`gate.w`, `gate.b`, `gate.dir.<l>`, `token_gates` K<=4)
     *      + exact `cast_pid_commit_rows` dynamics and speculative rollback equivalence. */
    const int64_t D = 8, L = 4, hc = 4, R = 2, E = 3, K = 2, ood_r = 3;

    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t) D, 0.0f), 0 });
    w.tensors.push_back({ "router.w",  std::vector<float>((size_t) (R * D), 0.25f), R });

    /* Orthonormal OOD basis [D, 3] (axes 0, 1, 2); loader pads to bucket rank 4 (code 1). */
    std::vector<float> ood_basis((size_t) (ood_r * D), 0.0f);
    for (int k = 0; k < ood_r; ++k) ood_basis[(size_t) (k * D + k)] = 1.0f;
    w.tensors.push_back({ "router.ood_basis", ood_basis, ood_r });

    /* Gate weights [D, K] and biases [K]. */
    std::vector<float> gw((size_t) (K * D), 0.0f);
    gw[(size_t) (0 * D + 0)] = 1.0f;
    gw[(size_t) (1 * D + 1)] = 1.0f;
    w.tensors.push_back({ "gate.w", gw, K });
    w.tensors.push_back({ "gate.b", std::vector<float>{ 0.1f, -0.2f }, 0 });

    for (int l = 1; l < L; ++l) {
        std::vector<float> d((size_t) (E * hc * D), 0.0f);
        for (int e = 0; e < E; ++e)
            for (int s = 0; s < hc; ++s)
                d[(size_t) ((e * hc + s) * D + (e % D))] = 0.5f * (float) (s + 1);
        w.tensors.push_back({ "direction." + std::to_string(l), std::move(d), E });

        /* Per-layer x per-stream target_proj [hc, E] for layer 2. */
        if (l == 2) {
            std::vector<float> tp((size_t) (E * hc), 0.0f);
            for (int e = 0; e < E; ++e)
                for (int s = 0; s < hc; ++s)
                    tp[(size_t) (e * hc + s)] = 1.0f + 0.25f * (float) s + 0.1f * (float) e;
            w.tensors.push_back({ "target_proj.2", std::move(tp), E });
        }

        /* Dedicated gate directions [hc * D, K] (auto-appended as virtual experts E..E+K-1). */
        std::vector<float> gd((size_t) (K * hc * D), 0.0f);
        for (int k = 0; k < K; ++k)
            for (int s = 0; s < hc; ++s)
                gd[(size_t) ((k * hc + s) * D + (4 + k))] = 0.25f;
        w.tensors.push_back({ "gate.dir." + std::to_string(l), std::move(gd), K });
    }

    const char* kV3Json = R"({
        "mode": "cast", "scale": 2.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 3,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 1, 2], [2, 1, 0]],
            "route_names": ["r0", "r1"],
            "expert_names": ["e_add", "e_np", "e_clamp"],
            "soft_margin": 0.45, "top2_min_score": 0.35,
            "expert_inject_mode": ["additive", "norm_preserving", "clamped_norm_preserving"],
            "target_proj": [0.0, 0.0, 0.75],
            "ood_max_dist": 0.42,
            "post_tool_token": 151658,
            "token_gates": [
                { "kp": 0.5, "ki": 0.25, "kd": 0.1, "gamma": 0.8, "i_max": 2.0, "u_max": 1.5,
                  "threshold": 0.2, "phase_mask": 12, "expert_idx": "e_np", "inject_mode": "norm_preserving" },
                { "kp": 0.3, "ki": 0.4, "kd": 0.2, "gamma": 0.5, "i_max": 3.0, "u_max": 2.0,
                  "threshold": 0.1, "phase_mask": 144, "inject_mode": "clamped_norm_preserving", "target_proj": 0.9 }
            ]
        }
    })";

    const Loaded res = load(w, D, L, "cast-v3-plus.gguf", kV3Json, hc);
    REQUIRE_OK(res.rc);
    CHECK(res.cv.has_cast());
    CHECK(res.cv.cast_has_steer_geom);
    CHECK(res.cv.has_cast_ood());
    CHECK(res.cv.has_cast_gates());
    CHECK_EQ(res.cv.cast_n_experts, E + K); /* E base + K appended gate.dir experts */
    CHECK_EQ(res.cv.cast_ood_raw_rank, ood_r);
    CHECK_EQ(res.cv.cast_ood_rank, 4);      /* padded bucket for R=3 */
    CHECK_NEAR(res.cv.cast_ood_max_dist, 0.42f, 1e-6);
    CHECK_EQ(res.cv.cast_post_tool_token, 151658);

    /* Check per-expert inject_mode + per-layer-per-stream target_proj overrides. */
    CHECK_EQ(res.cv.cast_expert_inject_mode[0], rad::kCastInjectAdditive);
    CHECK_EQ(res.cv.cast_expert_inject_mode[1], rad::kCastInjectNormPreserving);
    CHECK_EQ(res.cv.cast_expert_inject_mode[2], rad::kCastInjectClampedNormPreserving);
    /* Layer 1 keeps JSON target_proj=0.75 for expert 2 across all 4 streams; layer 2 uses tensor override. */
    const int64_t Et = E + K;
    CHECK_NEAR(res.cv.cast_target_proj[(size_t) ((1 * Et + 2) * hc + 3)], 0.75f, 1e-6);
    CHECK_NEAR(res.cv.cast_target_proj[(size_t) ((2 * Et + 2) * hc + 0)], 1.20f, 1e-6);
    CHECK_NEAR(res.cv.cast_target_proj[(size_t) ((2 * Et + 2) * hc + 3)], 1.95f, 1e-6);

    /* Check OOD tail layout inside cast_router_data: [mu, W, bias, compat, tau_ood, U_ood_pad(4*D)]. */
    const size_t base_rtbl = (size_t) ((1 + R) * D + 2 * R);
    CHECK_EQ(res.cv.cast_router_data.size(), base_rtbl + 1 + (size_t) (4 * D));
    CHECK_NEAR(res.cv.cast_router_data[base_rtbl], 0.42f, 1e-6);
    CHECK_NEAR(res.cv.cast_router_data[base_rtbl + 1 + 2 * D + 2], 1.0f, 1e-6);
    /* Zero-padded row 3 must be all zeros. */
    for (int64_t j = 0; j < D; ++j)
        CHECK_NEAR(res.cv.cast_router_data[base_rtbl + 1 + 3 * D + (size_t) j], 0.0f, 1e-6);

    /* Check gate configs (gate 0 mapped by name "e_np" -> 1; gate 1 auto-mapped to virtual expert E+1 = 4). */
    CHECK_EQ((int) res.cv.cast_gates.size(), K);
    CHECK_EQ(res.cv.cast_gates[0].expert_idx, 1);
    CHECK_NEAR(res.cv.cast_gates[0].bias, 0.1f, 1e-6);
    CHECK_EQ(res.cv.cast_gates[1].expert_idx, E + 1);
    CHECK_NEAR(res.cv.cast_gates[1].bias, -0.2f, 1e-6);
    CHECK_EQ(res.cv.cast_gates[1].inject_mode, rad::kCastInjectClampedNormPreserving);
    CHECK_NEAR(res.cv.cast_gates[1].target_proj, 0.9f, 1e-6);

    /* Zero ABI break: cast_flags packs all v3+ bits without colliding with existing fields. */
    rad::CastDevice dev{};
    float dummy = 0.0f;
    dev.base = &dummy;
    const RadControlVector view = rad::control_vector_view(res.cv, &dummy, &dev);
    CHECK_EQ(view.cast_flags & 1u, 1u);
    CHECK_EQ((view.cast_flags >> 1) & 0xFFFu, 350u);
    CHECK_EQ((view.cast_flags >> 13) & 1u, 1u);
    CHECK_EQ((view.cast_flags >> 15) & 1u, 1u);
    CHECK_EQ((view.cast_flags >> 16) & 0xFFFu, 450u);
    CHECK_EQ((view.cast_flags >> 28) & 1u, 1u);
    CHECK_EQ((view.cast_flags >> 29) & 7u, 1u);  /* bucket code 1 -> rank 4 */

    /* Commit-only Leaky-PID host recurrence exactness & speculative rejection invariance:
     * committing first 2 rows of a 4-row verify batch (2 rejections) MUST equal committing
     * those 2 rows one at a time, and must never touch rejected rows 2..3! */
    const int stride = rad::kCastMaxTokenGates;
    std::vector<float> st_spec((size_t) (8 * stride * 2), 0.0f);
    std::vector<float> st_step((size_t) (8 * stride * 2), 0.0f);
    /* 4 candidate rows (2 accepted, 2 rejected with extreme scores that would corrupt state if leaked). */
    const float qnan = std::nanf("");
    const float batch_scores[4 * 4] = {
        0.7f,  0.5f, qnan, qnan,   /* row 0 (accepted) */
        0.4f,  qnan, qnan, qnan,   /* row 1 (accepted; gate 1 ineligible -> NaN) */
        9.9f,  9.9f, qnan, qnan,   /* row 2 (REJECTED) */
        9.9f,  9.9f, qnan, qnan,   /* row 3 (REJECTED) */
    };
    rad::cast_pid_commit_rows(res.cv.cast_gates, stride, 3, 8, batch_scores, 2, st_spec.data());
    rad::cast_pid_commit_rows(res.cv.cast_gates, stride, 3, 8, batch_scores + 0 * stride, 1, st_step.data());
    rad::cast_pid_commit_rows(res.cv.cast_gates, stride, 3, 8, batch_scores + 1 * stride, 1, st_step.data());
    CHECK_EQ(std::memcmp(st_spec.data(), st_step.data(), st_spec.size() * sizeof(float)), 0);
    /* Verify exact numerical values for gate 0 (gamma=0.8, threshold=0.2, i_max=2.0):
     *   row 0: e0 = 0.7 - 0.2 = 0.5; I1 = 0.5
     *   row 1: e1 = 0.4 - 0.2 = 0.2; I2 = 0.8 * 0.5 + 0.2 = 0.6; e_prev = 0.2 */
    CHECK_NEAR(st_spec[(size_t) ((3 * stride + 0) * 2 + 0)], 0.6f, 1e-6);
    CHECK_NEAR(st_spec[(size_t) ((3 * stride + 0) * 2 + 1)], 0.2f, 1e-6);
    /* Gate 1 (gamma=0.5, threshold=0.1): row 0 e0 = 0.4 -> I1 = 0.4; row 1 NaN -> unchanged! */
    CHECK_NEAR(st_spec[(size_t) ((3 * stride + 1) * 2 + 0)], 0.4f, 1e-6);
    CHECK_NEAR(st_spec[(size_t) ((3 * stride + 1) * 2 + 1)], 0.4f, 1e-6);
}

TEST(conditional_projection_loader_slots_and_retune) {
    /* Verify conditional projection (mode="project" with condition_layer >= 1):
     *   - Default condition_w from direction.<condition_layer> (hc=1 and hc=4 stream-averaged),
     *   - Explicit condition.w and condition.mu GGUF tensors,
     *   - Refusals (mode=add, threshold out of [-1, 1], layer out of range),
     *   - CvecSlots install_cond / acquire / json / slot_cond_meta / retune_cond / distinct salts,
     *   - control_vector_view upper-32-bit cond_n_slots packing alongside CAST max_slots. */
    const int64_t D = 8, L = 6, hc = 4;

    /* 1) Default condition.w from per-stream direction.2 (averaged across 4 streams). */
    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    for (int l = 1; l < L; ++l) {
        std::vector<float> d((size_t)(hc * D), 0.0f);
        for (int s = 0; s < hc; ++s) {
            d[(size_t)(s * D + 0)] = 1.0f;
            d[(size_t)(s * D + 1)] = (s < 2) ? 1.0f : -1.0f; /* cancels in stream mean! */
        }
        w.tensors.push_back({ "direction." + std::to_string(l), std::move(d), 0 });
    }
    const char* kCondJson = R"({
        "mode": "project", "scale": 1.0, "layer_range": [2, 4],
        "condition_layer": 2, "condition_threshold": 0.15, "condition_invert": false
    })";
    const Loaded r1 = load(w, D, L, "cond-default-w.gguf", kCondJson, hc);
    REQUIRE_OK(r1.rc);
    CHECK(r1.cv.has_condition());
    CHECK_EQ(r1.cv.condition_layer, 2);
    CHECK_NEAR(r1.cv.condition_threshold, 0.15f, 1e-6);
    CHECK(!r1.cv.condition_invert);
    CHECK(!r1.cv.condition_has_mu);
    /* Mean of [1, +1] and [1, -1] is [1, 0, ...], unit-normalized => e0. */
    CHECK_NEAR(r1.cv.condition_w[0], 1.0f, 1e-6);
    CHECK_NEAR(r1.cv.condition_w[1], 0.0f, 1e-6);

    /* Unconditional version of the same GGUF must produce a DIFFERENT cache salt. */
    const Loaded r_uncond = load(w, D, L, "uncond.gguf",
                                 R"({"mode": "project", "scale": 1.0, "layer_range": [2, 4]})", hc);
    REQUIRE_OK(r_uncond.rc);
    CHECK(!r_uncond.cv.has_condition());
    CHECK(rad::control_vector_salt(r1.cv) != rad::control_vector_salt(r_uncond.cv));

    /* 2) Explicit condition.w and condition.mu tensors. */
    GgufWriter w2 = w;
    std::vector<float> cw((size_t) D, 0.0f);
    cw[3] = 3.0f; cw[4] = 4.0f;
    std::vector<float> cmu((size_t) D, 0.25f);
    w2.tensors.push_back({ "condition.w", cw, 0 });
    w2.tensors.push_back({ "condition.mu", cmu, 0 });
    const Loaded r2 = load(w2, D, L, "cond-explicit-w.gguf",
                           R"({"mode": "project", "scale": 1.0, "layer_range": [2, 4],
                               "condition_layer": 3, "condition_threshold": -0.25, "condition_invert": true})",
                           hc);
    REQUIRE_OK(r2.rc);
    CHECK(r2.cv.has_condition());
    CHECK(r2.cv.condition_custom_w);
    CHECK(r2.cv.condition_has_mu);
    CHECK_EQ(r2.cv.condition_layer, 3);
    CHECK_NEAR(r2.cv.condition_threshold, -0.25f, 1e-6);
    CHECK(r2.cv.condition_invert);
    CHECK_NEAR(r2.cv.condition_w[3], 0.6f, 1e-6);
    CHECK_NEAR(r2.cv.condition_w[4], 0.8f, 1e-6);
    CHECK_NEAR(r2.cv.condition_mu[0], 0.25f, 1e-6);

    /* 3) Validation refusals. */
    CHECK(load(w, D, L, "bad-mode.gguf",
               R"({"mode": "add", "scale": 1.0, "layer_range": [2, 4], "condition_layer": 2})", hc).rc < 0);
    CHECK(load(w, D, L, "bad-tau.gguf",
               R"({"mode": "project", "scale": 1.0, "layer_range": [2, 4], "condition_layer": 2, "condition_threshold": 1.5})", hc).rc < 0);
    CHECK(load(w, D, L, "bad-layer.gguf",
               R"({"mode": "project", "scale": 1.0, "layer_range": [2, 4], "condition_layer": 0})", hc).rc < 0);
    CHECK(load(w, D, L, "bad-layer-hi.gguf",
               R"({"mode": "project", "scale": 1.0, "layer_range": [2, 4], "condition_layer": 6})", hc).rc < 0);

    /* 4) CvecSlots install_cond / acquire / json / slot_cond_meta / retune_cond. */
    rad::CvecSlots slots(4, "qwen4exp", D, L, {}, true, hc);
    std::string err;
    std::vector<float> last_cond_rec;
    auto writer = [&](int, const std::vector<float>&, const std::vector<float>& crec, std::string*) {
        last_cond_rec = crec;
        return RAD_OK;
    };
    CHECK_OK(slots.install_cond("auto-refusal", r1.cv, writer, &err));
    CHECK_EQ((int64_t) last_cond_rec.size(), rad::cond_proj_slot_stride(D));
    int32_t packed_layer = 0;
    std::memcpy(&packed_layer, &last_cond_rec[0], 4);
    CHECK_EQ(packed_layer, 2);
    CHECK_NEAR(last_cond_rec[1], 0.15f, 1e-6);

    rad::CvecSlots::Lease lease;
    CHECK_OK(slots.acquire("auto-refusal", &lease, &err));
    CHECK_EQ(lease.slot, 0);
    CHECK_EQ(lease.condition_layer, 2);
    const uint64_t salt_cond = lease.salt;
    lease.hold.reset();

    std::string mname; int mlayer = -1; float mtau = 0.0f; bool minv = false;
    CHECK(slots.slot_cond_meta(0, &mname, &mlayer, &mtau, &minv));
    CHECK_EQ(mname, std::string("auto-refusal"));
    CHECK_EQ(mlayer, 2);
    CHECK_NEAR(mtau, 0.15f, 1e-6);
    CHECK(!minv);
    const std::string listing = slots.json();
    CHECK(listing.find("\"condition_layer\":2") != std::string::npos);

    /* Re-tune to unconditional (-1), then back to layer 3 inverted. */
    rad::CvecTune to_uncond;
    to_uncond.condition_layer = -1;
    CHECK_OK(slots.retune_cond("auto-refusal", to_uncond, writer, &err));
    std::memcpy(&packed_layer, &last_cond_rec[0], 4);
    CHECK_EQ(packed_layer, -1);
    CHECK_OK(slots.acquire("auto-refusal", &lease, &err));
    CHECK_EQ(lease.condition_layer, -1);
    CHECK(lease.salt != salt_cond);
    lease.hold.reset();

    rad::CvecTune to_inv;
    to_inv.condition_layer = 3;
    to_inv.condition_threshold = 0.25f;
    to_inv.condition_invert = true;
    CHECK_OK(slots.retune_cond("auto-refusal", to_inv, writer, &err));
    CHECK(slots.slot_cond_meta(0, &mname, &mlayer, &mtau, &minv));
    CHECK_EQ(mlayer, 3);
    CHECK_NEAR(mtau, 0.25f, 1e-6);
    CHECK(minv);

    /* 5) control_vector_view packs cond_n_slots into upper 32 bits of cast_max_slots cleanly. */
    rad::ControlVector cv_view_test = r1.cv;
    cv_view_test.cond_n_slots = 8;
    float dummy = 0.0f;
    const RadControlVector view = rad::control_vector_view(cv_view_test, &dummy, nullptr);
    CHECK_EQ((int64_t)((uint64_t) view.cast_max_slots >> 32), (int64_t) 8);
    CHECK_EQ(view.cast_max_slots & 0xFFFFFFFFll, (int64_t) 0);
}

TEST(cast_prefill_suffix_k_loader_validation_and_salt) {
    /* Verify zero-ABI-break CAST `prefill_suffix_k` JSON parsing, bounds validation [0, 4096],
     * default 0 salt invariance, and distinct KV-cache salt when > 0. */
    const int64_t D = 8, L = 4, R = 2, E = 2;
    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t) D, 0.0f), 0 });
    w.tensors.push_back({ "router.w",  std::vector<float>((size_t) (R * D), 0.25f), R });
    for (int l = 1; l < L; ++l)
        w.tensors.push_back({ "direction." + std::to_string(l), std::vector<float>((size_t) (E * D), 0.5f), E });

    const char* kJsonDefault = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "route_names": ["r0", "r1"], "expert_names": ["e0", "e1"]
        }
    })";
    const char* kJsonZero = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "route_names": ["r0", "r1"], "expert_names": ["e0", "e1"],
            "prefill_suffix_k": 0
        }
    })";
    const char* kJson32 = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "route_names": ["r0", "r1"], "expert_names": ["e0", "e1"],
            "prefill_suffix_k": 32
        }
    })";
    const char* kJsonBadNeg = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "prefill_suffix_k": -1
        }
    })";
    const char* kJsonBadHi = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "prefill_suffix_k": 8192
        }
    })";

    const Loaded def_l = load(w, D, L, "cast-psk-def.gguf", kJsonDefault, 1);
    const Loaded z_l   = load(w, D, L, "cast-psk-zero.gguf", kJsonZero, 1);
    const Loaded k32_l = load(w, D, L, "cast-psk-32.gguf", kJson32, 1);
    REQUIRE_OK(def_l.rc);
    REQUIRE_OK(z_l.rc);
    REQUIRE_OK(k32_l.rc);
    CHECK_EQ(def_l.cv.cast_prefill_suffix_k, 0);
    CHECK_EQ(z_l.cv.cast_prefill_suffix_k, 0);
    CHECK_EQ(k32_l.cv.cast_prefill_suffix_k, 32);
    CHECK_EQ(def_l.cv.cast_salt, z_l.cv.cast_salt);
    CHECK(k32_l.cv.cast_salt != def_l.cv.cast_salt);

    CHECK_EQ(load(w, D, L, "cast-psk-neg.gguf", kJsonBadNeg, 1).rc, (int) RAD_E_INVAL);
    CHECK_EQ(load(w, D, L, "cast-psk-hi.gguf", kJsonBadHi, 1).rc, (int) RAD_E_INVAL);
}

TEST(cast_think_exit_zero_kv_loader_boost_grammar_and_pid_rollback) {
    /* Stage-2 zero-KV </think> sampler logit-bias exit:
     *   - Default disabled = 0.0f no-op & identical cast_salt (zero KV prefix-cache invalidation)
     *   - JSON sidecar parsing + validation (including reserve_output_tokens & pid_gate_index=-1)
     *   - min_think_tokens hard floor guard
     *   - PID-triggered smooth ramp, max_think_tokens ceiling, adaptive reserve_output_tokens
     *   - Auto-disable after </think> (in_think=false)
     *   - -inf / NaN grammar-mask protection + vocab shard bounds
     *   - Speculative-decoding rollback exactness via commit-only cast_pid_commit_rows */
    constexpr int64_t D = 8, L = 4, R = 2, E = 2;
    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t) D, 0.0f), 0 });
    w.tensors.push_back({ "router.w",  std::vector<float>((size_t) (R * D), 0.25f), R });
    for (int l = 1; l < L; ++l)
        w.tensors.push_back({ "direction." + std::to_string(l), std::vector<float>((size_t) (E * D), 0.5f), E });

    const char* kJsonOff = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "route_names": ["r0", "r1"], "expert_names": ["e0", "e1"]
        }
    })";
    const char* kJsonOn = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "route_names": ["r0", "r1"], "expert_names": ["e0", "e1"],
            "think_exit": {
                "enabled": true,
                "think_close_token": 248069,
                "min_think_tokens": 2048,
                "pid_gate_index": 0,
                "pid_threshold": 0.15,
                "pid_full": 1.15,
                "max_think_tokens": 10240,
                "reserve_output_tokens": 2560,
                "ramp_tokens": 256,
                "bias_start": 2.0,
                "bias_max": 15.0
            }
        }
    })";
    const char* kJsonPureCeiling = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "think_exit": {
                "enabled": true,
                "pid_gate_index": -1,
                "min_think_tokens": 1024,
                "reserve_output_tokens": 2560,
                "ramp_tokens": 256,
                "bias_start": 2.0,
                "bias_max": 14.0
            }
        }
    })";
    const char* kJsonBadBias = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "think_exit": { "enabled": true, "bias_start": 10.0, "bias_max": 5.0 }
        }
    })";
    const char* kJsonBadRamp = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "think_exit": { "enabled": true, "ramp_tokens": 0 }
        }
    })";

    const Loaded off_l = load(w, D, L, "cast-te-off.gguf", kJsonOff, 1);
    const Loaded on_l  = load(w, D, L, "cast-te-on.gguf",  kJsonOn,  1);
    const Loaded pc_l  = load(w, D, L, "cast-te-pc.gguf",  kJsonPureCeiling, 1);
    REQUIRE_OK(off_l.rc);
    REQUIRE_OK(on_l.rc);
    REQUIRE_OK(pc_l.rc);
    CHECK(!off_l.cv.has_think_exit());
    CHECK(on_l.cv.has_think_exit());
    CHECK(pc_l.cv.has_think_exit());
    /* Sampler-only: MUST NOT invalidate prefix-cache cast_salt. */
    CHECK_EQ(off_l.cv.cast_salt, on_l.cv.cast_salt);
    CHECK_EQ(off_l.cv.cast_salt, pc_l.cv.cast_salt);
    /* Invalid configs are refused cleanly. */
    CHECK_EQ(load(w, D, L, "cast-te-bad-bias.gguf", kJsonBadBias, 1).rc, (int) RAD_E_INVAL);
    CHECK_EQ(load(w, D, L, "cast-te-bad-ramp.gguf", kJsonBadRamp, 1).rc, (int) RAD_E_INVAL);

    const rad::CastThinkExitConfig& c_off = off_l.cv.cast_think_exit;
    const rad::CastThinkExitConfig& c_on  = on_l.cv.cast_think_exit;
    const rad::CastThinkExitConfig& c_pc  = pc_l.cv.cast_think_exit;
    CHECK_EQ(c_on.think_close_token, 248069);
    CHECK_EQ(c_on.min_think_tokens, 2048);
    CHECK_EQ(c_on.pid_gate_index, 0);
    CHECK_EQ(c_on.max_think_tokens, 10240);
    CHECK_EQ(c_on.reserve_output_tokens, 2560);
    CHECK_EQ(c_on.ramp_tokens, 256);
    CHECK_EQ(c_pc.think_close_token, -1);
    CHECK_EQ(c_pc.pid_gate_index, -1);

    /* 1. Disabled => strictly 0.0f no-op regardless of state. */
    CHECK_EQ(rad::cast_think_exit_boost(c_off, true, 12000, 1.0f, 1.0f, 15000, 16384), 0.0f);

    /* 2. Auto-disable the exact instant </think> closes (in_think == false). */
    CHECK_EQ(rad::cast_think_exit_boost(c_on, false, 12000, 1.0f, 1.0f, 15000, 16384), 0.0f);

    /* 3. Hard floor: NEVER fires while t_think < min_think_tokens even at max PID or reserve. */
    CHECK_EQ(rad::cast_think_exit_boost(c_on, true, 2047, 5.0f, 1.0f, 15000, 16384), 0.0f);

    /* 4. PID trigger smooth ramp: threshold=0.15 -> 2.0, mid=0.65 -> 8.5, full=1.15 -> 15.0. */
    CHECK_EQ(rad::cast_think_exit_boost(c_on, true, 3000, 0.14f, 1.0f, 3000, 16384), 0.0f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_on, true, 3000, 0.15f, 1.0f, 3000, 16384) - 2.0f) < 1e-4f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_on, true, 3000, 0.65f, 1.0f, 3000, 16384) - 8.5f) < 1e-4f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_on, true, 3000, 1.15f, 1.0f, 3000, 16384) - 15.0f) < 1e-4f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_on, true, 3000, 4.00f, 1.0f, 3000, 16384) - 15.0f) < 1e-4f);

    /* 5. Absolute max_think_tokens=10240 safety ceiling ramp across ramp_tokens=256 (PID=0). */
    CHECK_EQ(rad::cast_think_exit_boost(c_on, true, 10239, 0.0f, 1.0f, 10239, 32768), 0.0f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_on, true, 10240, 0.0f, 1.0f, 10240, 32768) - 2.0f) < 1e-4f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_on, true, 10368, 0.0f, 1.0f, 10368, 32768) - 8.5f) < 1e-4f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_on, true, 10496, 0.0f, 1.0f, 10496, 32768) - 15.0f) < 1e-4f);

    /* 6. Adaptive reserve_output_tokens=2560 (pid_gate_index=-1):
     *    For max_tokens=16384, ramp starts at 16384 - 2560 - 256 = 13568 and saturates at 13824. */
    CHECK_EQ(rad::cast_think_exit_boost(c_pc, true, 5000, 9.9f, 1.0f, 5000, 16384), 0.0f); /* PID off */
    CHECK_EQ(rad::cast_think_exit_boost(c_pc, true, 13567, 0.0f, 1.0f, 13567, 16384), 0.0f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_pc, true, 13568, 0.0f, 1.0f, 13568, 16384) - 2.0f) < 1e-4f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_pc, true, 13696, 0.0f, 1.0f, 13696, 16384) - 8.0f) < 1e-4f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_pc, true, 13824, 0.0f, 1.0f, 13824, 16384) - 14.0f) < 1e-4f);
    /* Tiny max_tokens <= reserve_output_tokens or unlimited (0) does NOT fire reserve ramp. */
    CHECK_EQ(rad::cast_think_exit_boost(c_pc, true, 2000, 0.0f, 1.0f, 2000, 2048), 0.0f);
    CHECK_EQ(rad::cast_think_exit_boost(c_pc, true, 15000, 0.0f, 1.0f, 15000, 0), 0.0f);

    /* 7. Grammar / -inf / NaN mask protection + TP vocab-shard bounds. */
    std::vector<float> logits = { 1.0f, -std::numeric_limits<float>::infinity(),
                                  std::numeric_limits<float>::quiet_NaN(), 3.5f };
    CHECK(!rad::cast_think_exit_apply_logit(logits.data(), 4, 100, 101, 5.0f)); /* -inf untouched */
    CHECK(std::isinf(logits[1]) && logits[1] < 0.0f);
    CHECK(!rad::cast_think_exit_apply_logit(logits.data(), 4, 100, 102, 5.0f)); /* NaN untouched */
    CHECK(std::isnan(logits[2]));
    CHECK(!rad::cast_think_exit_apply_logit(logits.data(), 4, 100, 99, 5.0f));  /* out-of-shard */
    CHECK(!rad::cast_think_exit_apply_logit(logits.data(), 4, 100, 104, 5.0f)); /* out-of-shard */
    CHECK(rad::cast_think_exit_apply_logit(logits.data(), 4, 100, 103, 5.0f));  /* finite in-shard */
    CHECK(std::fabs(logits[3] - 8.5f) < 1e-5f);
    CHECK(std::fabs(logits[0] - 1.0f) < 1e-5f); /* untouched sibling logits */

    /* 8. Speculative rollback exactness: committing only 1 accepted row out of 4 speculative rows
     *    updates pid_last_u from row 0 alone and ignores rejected rows 1..3 completely. */
    rad::CastTokenGateConfig g;
    g.kp = 1.0f; g.ki = 0.5f; g.kd = 0.0f; g.gamma = 0.9f;
    g.i_max = 10.0f; g.u_max = 2.0f; g.threshold = 0.2f;
    std::vector<rad::CastTokenGateConfig> gates = { g };
    std::vector<float> pid_state((size_t)(2 * 1 * 2), 0.0f);
    std::vector<float> pid_last_u((size_t)(2 * 1), 0.0f);
    const float spec_scores[4] = { 0.30f, 9.99f, 9.99f, 9.99f };
    CHECK_EQ(rad::cast_pid_commit_rows(gates, 1, /*card=*/1, /*max_slots=*/2,
                                       spec_scores, /*n_committed_rows=*/1,
                                       pid_state.data(), pid_last_u.data()), 1);
    /* Row 0: e = 0.30 - 0.20 = 0.10, I = 0.10, u = 1.0*0.10 + 0.5*0.10 = 0.15.
     * Rejected rows 1..3 (score=9.99) MUST NOT leak into pid_last_u[1]! */
    CHECK(std::fabs(pid_last_u[1] - 0.15f) < 1e-5f);
    CHECK(std::fabs(rad::cast_think_exit_boost(c_on, true, 3000, pid_last_u[1], g.u_max, 3000, 16384) - 2.0f) < 1e-4f);
    CHECK_EQ(pid_last_u[0], 0.0f); /* untouched sibling card */
}

TEST(code000_cast_dual_layout_full_stream_router_and_noncast_per_stream) {
    /* Verify 100% native Code-000 GGUF compatibility with zero ABI break:
     *   1. CAST direction.<l> [n_embd, hc*E] (with or without controlvector.per_stream=1)
     *      produces byte-identical cast_dir_data & cast_salt to [hc*n_embd, E].
     *   2. Full-stream router.mu [n_embd, hc] + router.w [n_embd, hc*R] (and flat [hc*n_embd] /
     *      [hc*n_embd, R]) auto-detects cast_router_full_stream=true, packs bit 48 of
     *      RadControlVector::cast_max_slots without colliding with cond_n_slots (bits 32..47) or
     *      max_slots (bits 0..31), and supports full-stream router.ood_basis.
     *   3. Non-CAST project/add 2D [n_embd, hc] loads identically to 1D [hc*n_embd]; multi-rank
     *      [n_embd, 2*hc] is rejected cleanly under ABI 46. */
    constexpr int64_t D = 8, HC = 4, L = 4, R = 3, E = 2;
    const int64_t HD = HC * D;

    std::vector<float> mu_full((size_t) HD);
    std::vector<float> w_full((size_t) (R * HD));
    std::vector<float> dir_vals((size_t) (E * HD));
    for (int64_t i = 0; i < HD; ++i) mu_full[(size_t) i] = 0.05f * (float) (i % 7 - 3);
    for (int64_t i = 0; i < R * HD; ++i) w_full[(size_t) i] = 0.1f * (float) ((i % 11) - 5);
    for (int64_t i = 0; i < E * HD; ++i) dir_vals[(size_t) i] = 0.25f * (float) ((i % 9) - 4);

    const char* kCastJson = R"({
        "mode": "cast", "scale": 1.5, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "min_margin": 0.05,
            "router_bias": [0.1, -0.2, 0.0],
            "route_map": [[0, 0, 1], [1, 1, 0], [-1, -1, -1]],
            "route_names": ["r0", "r1", "neutral"],
            "expert_names": ["e0", "e1"]
        }
    })";

    /* 1a) Code 000 exact CAST GGUF: per_stream=1, mu [D, HC], w [D, HC*R], dir [D, HC*E]. */
    GgufWriter w_c000;
    w_c000.strs.push_back({ "general.architecture", "controlvector" });
    w_c000.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w_c000.ints.push_back({ "controlvector.per_stream", 1 });
    w_c000.tensors.push_back({ "router.mu", mu_full, HC });
    w_c000.tensors.push_back({ "router.w",  w_full,  HC * R });
    for (int l = 1; l < L; ++l)
        w_c000.tensors.push_back({ "direction." + std::to_string(l), dir_vals, HC * E });

    /* 1b) Flat full-stream equivalent: no per_stream KV, mu [HC*D], w [HC*D, R], dir [HC*D, E]. */
    GgufWriter w_flat;
    w_flat.strs.push_back({ "general.architecture", "controlvector" });
    w_flat.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w_flat.tensors.push_back({ "router.mu", mu_full, 0 });
    w_flat.tensors.push_back({ "router.w",  w_full,  R });
    for (int l = 1; l < L; ++l)
        w_flat.tensors.push_back({ "direction." + std::to_string(l), dir_vals, E });

    const Loaded c0_l   = load(w_c000, D, L, "cast-c000-full.gguf", kCastJson, HC);
    const Loaded flat_l = load(w_flat, D, L, "cast-flat-full.gguf", kCastJson, HC);
    REQUIRE_OK(c0_l.rc);
    REQUIRE_OK(flat_l.rc);
    CHECK(c0_l.cv.cast_router_full_stream);
    CHECK(flat_l.cv.cast_router_full_stream);
    CHECK_EQ(c0_l.cv.cast_router_streams, HC);
    CHECK_EQ(c0_l.cv.cast_dir_streams, HC);
    CHECK_EQ(c0_l.cv.cast_router_width(), HD);
    CHECK_EQ(c0_l.cv.cast_dir_width(), HD);
    CHECK_EQ(c0_l.cv.cast_router_data.size(), (size_t) ((1 + R) * HD + 2 * R));
    CHECK_EQ(c0_l.cv.cast_router_data.size(), flat_l.cv.cast_router_data.size());
    for (size_t i = 0; i < c0_l.cv.cast_router_data.size(); ++i)
        CHECK_EQ(c0_l.cv.cast_router_data[i], flat_l.cv.cast_router_data[i]);
    CHECK_EQ(c0_l.cv.cast_dir_data.size(), flat_l.cv.cast_dir_data.size());
    for (size_t i = 0; i < c0_l.cv.cast_dir_data.size(); ++i)
        CHECK_EQ(c0_l.cv.cast_dir_data[i], flat_l.cv.cast_dir_data[i]);
    CHECK_EQ(c0_l.cv.cast_salt, flat_l.cv.cast_salt);

    /* 1c) Code 000 [D, HC*E] directions paired with stream-mean [D] router == our [HC*D, E]. */
    std::vector<float> mu_avg((size_t) D, 0.1f);
    std::vector<float> w_avg((size_t) (R * D), 0.2f);
    GgufWriter w_avg_c000, w_avg_ours;
    for (auto* wp : { &w_avg_c000, &w_avg_ours }) {
        wp->strs.push_back({ "general.architecture", "controlvector" });
        wp->strs.push_back({ "controlvector.model_hint", "qwen4exp" });
        wp->tensors.push_back({ "router.mu", mu_avg, 0 });
        wp->tensors.push_back({ "router.w",  w_avg,  R });
    }
    w_avg_c000.ints.push_back({ "controlvector.per_stream", 1 });
    for (int l = 1; l < L; ++l) {
        w_avg_c000.tensors.push_back({ "direction." + std::to_string(l), dir_vals, HC * E });
        w_avg_ours.tensors.push_back({ "direction." + std::to_string(l), dir_vals, E });
    }
    const Loaded ac0_l  = load(w_avg_c000, D, L, "cast-avg-c000-dir.gguf", kCastJson, HC);
    const Loaded aour_l = load(w_avg_ours, D, L, "cast-avg-ours-dir.gguf", kCastJson, HC);
    REQUIRE_OK(ac0_l.rc);
    REQUIRE_OK(aour_l.rc);
    CHECK(!ac0_l.cv.cast_router_full_stream);
    CHECK_EQ(ac0_l.cv.cast_dir_streams, HC);
    CHECK_EQ(ac0_l.cv.cast_salt, aour_l.cv.cast_salt);
    CHECK(ac0_l.cv.cast_salt != c0_l.cv.cast_salt);

    /* 2) RadControlVector view zero-ABI bit packing: bit 48 (router_full_stream) coexists cleanly
     *    with cond_n_slots (bits 32..47) and max_slots (bits 0..31). */
    rad::ControlVector cv_view = c0_l.cv;
    cv_view.cond_n_slots = 8;
    float dummy_dir = 0.0f, dummy_cast_dir = 0.0f, dummy_rtbl = 0.0f;
    int32_t dummy_rmap = 0, dummy_sr = 0;
    rad::CastDevice fake_dev{};
    fake_dev.base      = &dummy_cast_dir;
    fake_dev.dir       = &dummy_cast_dir;
    fake_dev.router    = &dummy_rtbl;
    fake_dev.rmap      = &dummy_rmap;
    fake_dev.seq_route = &dummy_sr;
    const RadControlVector v = rad::control_vector_view(cv_view, &dummy_dir, &fake_dev);
    CHECK_EQ(v.cast_max_slots & 0xFFFFFFFFll, (int64_t) (rad::kCastMaxSeqSlots + rad::kCastPerTokCap));
    CHECK_EQ((int64_t) (((uint64_t) v.cast_max_slots >> 32) & 0xFFFFull), (int64_t) 8);
    CHECK((((uint64_t) v.cast_max_slots & (1ull << 48)) != 0));
    CHECK((v.cast_flags & (1u << 15)) != 0);

    /* 3) Full-stream router.ood_basis accepted in both [HC*D, rank] and [D, HC*rank] layouts. */
    const char* kCastOodJson = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 1], [1, 1, 0], [-1, -1, -1]],
            "ood_max_dist": 0.45
        }
    })";
    std::vector<float> ood_full((size_t) (2 * HD), 0.1f);
    GgufWriter w_ood_c0 = w_c000;
    w_ood_c0.tensors.push_back({ "router.ood_basis", ood_full, HC * 2 });
    GgufWriter w_ood_flat = w_flat;
    w_ood_flat.tensors.push_back({ "router.ood_basis", ood_full, 2 });
    const Loaded ood0 = load(w_ood_c0, D, L, "cast-c000-ood.gguf", kCastOodJson, HC);
    const Loaded ood1 = load(w_ood_flat, D, L, "cast-flat-ood.gguf", kCastOodJson, HC);
    REQUIRE_OK(ood0.rc);
    REQUIRE_OK(ood1.rc);
    CHECK(ood0.cv.has_cast_ood());
    CHECK_EQ(ood0.cv.cast_ood_raw_rank, 2);
    CHECK_EQ(ood0.cv.cast_ood_rank, 4);
    CHECK_EQ(ood0.cv.cast_router_data.size(), (size_t) ((1 + R) * HD + 2 * R + 1 + 4 * HD));
    CHECK_EQ(ood0.cv.cast_salt, ood1.cv.cast_salt);

    /* 4) Mismatched router.mu (averaged) vs router.w (full-stream) & mislabelled per_stream=1 rejected. */
    GgufWriter w_mismatch;
    w_mismatch.strs.push_back({ "general.architecture", "controlvector" });
    w_mismatch.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w_mismatch.tensors.push_back({ "router.mu", mu_avg, 0 });
    w_mismatch.tensors.push_back({ "router.w",  w_full, HC * R });
    for (int l = 1; l < L; ++l)
        w_mismatch.tensors.push_back({ "direction." + std::to_string(l), dir_vals, HC * E });
    CHECK_EQ(load(w_mismatch, D, L, "cast-mismatch-rt.gguf", kCastJson, HC).rc, (int) RAD_E_INVAL);

    GgufWriter w_bad_ps;
    w_bad_ps.strs.push_back({ "general.architecture", "controlvector" });
    w_bad_ps.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w_bad_ps.ints.push_back({ "controlvector.per_stream", 1 });
    w_bad_ps.tensors.push_back({ "router.mu", mu_avg, 0 });
    w_bad_ps.tensors.push_back({ "router.w",  w_avg,  R });
    for (int l = 1; l < L; ++l)
        w_bad_ps.tensors.push_back({ "direction." + std::to_string(l), std::vector<float>((size_t) (E * D), 0.5f), E });
    CHECK_EQ(load(w_bad_ps, D, L, "cast-bad-ps.gguf", kCastJson, HC).rc, (int) RAD_E_INVAL);

    /* 5) Non-CAST project/add: code 000 2D [D, HC] + per_stream=1 == our 1D [HC*D]; multi-rank rejected. */
    std::vector<float> ps_dir((size_t) HD);
    for (int64_t i = 0; i < HD; ++i) ps_dir[(size_t) i] = 0.2f * (float) ((i % 7) - 3) + 0.05f;
    GgufWriter w_nc_2d, w_nc_1d, w_nc_mr;
    for (auto* wp : { &w_nc_2d, &w_nc_1d, &w_nc_mr }) {
        wp->strs.push_back({ "general.architecture", "controlvector" });
        wp->strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    }
    w_nc_2d.ints.push_back({ "controlvector.per_stream", 1 });
    w_nc_mr.ints.push_back({ "controlvector.per_stream", 1 });
    std::vector<float> mr_dir((size_t) (2 * HD), 0.3f);
    for (int l = 1; l < L; ++l) {
        w_nc_2d.tensors.push_back({ "direction." + std::to_string(l), ps_dir, HC });
        w_nc_1d.tensors.push_back({ "direction." + std::to_string(l), ps_dir, 0 });
        w_nc_mr.tensors.push_back({ "direction." + std::to_string(l), mr_dir, 2 * HC });
    }
    const char* kProjJson = R"({"mode": "project", "scale": 1.0, "layer_range": [1, 3]})";
    const char* kAddJson  = R"({"mode": "add",     "scale": 0.75, "layer_range": [1, 3]})";
    for (const char* js : { kProjJson, kAddJson }) {
        const Loaded l2d = load(w_nc_2d, D, L, "nc-2d.gguf", js, HC);
        const Loaded l1d = load(w_nc_1d, D, L, "nc-1d.gguf", js, HC);
        REQUIRE_OK(l2d.rc);
        REQUIRE_OK(l1d.rc);
        CHECK_EQ(l2d.cv.dir_streams, HC);
        CHECK_EQ(l2d.cv.dir.size(), l1d.cv.dir.size());
        for (size_t i = 0; i < l2d.cv.dir.size(); ++i) CHECK_EQ(l2d.cv.dir[i], l1d.cv.dir[i]);
        for (size_t i = 0; i < l2d.cv.scales.size(); ++i) CHECK_EQ(l2d.cv.scales[i], l1d.cv.scales[i]);
    }
    const Loaded lmr = load(w_nc_mr, D, L, "nc-mr.gguf", kProjJson, HC);
    CHECK_EQ(lmr.rc, (int) RAD_E_INVAL);
    CHECK(lmr.err.find("multi-rank") != std::string::npos);
}

TEST(cast_v3_clamped_cos_soft_ramp_tgate_and_ood_whiten) {
    const int64_t D = 8, HC = 4, HD = HC * D, L = 6;
    const int R = 3, E = 2;

    /* Synthetic Code-000 style full-stream CAST v3 bundle with:
     * - expert_target_cos (expert 0: per-layer [2..4] array, expert 1: null/additive),
     * - ood_whiten_mode = "diag_inv_std" + router.ood_whiten [D, HC] + router.ood_basis [D, HC*2],
     * - top-level "token_gates" with gate_layer=1 (!= router_layer=2), 2 gates:
     *     gate 0: stateless soft-ramp tau_lo=0.2..tau_hi=0.8, clamped_norm_cos target_cos=[0.15, 0.25, 0.35],
     *     gate 1: soft-ramp + PID, phase_mask=5 (bits 0 & 2 -> internal bits 2 & 4), per-gate tgate.dir.g1.<l>. */
    const char* kFullJson = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 1], [1, 1, 0], [-1, -1, -1]],
            "expert_inject_mode": ["clamped_norm_preserving", "additive"],
            "expert_target_cos": [[0.10, 0.20, 0.30], null],
            "ood_max_dist": 0.55,
            "ood_whiten_mode": "diag_inv_std"
        },
        "token_gates": {
            "gate_layer": 1,
            "layer_range": [2, 4],
            "scale": 0.5,
            "gates": [
                {
                    "name": "loop_brake",
                    "tau_lo": 0.2,
                    "tau_hi": 0.8,
                    "scale": 1.5,
                    "sign": 1.0,
                    "phase_mask": 3,
                    "inject_mode": "clamped_norm_preserving",
                    "target_cos": [0.15, 0.25, 0.35]
                },
                {
                    "name": "concise_pid",
                    "tau_lo": 0.1,
                    "tau_hi": 0.5,
                    "scale": 0.8,
                    "sign": -1.0,
                    "phase_mask": 5,
                    "layer_range": [3, 5],
                    "pid": {"kp": 0.6, "ki": 0.2, "kd": 0.1, "gamma": 0.9, "i_max": 3.0}
                }
            ]
        }
    })";

    std::vector<float> mu_full((size_t) HD, 0.1f);
    std::vector<float> w_full((size_t) (R * HD), 0.05f);
    std::vector<float> ood_u((size_t) (2 * HD), 0.1f);
    std::vector<float> ood_wh((size_t) HD, 2.0f);
    std::vector<float> dir_vals((size_t) (E * HD), 0.25f);
    std::vector<float> tg_mu((size_t) (2 * HD), 0.02f);
    std::vector<float> tg_c((size_t) (2 * HD), 0.0f);
    /* Deliberately non-unit tgate.c so loader exercises auto-normalization! */
    tg_c[0] = 3.0f;
    tg_c[1] = 4.0f;
    tg_c[(size_t) HD + 2] = 5.0f;
    std::vector<float> tg_dir_comb((size_t) (2 * HD), 0.4f);
    std::vector<float> tg_dir_g1_l5((size_t) HD, 0.75f);

    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.ints.push_back({ "controlvector.per_stream", 1 });
    w.tensors.push_back({ "router.mu", mu_full, HC });
    w.tensors.push_back({ "router.w", w_full, HC * R });
    w.tensors.push_back({ "router.ood_basis", ood_u, HC * 2 });
    w.tensors.push_back({ "router.ood_whiten", ood_wh, HC });
    w.tensors.push_back({ "tgate.mu", tg_mu, HC * 2 });
    w.tensors.push_back({ "tgate.c", tg_c, HC * 2 });
    for (int l = 2; l <= 4; ++l) {
        w.tensors.push_back({ "direction." + std::to_string(l), dir_vals, HC * E });
        w.tensors.push_back({ "tgate.dir." + std::to_string(l), tg_dir_comb, HC * 2 });
    }
    /* Layer 5 has only per-gate override tgate.dir.g1.5 (extends cast_last to 5!). */
    w.tensors.push_back({ "tgate.dir.g1.5", tg_dir_g1_l5, HC });

    const Loaded r = load(w, D, L, "cast-v3-c000-full.gguf", kFullJson, HC);
    REQUIRE_OK(r.rc);
    CHECK(r.cv.has_cast());
    CHECK(r.cv.has_cast_ood());
    CHECK(r.cv.has_cast_gates());
    CHECK(r.cv.cast_has_steer_geom);
    CHECK_EQ(r.cv.cast_n_experts, E + 2);
    CHECK_EQ(r.cv.cast_first, 2);
    CHECK_EQ(r.cv.cast_last, 5);
    CHECK_EQ(r.cv.cast_router_layer, 2);
    CHECK_EQ(r.cv.cast_gate_layer, 1);
    CHECK(r.cv.cast_gate_full_stream);
    CHECK(r.cv.cast_gate_per_gate_mu);
    CHECK_EQ(r.cv.cast_ood_whiten_mode, 1);
    CHECK_EQ(r.cv.cast_ood_rank, 4);
    /* Router table: base + tau_ood(1) + U_ood(4*HD) + inv_std(HD). */
    CHECK_EQ(r.cv.cast_router_data.size(), (size_t) ((1 + R) * HD + 2 * R + 1 + 4 * HD + HD));
    /* Expert 0 promoted to kCastInjectClampedNormCos (3), gate 0 virtual expert (2) is also 3. */
    CHECK_EQ(r.cv.cast_expert_inject_mode[0], rad::kCastInjectClampedNormCos);
    CHECK_EQ(r.cv.cast_expert_inject_mode[1], rad::kCastInjectAdditive);
    CHECK_EQ(r.cv.cast_expert_inject_mode[2], rad::kCastInjectClampedNormCos);
    CHECK_EQ(r.cv.cast_expert_inject_mode[3], rad::kCastInjectAdditive);
    /* Verify per-layer target_cos values for expert 0 and gate 0 virtual expert 2. */
    const int E_tot = E + 2;
    CHECK_NEAR(r.cv.cast_target_proj[(size_t) ((2 * E_tot + 0) * HC + 0)], 0.10f, 1e-6);
    CHECK_NEAR(r.cv.cast_target_proj[(size_t) ((3 * E_tot + 0) * HC + 3)], 0.20f, 1e-6);
    CHECK_NEAR(r.cv.cast_target_proj[(size_t) ((4 * E_tot + 0) * HC + 1)], 0.30f, 1e-6);
    CHECK_NEAR(r.cv.cast_target_proj[(size_t) ((2 * E_tot + 2) * HC + 0)], 0.15f, 1e-6);
    CHECK_NEAR(r.cv.cast_target_proj[(size_t) ((4 * E_tot + 2) * HC + 2)], 0.35f, 1e-6);
    /* Verify tgate.dir pre-scaled by 0.5 and layer 5 only populated for virtual expert 3 (gate 1). */
    CHECK_NEAR(r.cv.cast_dir_data[(size_t) ((2 * E_tot + 2) * HD + 0)], 0.20f, 1e-6);
    CHECK_NEAR(r.cv.cast_dir_data[(size_t) ((5 * E_tot + 2) * HD + 0)], 0.0f,  1e-6);
    CHECK_NEAR(r.cv.cast_dir_data[(size_t) ((5 * E_tot + 3) * HD + 0)], 0.375f, 1e-6);
    /* Verify phase_mask mapping (3 -> 0x0C, 5 -> 0x14) and auto-normalized tgate.c in gate_tbl. */
    CHECK_EQ(r.cv.cast_gates.size(), (size_t) 2);
    CHECK(r.cv.cast_gates[0].soft_ramp);
    CHECK_EQ(r.cv.cast_gates[0].phase_mask, (uint32_t) (3u << 2));
    CHECK_EQ(r.cv.cast_gates[1].phase_mask, (uint32_t) (5u << 2));
    CHECK_EQ(r.cv.cast_gate_tbl.size(),
             (size_t) (rad::kCastGateTblHeaderElems + 2 * rad::kCastMaxTokenGates * HD));
    CHECK_EQ((int) r.cv.cast_gate_tbl[2], 3); /* per_gate_mu(1) | gate_full_stream(2) */
    const size_t w_off = (size_t) (rad::kCastGateTblHeaderElems + rad::kCastMaxTokenGates * HD);
    CHECK_NEAR(r.cv.cast_gate_tbl[w_off + 0], 0.6f, 1e-5); /* 3/5 */
    CHECK_NEAR(r.cv.cast_gate_tbl[w_off + 1], 0.8f, 1e-5); /* 4/5 */
    CHECK_NEAR(r.cv.cast_gate_tbl[w_off + (size_t) HD + 2], 1.0f, 1e-5); /* 5/5 */

    /* Verify zero-ABI control_vector_view bit packing (bits 48..62 all distinct & non-colliding). */
    rad::ControlVector cv_v = r.cv;
    cv_v.cond_n_slots = 12;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    int32_t rm0 = 0, sr0 = 0;
    rad::CastDevice fd{};
    fd.base = &d1; fd.dir = &d1; fd.router = &d2; fd.rmap = &rm0; fd.seq_route = &sr0;
    const RadControlVector view = rad::control_vector_view(cv_v, &d0, &fd);
    const uint64_t ms = (uint64_t) view.cast_max_slots;
    CHECK_EQ((int64_t) (ms & 0xFFFFFFFFull), (int64_t) (rad::kCastMaxSeqSlots + rad::kCastPerTokCap));
    CHECK_EQ((int64_t) ((ms >> 32) & 0xFFFFull), (int64_t) 12);
    CHECK(((ms >> 48) & 1ull) == 1ull);  /* router_full_stream */
    CHECK_EQ((int) ((ms >> 49) & 3ull), 1); /* ood_whiten_mode = diag_inv_std */
    CHECK(((ms >> 51) & 1ull) == 1ull);  /* gate_full_stream */
    CHECK(((ms >> 52) & 1ull) == 1ull);  /* gate_per_gate_mu */
    CHECK_EQ((int) ((ms >> 53) & 0x3FFull), 1); /* gate_layer = 1 */

    /* Verify cast_pid_commit_rows for soft-ramp (gate 0 stateless, gate 1 PID). */
    std::vector<float> state((size_t) (4 * rad::kCastMaxTokenGates * 2), 0.0f);
    std::vector<float> last_u((size_t) (4 * rad::kCastMaxTokenGates), 0.0f);
    std::vector<float> scores = {
        0.5f, 0.3f, 0.0f, 0.0f, /* row 0: g0 e=0.5 -> u=0.75; g1 e=0.5, I_prev=0, e_prev=0 -> u_raw=0.6*0.5+0.1*0.5=0.35 -> u=0.28, I=0.5 */
        0.8f, 0.5f, 0.0f, 0.0f, /* row 1: g0 e=1.0 -> u=1.50; g1 e=1.0, I_prev=0.5, e_prev=0.5 -> u_raw=0.6+0.1+0.05=0.75 -> u=0.60, I=1.45 */
    };
    const int n_upd = rad::cast_pid_commit_rows(r.cv.cast_gates, rad::kCastMaxTokenGates,
                                                1, 4, scores.data(), 2, state.data(), last_u.data());
    CHECK_EQ(n_upd, 4);
    CHECK_NEAR(last_u[(size_t) (1 * rad::kCastMaxTokenGates + 0)], 1.50f, 1e-5);
    CHECK_NEAR(last_u[(size_t) (1 * rad::kCastMaxTokenGates + 1)], 0.60f, 1e-5);
    CHECK_NEAR(state[(size_t) ((1 * rad::kCastMaxTokenGates + 1) * 2 + 0)], 1.45f, 1e-5);

    /* Validation checks:
     * 1) Both expert_target_proj and expert_target_cos on same expert rejected. */
    const char* kBothTgtJson = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 1], [1, 1, 0], [-1, -1, -1]],
            "expert_inject_mode": ["clamped_norm_preserving", "additive"],
            "expert_target_proj": [1.0, null],
            "expert_target_cos": [0.2, null]
        }
    })";
    CHECK_EQ(load(w, D, L, "cast-both-tgt.gguf", kBothTgtJson, HC).rc, (int) RAD_E_INVAL);

    /* 2) ood_whiten_mode = "diag_mahalanobis" without ood_basis works with router.ood_inv_std alias. */
    const char* kMahalJson = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 1], [1, 1, 0], [-1, -1, -1]],
            "ood_max_dist": 4.5,
            "ood_whiten_mode": "diag_mahalanobis"
        }
    })";
    GgufWriter wm;
    wm.strs.push_back({ "general.architecture", "controlvector" });
    wm.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    wm.tensors.push_back({ "router.mu", mu_full, HC });
    wm.tensors.push_back({ "router.w", w_full, HC * R });
    wm.tensors.push_back({ "router.ood_inv_std", ood_wh, HC });
    for (int l = 2; l <= 4; ++l)
        wm.tensors.push_back({ "direction." + std::to_string(l), dir_vals, HC * E });
    const Loaded rm = load(wm, D, L, "cast-mahal.gguf", kMahalJson, HC);
    REQUIRE_OK(rm.rc);
    CHECK(rm.cv.has_cast_ood());
    CHECK_EQ(rm.cv.cast_ood_rank, 0);
    CHECK_EQ(rm.cv.cast_ood_whiten_mode, 2);
    CHECK_EQ(rm.cv.cast_router_data.size(), (size_t) ((1 + R) * HD + 2 * R + 1 + HD));
}

TEST(cast_think_exit_by_effort_inheritance_fallback_validation_and_salt) {
    constexpr int64_t D = 8, L = 4, R = 2, E = 2;
    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t) D, 0.0f), 0 });
    w.tensors.push_back({ "router.w",  std::vector<float>((size_t) (R * D), 0.25f), R });
    for (int l = 1; l < L; ++l)
        w.tensors.push_back({ "direction." + std::to_string(l), std::vector<float>((size_t) (E * D), 0.5f), E });

    const char* kJsonBase = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]]
        }
    })";
    const char* kJsonEffort = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "think_exit": {
                "enabled": false,
                "think_close_token": 248069,
                "pid_gate_index": -1,
                "ramp_tokens": 256,
                "bias_start": 2.0,
                "bias_max": 12.0,
                "min_think_tokens": 1024,
                "max_think_tokens": 8192
            },
            "think_exit_by_effort": {
                "low":    { "enabled": true, "min_think_tokens": 256,  "max_think_tokens": 1024,  "reserve_output_tokens": 512 },
                "medium": { "enabled": true, "min_think_tokens": 512,  "max_think_tokens": 3072,  "reserve_output_tokens": 1024 },
                "high":   { "enabled": true, "min_think_tokens": 1536, "max_think_tokens": 8192,  "reserve_output_tokens": 2048 },
                "xhigh":  { "enabled": true, "min_think_tokens": 2048, "max_think_tokens": 14336, "reserve_output_tokens": 2560, "bias_max": 16.0 }
            }
        }
    })";
    const char* kJsonBadKey = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "think_exit_by_effort": { "ultra": { "enabled": true } }
        }
    })";
    const char* kJsonBadNested = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "think_exit_by_effort": { "low": { "enabled": true, "bias_start": 9.0, "bias_max": 4.0 } }
        }
    })";

    const Loaded base_l = load(w, D, L, "cast-eff-base.gguf", kJsonBase, 1);
    const Loaded eff_l  = load(w, D, L, "cast-eff-on.gguf",   kJsonEffort, 1);
    REQUIRE_OK(base_l.rc);
    REQUIRE_OK(eff_l.rc);

    /* Base think_exit is disabled, yet has_think_exit() is true because effort overrides are active. */
    CHECK(!eff_l.cv.cast_think_exit.enabled);
    CHECK(eff_l.cv.has_think_exit());
    /* Sampler-only: cast_salt MUST remain identical (zero KV prefix-cache invalidation). */
    CHECK_EQ(base_l.cv.cast_salt, eff_l.cv.cast_salt);

    /* Omitted fields inherit cleanly from base think_exit; overridden fields apply per effort. */
    const auto& c_low   = eff_l.cv.think_exit_for_effort("low");
    const auto& c_med   = eff_l.cv.think_exit_for_effort("MEDIUM"); /* case-insensitive */
    const auto& c_high  = eff_l.cv.think_exit_for_effort("high");
    const auto& c_xhigh = eff_l.cv.think_exit_for_effort("xhigh");
    const auto& c_empty = eff_l.cv.think_exit_for_effort("");
    const auto& c_unk   = eff_l.cv.think_exit_for_effort("unmapped");

    CHECK(c_low.enabled && c_med.enabled && c_high.enabled && c_xhigh.enabled);
    CHECK(!c_empty.enabled && !c_unk.enabled);
    CHECK_EQ(c_low.think_close_token, 248069);   /* inherited */
    CHECK_EQ(c_low.ramp_tokens, 256);            /* inherited */
    CHECK_EQ(c_low.pid_gate_index, -1);          /* inherited */
    CHECK_EQ(c_low.max_think_tokens, 1024);
    CHECK_EQ(c_med.max_think_tokens, 3072);
    CHECK_EQ(c_high.max_think_tokens, 8192);
    CHECK_EQ(c_xhigh.max_think_tokens, 14336);
    CHECK(std::fabs(c_xhigh.bias_max - 16.0f) < 1e-5f);
    CHECK(std::fabs(c_low.bias_max - 12.0f) < 1e-5f); /* inherited */

    /* At t_think=1200: low is already ramping, while high/xhigh are still below min_think_tokens. */
    CHECK(rad::cast_think_exit_boost(c_low,   true, 1200, 0.0f, 1.0f, 1200, 16384) > 2.0f);
    CHECK_EQ(rad::cast_think_exit_boost(c_high,  true, 1200, 0.0f, 1.0f, 1200, 16384), 0.0f);
    CHECK_EQ(rad::cast_think_exit_boost(c_xhigh, true, 1200, 0.0f, 1.0f, 1200, 16384), 0.0f);
    CHECK_EQ(rad::cast_think_exit_boost(c_empty, true, 9999, 0.0f, 1.0f, 9999, 16384), 0.0f);

    /* Invalid effort keys and invalid nested values are refused. */
    CHECK_EQ(load(w, D, L, "cast-eff-badkey.gguf", kJsonBadKey, 1).rc, (int) RAD_E_INVAL);
    CHECK_EQ(load(w, D, L, "cast-eff-badval.gguf", kJsonBadNested, 1).rc, (int) RAD_E_INVAL);
}

TEST(cast_ttc_route_n_parsing_validation_and_salt_invariance) {
    constexpr int64_t D = 8, L = 4, R = 3, E = 2;
    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t) D, 0.0f), 0 });
    w.tensors.push_back({ "router.w",  std::vector<float>((size_t) (R * D), 0.25f), R });
    for (int l = 1; l < L; ++l)
        w.tensors.push_back({ "direction." + std::to_string(l),
                              std::vector<float>((size_t) (E * D), 0.1f), E });

    const char* kBaseJson = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "route_names": ["general_qa", "deep_reasoning", "code"],
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1], [0, 1, 0]]
        }
    })";
    const char* kRouteNJson = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "route_names": ["general_qa", "deep_reasoning", "code"],
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1], [0, 1, 0]],
            "ttc_route_n": [1, 3, 2]
        }
    })";
    const char* kBadLen = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1], [0, 1, 0]],
            "ttc_route_n": [1, 3]
        }
    })";
    const char* kBadRange0 = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1], [0, 1, 0]],
            "ttc_route_n": [0, 3, 1]
        }
    })";
    const char* kBadRange17 = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 3],
        "cast": {
            "router_layer": 2, "n_routes": 3, "n_experts": 2,
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1], [0, 1, 0]],
            "ttc_route_n": [1, 17, 1]
        }
    })";

    const Loaded b = load(w, D, L, "cast-trn-base.gguf", kBaseJson, 1);
    const Loaded r = load(w, D, L, "cast-trn-ok.gguf", kRouteNJson, 1);
    REQUIRE_OK(b.rc);
    REQUIRE_OK(r.rc);
    CHECK(!b.cv.has_cast_ttc_route_n());
    CHECK(r.cv.has_cast_ttc_route_n());
    REQUIRE_EQ(r.cv.cast_ttc_route_n.size(), 3u);
    CHECK_EQ(r.cv.cast_ttc_route_n[0], 1);
    CHECK_EQ(r.cv.cast_ttc_route_n[1], 3);
    CHECK_EQ(r.cv.cast_ttc_route_n[2], 2);
    /* Server-side TTC branch count metadata MUST NOT invalidate KV prefix-cache salt. */
    CHECK_EQ(b.cv.cast_salt, r.cv.cast_salt);

    /* Wrong length and out-of-range values are rejected cleanly. */
    CHECK_EQ(load(w, D, L, "cast-trn-badlen.gguf", kBadLen, 1).rc, (int) RAD_E_INVAL);
    CHECK_EQ(load(w, D, L, "cast-trn-bad0.gguf", kBadRange0, 1).rc, (int) RAD_E_INVAL);
    CHECK_EQ(load(w, D, L, "cast-trn-bad17.gguf", kBadRange17, 1).rc, (int) RAD_E_INVAL);
}

RAD_TEST_MAIN()
