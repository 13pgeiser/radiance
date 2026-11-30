#include "rad_device.h"
#include "rad_encoding.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(int status, const char* operation) {
    if (status != RAD_OK) throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

struct Library {
    void* handle;
    explicit Library(const char* path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(handle); }
    const RadKernelInfo& row(const char* name) const {
        auto count = reinterpret_cast<int (*)()>(dlsym(handle, "rad_kernel_count"));
        auto at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(handle, "rad_kernel_at"));
        if (!count || !at) throw std::runtime_error("missing public kernel catalogue");
        for (int index = 0; index < count(); ++index) {
            const auto* info = at(index);
            if (info && !std::strcmp(info->name, name) && info->domain == RAD_DOMAIN_DEVICE
                && info->launch)
                return *info;
        }
        throw std::runtime_error(std::string("missing catalogue row: ") + name);
    }
};

struct Queue {
    RadStream stream{};
    Queue() { check(rad_stream_create(&stream, 0), "create stream"); }
    ~Queue() { rad_stream_destroy(stream); }
};

struct DeviceBuffer {
    void* data;
    template<class Value> DeviceBuffer(const std::vector<Value>& host, RadStream stream)
        : data(rad_dev_alloc(host.size() * sizeof(Value), RAD_MEM_DEVICE)) {
        if (!data) throw std::bad_alloc();
        check(rad_memcpy_async(data, host.data(), host.size() * sizeof(Value), stream), "upload");
    }
    ~DeviceBuffer() { rad_dev_free(data, RAD_MEM_DEVICE); }
};

RadTensor matrix(void* data, uint32_t dtype, int rows, int columns, int pitch = 0) {
    RadTensor result{};
    result.data = data; result.dtype = dtype; result.rank = 2;
    result.shape[0] = rows; result.shape[1] = columns;
    result.stride[0] = pitch ? pitch : columns; result.stride[1] = 1;
    return result;
}

#include <cmath>

/* An embedding table kept at its codes' width: an int8 grid of affine codes, packed by the row's
 * own hooks, then gathered. Every value is the code times its row's scale, rounded once to bf16;
 * an id outside the table's rows yields a zero row. */
void embed_case(const RadKernelInfo& row, RadStream stream, int rows, int dim, float mult) {
    RadEncoding enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    std::mt19937 random(11 + rows);
    std::vector<int8_t> codes((size_t)rows * dim);
    for (auto& c : codes) c = (int8_t)((int)(random() % 255) - 127);
    std::vector<uint16_t> scales((size_t)rows * (dim / 128));
    for (auto& s : scales)
        s = rad_f32_to_bf16(std::ldexp(1.0f + float(random() % 64) / 64.0f, -6));
    RadTensor planes[]{matrix(codes.data(), RAD_I8, rows, dim),
                       matrix(scales.data(), RAD_BF16, rows, dim / 128)};
    const int sel[] = {0, 1};
    const RadParam layout_params[]{RAD_INT("n_vocab", rows), RAD_INT("n_embd", dim)};
    RadLayout lay{};
    check(row.layout(layout_params, 2, 1, &enc, sel, planes, 2, &lay), "layout");
    std::vector<uint8_t> packed((size_t)lay.bytes);
    check(row.relayout(layout_params, 2, 1, &enc, sel, planes, 2, packed.data(), lay.bytes), "relayout");
    constexpr int M = 8;
    const int blocks = dim / 128;
    std::vector<int32_t> tok{0, 1, rows - 1, -1, rows, 7, rows / 2, 255};
    std::vector<uint16_t> out((size_t)M * dim, 0xdead);
    DeviceBuffer tok_dev(tok, stream), packed_dev(packed, stream), out_dev(out, stream);
    RadTensor tensors[]{matrix(tok_dev.data, RAD_I32, 1, M),
                        matrix(packed_dev.data, lay.dtype, rows, dim),
                        matrix(out_dev.data, RAD_BF16, M, dim)};
    const RadParam params[]{RAD_STR("dtype", "bf16"), RAD_INT("M", M), RAD_INT("n_embd", dim),
                            RAD_INT("n_vocab", rows), RAD_INT("vocab_offset", 0), RAD_F64("mult", mult)};
    RadArgs args{}; args.t = tensors; args.n_t = 3; args.p = params; args.n_p = 6;
    check(row.launch(&args, stream), "launch");
    check(rad_memcpy_async(out.data(), out_dev.data, out.size() * sizeof(uint16_t), stream), "download");
    check(rad_stream_sync(stream), "sync");
    for (int m = 0; m < M; ++m) for (int k = 0; k < dim; ++k) {
        uint16_t want = 0;
        const int t = tok[m];
        if (t >= 0 && t < rows) {
            const float v = float(codes[(size_t)t * dim + k]) *
                            rad_bf16_to_f32(scales[(size_t)t * blocks + k / 128]);
            want = rad_f32_to_bf16(v);
            if (mult != 1.0f) want = rad_f32_to_bf16(rad_bf16_to_f32(want) * mult);
        }
        const uint16_t got = out[(size_t)m * dim + k];
        if (got != want) {
            std::fprintf(stderr, "rows=%d dim=%d mult=%g m=%d k=%d: got %04x expected %04x\n", rows, dim,
                         mult, m, k, got, want);
            throw std::runtime_error("embed_lookup_iqr mismatch");
        }
    }
}
}

int main(int argc, char** argv) try {
    const bool catalogue = argc == 3 && !std::strcmp(argv[2], "--catalogue-only");
    if (argc != 2 && !catalogue) { std::fprintf(stderr, "usage: %s path/to/libr3d.so [--catalogue-only]\n", argv[0]); return 2; }
    Library library(argv[1]);
    const auto& row = library.row("embed_lookup_iqr");
    if (!row.layout || !row.relayout || row.unrelayout)
        throw std::runtime_error("invalid packed hooks");
    const RadParam params[]{RAD_INT("n_vocab", 300), RAD_INT("n_embd", 256)};
    const auto plane = matrix(nullptr, RAD_I8, 300, 256);
    const int selected = 0;
    RadLayout layout{};
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    if (row.layout(params, 2, 1, &plain, &selected, &plane, 1, &layout) != RAD_E_DTYPE)
        throw std::runtime_error("packed row claimed a plain bf16 table");
    if (catalogue) { std::puts("passed embed_lookup_iqr catalogue and a plain bf16 exclusion"); return 0; }
    for (int device = 0; device < rad_dev_count(); ++device) {
        RadDeviceProps props{};
        check(rad_dev_props(device, &props), "device properties");
        if (props.is_host_backend || std::strcmp(props.arch, "gfx1100")) continue;
        check(rad_dev_set(device), "select visible gfx1100");
        Queue queue;
        embed_case(row, queue.stream, 300, 256, 1.0f);
        embed_case(row, queue.stream, 300, 640, 3.25f);
        embed_case(row, queue.stream, 64, 128, 1.0f);
        std::printf("passed 3 embed_lookup_iqr cases on %s\n", props.name);
        return 0;
    }
    std::fprintf(stderr, "skipped: no visible gfx1100 device\n");
    return 77;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what()); return 1;
}
