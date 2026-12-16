/* offload_uncompressed_check -- every built binary's GPU code is an uncompressed offload bundle.
 *
 *   offload_uncompressed_check DIR...
 *
 * The engine extracts code objects from clang offload bundles itself and refuses a compressed one
 * ("CCOB") at the kernel's first launch (core/device/aql_code.cpp). Some ROCm toolchains compress
 * by default, so every target with HIP sources passes --no-offload-compress
 * (rad_hip_uncompressed, cmake/RadAddPlugin.cmake); this checks the result on the files the build
 * wrote, so a target that misses the flag fails here instead of at first launch.
 *
 * Only the .hip_fatbin section is read: the loader's own "CCOB" literal lives in .rodata. Files
 * that are not ELF, or have no such section, are passed over. Exit 0 when every section is
 * uncompressed, 1 naming each file that is not, 77 (ctest's skip) when no file had a section.
 */
#include <elf.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

/* Reads n bytes at off; false past the end. */
bool read_at(std::ifstream& in, uint64_t off, void* dst, size_t n) {
    in.clear();
    in.seekg((std::streamoff)off);
    return (bool)in.read(static_cast<char*>(dst), (std::streamsize)n);
}

/* The .hip_fatbin section of an ELF64 file, or false. Reads the headers and that section only:
 * the tools are hundreds of MB each. */
bool fatbin_section(std::ifstream& in, std::string* out) {
    Elf64_Ehdr eh;
    if (!read_at(in, 0, &eh, sizeof eh) || std::memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
        eh.e_ident[EI_CLASS] != ELFCLASS64 || eh.e_shoff == 0 || eh.e_shentsize != sizeof(Elf64_Shdr) ||
        eh.e_shstrndx >= eh.e_shnum)
        return false;
    std::vector<Elf64_Shdr> sh(eh.e_shnum);
    if (!read_at(in, eh.e_shoff, sh.data(), sh.size() * sizeof(Elf64_Shdr))) return false;
    std::string names(sh[eh.e_shstrndx].sh_size, '\0');
    if (!read_at(in, sh[eh.e_shstrndx].sh_offset, names.data(), names.size())) return false;
    for (const Elf64_Shdr& s : sh) {
        if (s.sh_type == SHT_NOBITS || s.sh_name >= names.size()) continue;
        if (std::strcmp(names.c_str() + s.sh_name, ".hip_fatbin") != 0) continue;
        out->assign(s.sh_size, '\0');
        return read_at(in, s.sh_offset, out->data(), out->size());
    }
    return false;
}

/* Walks clang offload bundles in .hip_fatbin without scanning inside code-object bytes. Returns
 * true if any bundle starts with the compressed "CCOB" magic. */
bool has_compressed_bundle(const std::string& sec) {
    static const char kMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
    const size_t n = sec.size();
    size_t pos = 0;
    while (pos < n) {
        while (pos < n && sec[pos] == '\0') ++pos;
        if (pos + 4 > n) break;
        if (std::memcmp(sec.data() + pos, "CCOB", 4) == 0) return true;
        if (pos + 32 <= n && std::memcmp(sec.data() + pos, kMagic, 24) == 0) {
            uint64_t count = 0;
            std::memcpy(&count, sec.data() + pos + 24, 8);
            size_t cur = pos + 32;
            size_t end = cur;
            bool ok = count > 0 && count <= 4096;
            for (uint64_t i = 0; ok && i < count; ++i) {
                if (cur + 24 > n) { ok = false; break; }
                uint64_t off = 0, sz = 0, id_len = 0;
                std::memcpy(&off, sec.data() + cur, 8);
                std::memcpy(&sz, sec.data() + cur + 8, 8);
                std::memcpy(&id_len, sec.data() + cur + 16, 8);
                cur += 24;
                if (id_len > n - cur) { ok = false; break; }
                cur += (size_t)id_len;
                if (off <= n - pos && sz <= (n - pos) - off && pos + (size_t)(off + sz) > end)
                    end = pos + (size_t)(off + sz);
            }
            if (ok && end > pos) {
                pos = end > cur ? end : cur;
                continue;
            }
        }
        /* Advance to next 4 KiB bundle alignment boundary if header was unrecognized. */
        pos = (pos + 4096) & ~size_t(4095);
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: offload_uncompressed_check DIR...\n");
        return 2;
    }
    int checked = 0, bad = 0;
    for (int a = 1; a < argc; ++a) {
        std::error_code ec;
        for (fs::recursive_directory_iterator it(argv[a], ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            std::ifstream in(it->path(), std::ios::binary);
            std::string sec;
            if (!in || !fatbin_section(in, &sec) || sec.empty()) continue;
            ++checked;
            if (has_compressed_bundle(sec)) {
                std::printf("  FAIL %s: its .hip_fatbin holds a compressed offload bundle (CCOB); "
                            "build its HIP sources with --no-offload-compress (rad_hip_uncompressed)\n",
                            it->path().c_str());
                ++bad;
            }
        }
        if (ec) {
            std::printf("  FAIL cannot read %s: %s\n", argv[a], ec.message().c_str());
            ++bad;
        }
    }
    std::printf("%d file(s) with GPU code checked, %d compressed\n", checked, bad);
    if (bad) return 1;
    return checked ? 0 : 77;
}
