/* lora/library.cpp -- see library.h. */
#include "lora/library.h"
#include "rad_internal.h"

#include <cctype>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <vector>

namespace rad {
namespace lora {

bool valid_name(const std::string& n) {
    if (n.empty() || n.size() > 200 || n[0] == '/' || n[0] == '.') return false;
    if (n.find("..") != std::string::npos || n.find("//") != std::string::npos) return false;
    for (char c : n)
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.' || c == '/' ||
              c == ' ' || c == '(' || c == ')' || c == '+' || c == ','))
            return false;
    return true;
}

std::string discovered_path(const std::string& dir, const std::string& name) {
    if (dir.empty() || !valid_name(name)) return {};
    std::error_code ec;
    const auto root = std::filesystem::canonical(dir, ec);
    if (ec) return {};
    const auto file = std::filesystem::canonical(root / (name + ".safetensors"), ec);
    if (ec || !std::filesystem::is_regular_file(file, ec)) return {};
    const auto relative = file.lexically_relative(root);
    if (relative.empty() || *relative.begin() == "..") return {};
    return file.string();
}

std::map<std::string, std::string> discovered_adapters(const std::string& directory) {
    std::map<std::string, std::string> n;
    if (!directory.empty()) {
        /* Two levels: the directory and its subdirectories, as a UI's lora folder is laid out. */
        std::vector<std::string> dirs{ "" };
        for (size_t i = 0; i < dirs.size(); ++i) {
            const std::string rel = dirs[i];
            DIR* d = opendir((directory + "/" + rel).c_str());
            if (!d) continue;
            while (dirent* e = readdir(d)) {
                const std::string fn = e->d_name;
                if (fn.empty() || fn[0] == '.') continue;
                const std::string p = rel + fn;
                struct stat sb{};
                if (stat((directory + "/" + p).c_str(), &sb) != 0) continue;
                if (S_ISDIR(sb.st_mode)) { if (rel.empty()) dirs.push_back(p + "/"); continue; }
                const size_t k = fn.size();
                if (k > 12 && fn.compare(k - 12, 12, ".safetensors") == 0) {
                    const std::string stem = p.substr(0, p.size() - 12);
                    std::string path = discovered_path(directory, stem);
                    if (!path.empty()) n.emplace(stem, std::move(path));
                }
            }
            closedir(d);
        }
    }
    return n;
}

/* Read on every listing, as the directory is. */
static Json sidecar(const std::string& adapter) {
    constexpr uintmax_t max_bytes = 1 << 20;
    std::filesystem::path p(adapter);
    if (p.extension() != ".safetensors") return {};
    p.replace_extension(".metadata.json");
    std::error_code ec;
    const uintmax_t bytes = std::filesystem::file_size(p, ec);
    if (ec) return {};
    if (bytes > max_bytes) {
        RAD_WARN("lora: %s is over %ju bytes; listed without its metadata", p.c_str(), max_bytes);
        return {};
    }
    std::ostringstream text;
    text << std::ifstream(p).rdbuf();
    Json j = Json::parse(text.str(), nullptr, false);
    if (!j.is_object()) {
        RAD_WARN("lora: %s is not a JSON object; listed without its metadata", p.c_str());
        return {};
    }
    return j;
}

Json listing(const std::map<std::string, std::string>& adapters) {
    Json data = Json::array();
    for (const auto& [name, path] : adapters) {
        Json entry = { { "id", name }, { "object", "lora" } };
        if (Json metadata = sidecar(path); !metadata.is_null()) entry["metadata"] = std::move(metadata);
        data.push_back(std::move(entry));
    }
    return data;
}

}  /* namespace lora */
}  /* namespace rad */
