/* lora/library.cpp -- see library.h. */
#include "lora/library.h"

#include <cctype>
#include <dirent.h>
#include <filesystem>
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

std::set<std::string> discovered_adapters(const std::string& directory) {
    std::set<std::string> n;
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
                    if (!discovered_path(directory, stem).empty()) n.insert(stem);
                }
            }
            closedir(d);
        }
    }
    return n;
}

}  /* namespace lora */
}  /* namespace rad */
