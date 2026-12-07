/* fleet/caps_cache.cpp -- server.capabilities-cache (caps_cache.h). */
#include "fleet/caps_cache.h"
#include "fleet/config.h"
#include "rad_internal.h"
#include "util/json.h"

#include <sys/stat.h>

#include <cstdio>
#include <fstream>
#include <sstream>

namespace rad {
namespace fleet {

CapsCache::CapsCache(std::string path) : path_(std::move(path)) {
    if (path_.empty()) return;
    std::ifstream in(path_);
    if (!in) return;
    std::stringstream text;
    text << in.rdbuf();
    const Json j = Json::parse(text.str(), nullptr, false);
    if (!j.is_object()) {
        RAD_WARN("%s: not a capabilities cache; starting empty", path_.c_str());
        return;
    }
    for (const auto& [name, row] : j.items())
        if (row.is_object() && row.contains("identity") && row.contains("caps"))
            rows_[name] = { row.value("identity", std::string()), row.at("caps").dump() };
}

std::string CapsCache::identity(const ModelEntry& e) {
    struct stat st{};
    if (::stat(e.cfg.model.c_str(), &st) != 0) return std::string();
    Json id = Json::object();
    id["args"] = e.args;
    id["cards"] = e.cards;
    id["size"] = (int64_t)st.st_size;
    id["mtime_ns"] = (int64_t)st.st_mtim.tv_sec * 1000000000 + st.st_mtim.tv_nsec;
    return id.dump();
}

std::string CapsCache::recall(const ModelEntry& e) {
    if (path_.empty()) return std::string();
    const std::string id = identity(e);
    std::lock_guard<std::mutex> lk(mu_);
    current_[e.name] = id;
    const auto it = rows_.find(e.name);
    return !id.empty() && it != rows_.end() && it->second.identity == id ? it->second.caps
                                                                          : std::string();
}

void CapsCache::remember(const std::string& name, const std::string& caps) {
    if (path_.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    const auto id = current_.find(name);
    if (id == current_.end() || id->second.empty()) return;
    Row& row = rows_[name];
    if (row.identity == id->second && row.caps == caps) return;
    row = { id->second, caps };
    write_locked();
}

void CapsCache::write_locked() const {
    Json j = Json::object();
    for (const auto& [name, row] : rows_)
        j[name] = Json{ { "identity", row.identity }, { "caps", Json::parse(row.caps, nullptr, false) } };
    /* Written aside and renamed, so a crash leaves the old file or the new one. */
    const std::string tmp = path_ + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        out << j.dump();
        if (!out) {
            RAD_WARN("%s: could not write the capabilities cache", tmp.c_str());
            return;
        }
    }
    if (std::rename(tmp.c_str(), path_.c_str()) != 0)
        RAD_WARN("%s: could not replace the capabilities cache", path_.c_str());
}

}  /* namespace fleet */
}  /* namespace rad */
