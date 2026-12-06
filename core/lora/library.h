/* lora/library.h -- a generator's adapter files under --lora-dir: which names a request may use.
 * Read by the engine, which opens them, and by the front, which lists them for a model that is
 * not open. */
#pragma once
#include <set>
#include <string>

namespace rad {
namespace lora {

/* A file stem under the directory, possibly in a subdirectory, never leaving it. */
bool valid_name(const std::string& name);
/* The canonical path of `name`.safetensors inside `dir`, or empty when there is none. */
std::string discovered_path(const std::string& dir, const std::string& name);
/* Every adapter name in `dir` and its subdirectories. */
std::set<std::string> discovered_adapters(const std::string& dir);

}  /* namespace lora */
}  /* namespace rad */
