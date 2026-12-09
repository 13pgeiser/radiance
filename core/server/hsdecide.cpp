/* hsdecide.cpp -- stubs: the contract links; the prompt, the codes and the answers come next. */
#include "hsdecide.h"

namespace rad {
namespace server {

int hsdecide_codes(const ITokenizer& /*tok*/, std::vector<std::string>* out) {
    out->clear();
    return RAD_E_UNSUPPORTED;
}

ApiError hsdecide_overflow(const std::string& why) {
    ApiError e = err_bad("questions", why);
    e.code = "max_tokens_exceeded";
    return e;
}

int parse_hsdecide_request(const std::string& /*body*/, const ITokenizer& /*tok*/,
                           const OaiLimits& /*lim*/, const std::string& /*model_id*/,
                           const std::vector<std::string>& /*codes*/,
                           int64_t /*max_request_tokens*/, HsDecideRequest* out, ApiError* err) {
    *out = HsDecideRequest{};
    *err = err_internal("hsdecide is not implemented yet");
    return RAD_E_UNSUPPORTED;
}

int hsdecide_answer(const HsDecideQuestion& /*q*/, const std::vector<float>& /*logits*/,
                    json* /*out*/, ApiError* /*err*/) {
    return RAD_E_UNSUPPORTED;
}

}  /* namespace server */
}  /* namespace rad */
