/* server_priv.h -- the Server's per-request state, shared by the units that serve requests
 * (server.cpp, speech.cpp). Not part of the server's interface: nothing outside core/server
 * includes it. */
#pragma once
#include "server.h"
#include "rad_internal.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rad {
namespace server {

/* ------------------------------------------------------------------ per-choice state */

struct Server::Generation {
    std::shared_ptr<Sink>         sink;
    std::unique_ptr<IDetokenizer> detok;
    std::unique_ptr<ReplyStream> delta;   /* chat streaming only, in the request's API shape */
    uint64_t    id = 0;
    int         index = 0;
    int         prompt_index = 0;
    std::string text;
    std::vector<LogprobEntry> logprobs;
    size_t      lp_sent = 0;         /* streaming: how many of `logprobs` a chunk already carried */
    /* The reply against its reasoning block, every token the sink delivers: what
     * completion_tokens_details.reasoning_tokens reports. */
    ReasoningCount think;
    Finish      finish = Finish::None;
    bool        closed = false;      /* the server has decided this choice is over */
    size_t      scanned = 0;         /* how far the stop-string scan has reached */
    /* OaiRequest::stops_after: where in `text` the reasoning block's closer ends (npos until it
     * has been generated) and how far the search for it has reached. */
    size_t      stops_floor = std::string::npos;
    size_t      closer_scanned = 0;
    size_t      stop_cut = std::string::npos;
    std::string stop_word;           /* the stop string at stop_cut, "" when the decoder cut it */
    size_t      emitted = 0;         /* streaming: text already handed to the delta stream */
    std::vector<int32_t> tokens;     /* llama-server's native shape: the ids generated */
    size_t      tokens_sent = 0;     /* ...and how many of them a stream chunk carried */
    int32_t     progress_sent = -1;  /* streaming: the prompt_progress last sent, -1 for none */
    bool        retired = false;     /* reap() has been said for this id, at most once */
};

struct Server::StreamState {
    OaiRequest              r;
    std::vector<Generation> gens;
    std::function<bool()>   peer_closed;
    bool opened = false;
    bool done_sent = false;
    bool released = false;
};

/* WHAT FAILED, for the client: the sentence the failing component gave, and the status. A failed
 * request always carries a status -- an engine that stopped carries the one that stopped it -- so
 * this never reads "ok". */
inline std::string engine_failure(const Sink& s) {
    const int st = s.status() < 0 ? s.status() : RAD_E_STATE;
    const char* why = s.why();
    return why ? fmt("the engine failed this request: %s (%s)", why, rad_strerror(st))
               : fmt("the engine failed this request: %s", rad_strerror(st));
}

}  /* namespace server */
}  /* namespace rad */
