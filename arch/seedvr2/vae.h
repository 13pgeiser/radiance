// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_encoder.h"
#include "vae_decoder.h"

namespace seedvr2_vae {
// ctx->max_tok counts the patch rows of the pixel frames the encoder takes, `latent_tok` those of
// the latent frames the decoder takes: a clip's temporal upsampling regrows its 4n+1 frames.
static int declare_vae_bundle(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, int64_t latent_tok,
                              bool temporal, bool pack_rgb8 = true) {
    auto latent = *ctx;
    latent.max_tok = latent_tok;
    RAD_ARCH_TRY(seedvr2_vae_decoder_input::declare_decoder(b, &latent, temporal,
                                                         pack_rgb8 ? RAD_BUF_TRANSIENT : RAD_BUF_PERSIST));
    const int slot = rad_build_slot(ctx);
    const auto& decoder = seedvr2_vae_decoder_input::decoders[slot];
    // Encoder and sampler endpoints are separate BF16 grids with channels innermost.
    const auto encoded = decl_b(b, "dit.encoded_lq", RAD_BF16, {decoder.capacity, seedvr2_vae_decoder_input::latent_channels}, RAD_BUF_PERSIST);
    if (!encoded) return RAD_E_INVAL;
    RAD_ARCH_TRY(seedvr2_vae_encode::declare(b, meta, ctx, encoded, temporal));
    return pack_rgb8 ? seedvr2_vae_decoder_input::declare_rgb8(b, slot) : RAD_OK;
}

} // namespace seedvr2_vae
