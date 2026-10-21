/* lq_m2xfp.h -- the `m2xfp4` quantiser: M2XFP, a metadata-augmented Microscaling format
 * (arXiv 2601.19213), weight side only. lq_m2xfp.cpp says how it quantises and decodes.
 */
#pragma once
#include "rad_quant.h"

namespace lq {

/* The quantiser's table row, for lq_registry.cpp. */
const RadQuantizerInfo& m2xfp_info();

}  // namespace lq
