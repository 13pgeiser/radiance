/* embed_q.h -- the device row exl3dense adds for op `embed_lookup_q`: the gather from a plain
 * fp8_e4m3 table with the scale as its own f32 tensor (our container's form, which libr4d's
 * affine-encoding row declines and libref serves on the host). */
#ifndef EXL3DENSE_EMBED_Q_H
#define EXL3DENSE_EMBED_Q_H

#include "rad_abi.h"

#define EXL3DENSE_EMBED_Q_OP "embed_lookup_q"

#ifdef __cplusplus
extern "C" {
#endif

int embed_q_launch(const RadArgs* a, RadStream stream);
int embed_q_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                   const int* sel, const RadTensor* pl, int n, RadLayout* out);

#ifdef __cplusplus
}
#endif

#endif
