// exl3i_nt_cb0.hip -- exl3i's dense linear, codebook mul1 (every rate): exl3i_nt.hip.h instantiated once.
#include "exl3i_nt.hip.h"

extern "C" int exl3i_launch_nt_mul1(const Exl3iGemm* a, int npw, void* stream) {
  return exl3i_launch_cb<0>(a, npw, stream);
}
