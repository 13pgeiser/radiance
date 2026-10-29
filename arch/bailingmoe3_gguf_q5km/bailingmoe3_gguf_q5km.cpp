/* bailingmoe3_gguf_q5km -- the Q5_K_M GGUF variant of bailingmoe_v3: the same declaration
 * and step, claiming the ftype-17 (Q5_K_M) descriptor so a Q5_K_M GGUF converts and
 * serves. As in bailingmoe3_gguf, a thin include over the family's implementation with the
 * namespace and the quant redefined. */
#define bailingmoe_v3 bailingmoe3_gguf_q5km
#define BAILINGMOE_V3_QUANT "gguf_ftype_17"
#define BAILINGMOE_V3_PLUGIN "bailingmoe3_gguf_q5km"
#include "../bailingmoe_v3/bailingmoe_v3.cpp"
