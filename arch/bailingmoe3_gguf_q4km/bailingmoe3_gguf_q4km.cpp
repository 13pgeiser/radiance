/* bailingmoe3_gguf_q4km -- the Q4_K_M GGUF variant of bailingmoe_v3: the same declaration
 * and step, claiming the ftype-15 (Q4_K_M) descriptor so a Q4_K_M GGUF converts and
 * serves. As in bailingmoe3_gguf, a thin include over the family's implementation with the
 * namespace and the quant redefined. */
#define bailingmoe_v3 bailingmoe3_gguf_q4km
#define BAILINGMOE_V3_QUANT "gguf_ftype_15"
#define BAILINGMOE_V3_PLUGIN "bailingmoe3_gguf_q4km"
#include "../bailingmoe_v3/bailingmoe_v3.cpp"
