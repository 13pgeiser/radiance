/* bailingmoe3_gguf_q6k -- the Q6_K GGUF variant of bailingmoe_v3: the same declaration
 * and step, claiming the ftype-18 (Q6_K) descriptor so a Q6_K GGUF converts and
 * serves. As in bailingmoe3_gguf, a thin include over the family's implementation with the
 * namespace and the quant redefined. */
#define bailingmoe_v3 bailingmoe3_gguf_q6k
#define BAILINGMOE_V3_QUANT "gguf_ftype_18"
#define BAILINGMOE_V3_PLUGIN "bailingmoe3_gguf_q6k"
#include "../bailingmoe_v3/bailingmoe_v3.cpp"
