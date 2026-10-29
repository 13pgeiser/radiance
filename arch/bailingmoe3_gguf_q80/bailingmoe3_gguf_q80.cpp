/* bailingmoe3_gguf_q80 -- the Q8_0 GGUF variant of bailingmoe_v3: the same declaration
 * and step, claiming the ftype-7 (Q8_0) descriptor so a Q8_0 GGUF converts and
 * serves. As in bailingmoe3_gguf, a thin include over the family's implementation with the
 * namespace and the quant redefined. */
#define bailingmoe_v3 bailingmoe3_gguf_q80
#define BAILINGMOE_V3_QUANT "gguf_ftype_7"
#define BAILINGMOE_V3_PLUGIN "bailingmoe3_gguf_q80"
#include "../bailingmoe_v3/bailingmoe_v3.cpp"
