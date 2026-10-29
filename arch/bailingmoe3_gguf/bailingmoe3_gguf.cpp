/* bailingmoe3_gguf -- the GGUF variant of bailingmoe_v3: the same declaration and step, claiming
 * the ftype-25 (IQ4_NL) descriptor so a quantised GGUF converts and serves. As in hyv3_gguf, a
 * thin include over the family's implementation with the namespace and the quant redefined. */
#define bailingmoe_v3 bailingmoe3_gguf
#define BAILINGMOE_V3_QUANT "gguf_ftype_25"
#define BAILINGMOE_V3_PLUGIN "bailingmoe3_gguf"
#include "../bailingmoe_v3/bailingmoe_v3.cpp"
