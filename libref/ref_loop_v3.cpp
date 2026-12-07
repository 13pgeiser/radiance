#include "ref_common.h"
#include "ref_ops.h"
#include <vector>
using namespace ref;

namespace {
float rounded(float x) { return bf16_to_f32(f32_to_bf16(x)); }
float at(const RadTensor& t, int64_t row, int64_t col, int64_t width) {
    return ldt(&t, rowoff(&t, row, width) + col * laststride(&t));
}
void put(const RadTensor& t, int64_t row, int64_t col, int64_t width, float x) {
    stt(&t, rowoff(&t, row, width) + col * laststride(&t), x);
}
float dot(const RadTensor& x, const RadTensor& w, int64_t m, int64_t n, int64_t K) {
    float v = 0;
    for (int64_t k = 0; k < K; ++k) v += at(x, m, k, K) * at(w, n, k, K);
    return v;
}
int check(const RadArgs* a, int count, int64_t M, int64_t N, int64_t K) {
    if (!have(a, count)) return RAD_E_INVAL;
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_SHAPE;
    return RAD_OK;
}
int badd(const RadTensor& mid, const RadTensor& w, const RadTensor& in, const RadTensor& out,
         int64_t M, int64_t N, int64_t K, const RadTensor* scale = nullptr) {
    if (numel(&mid) < M*K || numel(&w) < N*K || numel(&in) < M*N || numel(&out) < M*N ||
        (scale && numel(scale) < N)) return RAD_E_SHAPE;
    for (int64_t m=0; m<M; ++m) for (int64_t n=0; n<N; ++n) {
        float v = at(in,m,n,N);
        if (scale) v *= ldt(scale,n * laststride(scale));
        put(out,m,n,N,v + rounded(dot(mid,w,m,n,K)));
    }
    return RAD_OK;
}
int multi(const RadArgs* a, int count, bool is_b) {
    const int64_t K = p_int(a, "K", 0);
    int64_t ns[3] = { p_int(a, "N0", 0), p_int(a, "N1", 0), p_int(a, "N2", 0) };
    if (!have(a, is_b ? count * 4 : 1 + count * 2)) return RAD_E_INVAL;
    const int64_t M = rows_of(&a->t[0], K);
    if (M <= 0 || K <= 0) return RAD_E_SHAPE;
    for (int i = 0; i < count; ++i) {
        int64_t N = ns[i]; if (N <= 0) return RAD_E_SHAPE;
        if (is_b) { int rc = badd(a->t[i * 3], a->t[i * 3 + 1], a->t[i * 3 + 2], a->t[count * 3 + i], M, N, K); if (rc) return rc; }
        else {
            const RadTensor &x = a->t[0], &w = a->t[1 + i], &y = a->t[1 + count + i];
            if (numel(&x) < M * K || numel(&w) < N * K || numel(&y) < M * N) return RAD_E_SHAPE;
            for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n) put(y, m, n, N, dot(x, w, m, n, K));
        }
    }
    return RAD_OK;
}
}
int ref_loop_v3_lora_a2(const RadArgs* a, RadStream) { return multi(a, 2, false); }
int ref_loop_v3_lora_a3(const RadArgs* a, RadStream) { return multi(a, 3, false); }
int ref_loop_v3_lora_b2_add(const RadArgs* a, RadStream) { return multi(a, 2, true); }
int ref_loop_v3_lora_b3_add(const RadArgs* a, RadStream) { return multi(a, 3, true); }
int ref_loop_v3_lora_b_add(const RadArgs* a, RadStream) {
    int64_t N = p_int(a, "N", 0), K = p_int(a, "K", 0);
    if (!have(a, 4)) return RAD_E_INVAL;
    int64_t M = rows_of(&a->t[0], K);
    int rc = check(a, 4, M, N, K);
    return rc ? rc : badd(a->t[0], a->t[1], a->t[2], a->t[3], M, N, K);
}
int ref_loop_v3_mixer_apply(const RadArgs* a, RadStream) {
    int64_t N = p_int(a, "N", 0), K = p_int(a, "K", 0);
    if (!have(a, 5)) return RAD_E_INVAL;
    int64_t M = rows_of(&a->t[0], K);
    int rc = check(a, 5, M, N, K);
    return rc ? rc : badd(a->t[0], a->t[1], a->t[2], a->t[4], M, N, K, &a->t[3]);
}
int ref_loop_v3_entry_a_sum(const RadArgs* a, RadStream) {
    int64_t N = p_int(a, "N", 0), K = p_int(a, "K", 0);
    if (!have(a, 5)) return RAD_E_INVAL;
    int64_t M = rows_of(&a->t[0], K);
    int rc = check(a, 5, M, N, K); if (rc) return rc;
    if (numel(&a->t[0]) < M * K || numel(&a->t[1]) < N * K || numel(&a->t[2]) < M * K || numel(&a->t[3]) < N * K || numel(&a->t[4]) < M * N) return RAD_E_SHAPE;
    for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n)
        put(a->t[4], m, n, N, dot(a->t[0], a->t[1], m, n, K) + dot(a->t[2], a->t[3], m, n, K));
    return RAD_OK;
}
int ref_loop_v3_lora_ab_add(const RadArgs* a, RadStream) {
    int64_t N = p_int(a, "N", 0), K = p_int(a, "K", 0);
    if (!have(a, 5)) return RAD_E_INVAL;
    int64_t M = rows_of(&a->t[0], K);
    int rc = check(a, 5, M, N, K); if (rc) return rc;
    if (numel(&a->t[0]) < M * K || numel(&a->t[1]) < 16 * K || numel(&a->t[2]) < N * 16 || numel(&a->t[3]) < M * N || numel(&a->t[4]) < M * N) return RAD_E_SHAPE;
    std::vector<float> mid((size_t)M * 16);
    for (int64_t m = 0; m < M; ++m) for (int r = 0; r < 16; ++r) mid[m * 16 + r] = rounded(dot(a->t[0], a->t[1], m, r, K));
    for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n) {
        float d = 0; for (int r = 0; r < 16; ++r) d += mid[m * 16 + r] * at(a->t[2], n, r, 16);
        put(a->t[4], m, n, N, at(a->t[3], m, n, N) + rounded(d));
    }
    return RAD_OK;
}
int ref_loop_v3_grouped_rmsnorm(const RadArgs* a, RadStream) {
    const int64_t hc = p_int(a, "hc", 0), d = p_int(a, "d", 0), n = hc * d;
    if (!have(a, 3) || n <= 0) return have(a, 3) ? RAD_E_SHAPE : RAD_E_INVAL;
    const int64_t M = rows_of(&a->t[0], n);
    int rc = check(a, 3, M, hc, d); if (rc) return rc;
    if (numel(&a->t[0]) < M * n || numel(&a->t[1]) < n || numel(&a->t[2]) < M * n) return RAD_E_SHAPE;
    float eps = p_f32(a, "eps", 1e-6f);
    for (int64_t m = 0; m < M; ++m) for (int64_t h = 0; h < hc; ++h) {
        float sum = 0; for (int64_t j = 0; j < d; ++j) { float x = at(a->t[0], m, h * d + j, n); sum += x * x; }
        float inv = 1.f / std::sqrt(sum / (float)d + eps);
        for (int64_t j = 0; j < d; ++j) put(a->t[2], m, h * d + j, n, at(a->t[0], m, h * d + j, n) * inv * ldt(&a->t[1], (h * d + j) * laststride(&a->t[1])));
    }
    return RAD_OK;
}
int ref_loop_v3_entry_prep(const RadArgs* a, RadStream) {
    const int64_t hc = p_int(a, "hc", 0), d = p_int(a, "d", 0), n = hc * d;
    if (!have(a, 8) || n <= 0) return have(a, 8) ? RAD_E_SHAPE : RAD_E_INVAL;
    const int64_t M = rows_of(&a->t[0], n);
    int rc = check(a, 8, M, hc, d); if (rc) return rc;
    for (int i = 0; i < 8; ++i) if (numel(&a->t[i]) < ((i == 2 || i == 3 || i == 4) ? n : M * n)) return RAD_E_SHAPE;
    float eps = p_f32(a, "eps", 1e-6f); bool match = p_int(a, "rms_match_ns", 0) != 0;
    std::vector<float> av((size_t)d), sv((size_t)d), nv((size_t)d);
    for (int64_t m = 0; m < M; ++m) for (int64_t h = 0; h < hc; ++h) {
        float sa = 0, ss = 0, sn = 0;
        for (int64_t j = 0; j < d; ++j) { av[j] = at(a->t[0], m, h * d + j, n); sv[j] = at(a->t[1], m, h * d + j, n); sa += av[j] * av[j]; ss += sv[j] * sv[j]; }
        float ra = std::sqrt(sa / (float)d + eps), is = 1.f / std::sqrt(ss / (float)d + eps);
        for (int64_t j = 0; j < d; ++j) {
            int64_t i = h * d + j; float na = av[j] / ra * ldt(&a->t[2], i * laststride(&a->t[2]));
            nv[j] = sv[j] * is * ldt(&a->t[3], i * laststride(&a->t[3])); sn += nv[j] * nv[j];
            put(a->t[5], m, i, n, na); put(a->t[6], m, i, n, nv[j]);
        }
        float scale = match ? ra / std::sqrt(sn / (float)d + eps) : ra;
        for (int64_t j = 0; j < d; ++j) { int64_t i = h * d + j; float g = ldt(&a->t[4], i * laststride(&a->t[4])); put(a->t[7], m, i, n, av[j] + g * (nv[j] * scale - av[j])); }
    }
    return RAD_OK;
}
int ref_router_gemm_lora_topk_scatter(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 11) return RAD_E_INVAL;
    bool gb = a->t[2].data != nullptr, gate = a->n_t > 11 && a->t[11].data != nullptr;
    if (gb != gate) return RAD_E_INVAL;
    for (int i : {0, 1, 3, 4, 5, 6, 7, 8, 9, 10}) if (!a->t[i].data) return RAD_E_INVAL;
    int64_t K = p_int(a, "K", 0), ne = p_int(a, "n_expert", 0), R = p_int(a, "R", 0), nl = p_int(a, "n_local", ne), k = p_int(a, "top_k", 0);
    int64_t M = rows_of(&a->t[0], K);
    if (M <= 0 || K <= 0 || ne <= 0 || R <= 0 || nl <= 0 || nl > ne || k <= 0 || k > ne) return RAD_E_SHAPE;
    const char* dt=p_str(a,"dtype","bf16");
    const RadTensor ts[]={a->t[0],a->t[1],a->t[5]}; const RadParam ps[]={RAD_INT("N",ne),RAD_INT("K",K),RAD_STR("dtype",dt)};
    const RadArgs ga{ts,3,ps,3,nullptr,0,nullptr,a->rank,a->world_size}; int rc=ref_gemm_nt(&ga,s); if(rc) return rc;
    if(numel(&a->t[3])<M*R || numel(&a->t[4])<ne*R || numel(&a->t[5])<M*ne) return RAD_E_SHAPE;
    for(int64_t m=0;m<M;++m) for(int64_t n=0;n<ne;++n) put(a->t[5],m,n,ne,at(a->t[5],m,n,ne)+rounded(dot(a->t[3],a->t[4],m,n,R)));
    if(gate) { const RadTensor gt[]={a->t[0],a->t[2],a->t[11]}; const RadParam gp[]={RAD_INT("N",1),RAD_INT("K",K),RAD_STR("dtype",dt)}; const RadArgs g{gt,3,gp,3,nullptr,0,nullptr,a->rank,a->world_size}; rc=ref_gemm_nt(&g,s); if(rc) return rc; }
    const RadTensor top[]={a->t[5],a->t[6],a->t[7],a->t[8],a->t[9],a->t[10]}; const RadArgs ta{top,6,a->p,a->n_p,nullptr,0,nullptr,a->rank,a->world_size};
    return ref_router_topk_scatter(&ta,s);
}
