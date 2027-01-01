// engine-casc3: Nemotron-Labs-Cascade-3-30B-A3B on 2x Tesla P100 (sm_60).
// Correctness-first v1: decode-style token step (prompt processed token by
// token), packed weights stay packed on GPU, activations staged through host
// pinned buffers between cards. Placement: layer home = layer%2 for
// mamba/attention/shared/router; routed experts split 64/64 by expert index;
// lm_head split by vocab halves; embeddings host-resident (row dequant on CPU).
// MTP draft head implemented (draft tokens printed with --mtp-test); batched
// verification is a follow-up — generation always follows trunk logits.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <vector>
#include "st_loader.hpp"
#include "kernels.cuh"

#define CK(x) do { cudaError_t e = (x); if (e) { std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

__global__ void k_f32_to_half(const float* in, __half* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}
__global__ void k_zero(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

struct QMat {
    int dev = 0, kind = 0, bits = 8;  // kind 0=U32, 1=U8-packed
    int rows = 0, cols = 0, pw = 0;
    const void* packed = nullptr;    // device
    const uint16_t* scales = nullptr;
    const uint16_t* biases = nullptr;
};

struct Engine {
    st::Store store;
    st::Json cfg;
    int H = 2688, LAYERS = 52, VOCAB = 131072, HEADS = 32, KVH = 2, HD = 128;
    int MH = 64, MHD = 64, NSTATE = 128, NGROUP = 8, DIN = 4096, CONVD = 6144;
    int NEXP = 128, TOPK = 6, EPSI = 1856, SHI = 3712;
    float eps = 1e-5f, routed_scaling = 2.5f;
    int ctx = 524288;
    std::vector<std::string> block_type;  // "mamba"|"attention"|"moe"|"mlp"
    std::unordered_map<std::string, QMat> qm;          // logical name -> device mat (experts: name#e)
    std::unordered_map<std::string, void*> plain;      // bf16 vec device ptrs (uint16_t*)
    std::unordered_map<std::string, float*> plainf;    // f32 device ptrs
    // per-card buffers
    struct Card {
        cudaStream_t stream;
        float *x, *res, *h, *proj, *bc, *y, *gatebuf, *q, *k, *v, *attn, *up, *dn, *acc, *score, *logits;
        int logits_rows = 0;
    };
    Card card[2];
    // per-layer state
    struct LayerState {
        float* ssm = nullptr;     // fp32 [MH][MHD][NSTATE]
        float* convhist = nullptr; // fp32 [3][CONVD]
        __half *Kc = nullptr, *Vc = nullptr;  // [ctx][KVH][HD]
    };
    std::vector<LayerState> lstate;
    float* emb_row_host = nullptr;
    int pos = 0;
    std::mt19937 rng{1234};

    void setdev(int d) { CK(cudaSetDevice(d)); }
    cudaStream_t stream(int d) { return card[d].stream; }

    // ---- upload helpers -------------------------------------------------
    void* dupload(const void* src, size_t bytes, int dev) {
        setdev(dev);
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes + 256));
        CK(cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, stream(dev)));
        return p;
    }
    QMat upload_q(const std::string& logical, int dev, int expert = -1,
                  int row0 = 0, int row1 = -1) {
        const st::Tensor& w = store.need(logical + ".weight");
        const st::Tensor& sc = store.need(logical + ".scales");
        const st::Tensor& bi = store.need(logical + ".biases");
        QMat m;
        m.dev = dev;
        int64_t out_dim, pw;
        const uint8_t* wptr;
        const uint8_t* sptr;
        const uint8_t* bptr;
        if (w.shape.size() == 3) {  // fused experts [E, out, pw]
            out_dim = w.shape[1];
            pw = w.shape[2];
            size_t slab = (size_t)out_dim * pw;
            wptr = w.ptr + (size_t)expert * slab * (w.dtype == st::DT_U32 ? 4 : 1);
            sptr = sc.ptr + (size_t)expert * out_dim * (sc.numel() / (sc.shape[0] * sc.shape[1])) * 2;
            bptr = bi.ptr + (size_t)expert * out_dim * (bi.numel() / (bi.shape[0] * bi.shape[1])) * 2;
            m.rows = (int)out_dim;
        } else {
            out_dim = w.shape[0];
            pw = w.shape[1];
            int64_t ng = sc.numel() / sc.shape[0];
            wptr = w.ptr + (size_t)row0 * pw * (w.dtype == st::DT_U32 ? 4 : 1);
            sptr = sc.ptr + (size_t)row0 * ng * 2;
            bptr = bi.ptr + (size_t)row0 * ng * 2;
            m.rows = (row1 < 0 ? (int)out_dim : row1 - row0);
        }
        m.cols = (int)(sc.shape.back() * 64);
        m.pw = (int)pw;
        if (w.dtype == st::DT_U32) {
            m.kind = 0;
            m.bits = (int)(pw * 32 / m.cols);
            m.packed = dupload(wptr, (size_t)m.rows * pw * 4, dev);
        } else {
            m.kind = 1;
            m.bits = (int)(pw * 8 / m.cols);
            m.packed = dupload(wptr, (size_t)m.rows * pw, dev);
        }
        int64_t ng = sc.shape.back();
        size_t soff = (w.shape.size() == 3) ? (size_t)expert * m.rows * ng * 2 : (size_t)row0 * ng * 2;
        (void)sptr; (void)bptr;
        const uint8_t* sp = (w.shape.size() == 3) ? sc.ptr + soff : sc.ptr + (size_t)row0 * ng * 2;
        const uint8_t* bp = (w.shape.size() == 3) ? bi.ptr + soff : bi.ptr + (size_t)row0 * ng * 2;
        m.scales = (const uint16_t*)dupload(sp, (size_t)m.rows * ng * 2, dev);
        m.biases = (const uint16_t*)dupload(bp, (size_t)m.rows * ng * 2, dev);
        std::string key = logical + (expert >= 0 ? "#" + std::to_string(expert) : "");
        if (row0 > 0 || row1 >= 0) key += "@" + std::to_string(row0);
        qm[key] = m;
        return m;
    }
    const QMat& q(const std::string& logical, int expert = -1) {
        std::string key = logical + (expert >= 0 ? "#" + std::to_string(expert) : "");
        auto it = qm.find(key);
        if (it == qm.end()) { std::fprintf(stderr, "missing QMat %s\n", key.c_str()); std::exit(1); }
        return it->second;
    }
    uint16_t* plain_bf16(const std::string& name, int dev) {
        std::string key = name + "@" + std::to_string(dev);
        auto it = plain.find(key);
        if (it != plain.end()) return (uint16_t*)it->second;
        const st::Tensor& t = store.need(name);
        uint16_t* p = (uint16_t*)dupload(t.ptr, t.nbytes, dev);
        plain[key] = p;
        return p;
    }
    float* plain_f32(const std::string& name, int dev, bool from_bf16 = true) {
        auto it = plainf.find(name);
        if (it != plainf.end()) return it->second;
        const st::Tensor& t = store.need(name);
        std::vector<float> host((size_t)t.numel());
        for (int64_t i = 0; i < t.numel(); i++) host[(size_t)i] = st::elem_f32(t.ptr, t.dtype, i);
        (void)from_bf16;
        float* p = (float*)dupload(host.data(), host.size() * 4, dev);
        plainf[name] = p;
        return p;
    }

    void load(const std::string& dir) {
        store.load_dir(dir);
        cfg = st::parse_json_file(dir + "/config.json");
        if (cfg.type != st::Json::Obj) {
            std::fprintf(stderr, "casc3: %s/config.json is not a JSON object\n", dir.c_str());
            std::exit(1);
        }
        auto gi = [&](const char* k, int d) -> int {
            const st::Json* j = cfg.get(k);
            if (!j || j->type != st::Json::Num) return d;
            if (j->num > 4.0e9 || j->num < -4.0e9) return -1;  // rejected by _validate below
            return (int)(long long)j->num;
        };
        H = gi("hidden_size", H);
        LAYERS = gi("num_hidden_layers", LAYERS);
        VOCAB = gi("vocab_size", VOCAB);
        HEADS = gi("num_attention_heads", HEADS);
        KVH = gi("num_key_value_heads", KVH);
        HD = gi("head_dim", HD);
        MH = gi("mamba_num_heads", MH);
        MHD = gi("mamba_head_dim", MHD);
        NSTATE = gi("ssm_state_size", NSTATE);
        NGROUP = gi("n_groups", NGROUP);
        EPSI = gi("moe_intermediate_size", EPSI);
        SHI = gi("moe_shared_expert_intermediate_size", SHI);
        NEXP = gi("n_routed_experts", NEXP);
        TOPK = gi("num_experts_per_tok", TOPK);
        eps = (float)(cfg.get("layer_norm_epsilon") ? cfg.get("layer_norm_epsilon")->f64(1e-5) : 1e-5);
        const st::Json* rs = cfg.get("routed_scaling_factor");
        routed_scaling = rs ? (float)rs->f64(1.0) : 1.0f;
        // Validate config dims (positive, bounded, divisible, product caps)
        // before any product/allocation below -- mirrors Python _validate.
        {
            auto badcfg = [&](const char* what, long long v) {
                std::fprintf(stderr, "casc3: invalid config %s=%lld\n", what, v);
                std::exit(1);
            };
            struct { const char* name; int* p; int cap; } dims[] = {
                {"hidden_size", &H, 1000000}, {"num_hidden_layers", &LAYERS, 4096},
                {"vocab_size", &VOCAB, 10000000}, {"num_attention_heads", &HEADS, 65536},
                {"num_key_value_heads", &KVH, 65536}, {"head_dim", &HD, 1000000},
                {"mamba_num_heads", &MH, 1000000}, {"mamba_head_dim", &MHD, 1000000},
                {"ssm_state_size", &NSTATE, 1000000}, {"n_groups", &NGROUP, 1000000},
                {"moe_intermediate_size", &EPSI, 100000000},
                {"moe_shared_expert_intermediate_size", &SHI, 100000000},
                {"n_routed_experts", &NEXP, 1000000}, {"num_experts_per_tok", &TOPK, 1000000},
            };
            for (auto& d : dims)
                if (*d.p <= 0 || *d.p > d.cap) badcfg(d.name, *d.p);
            if (H % HEADS || HEADS % KVH) badcfg("heads divisibility", HEADS);
            if (MH % NGROUP) badcfg("n_groups divisibility", NGROUP);
            if (TOPK > NEXP) badcfg("num_experts_per_tok", TOPK);
            if ((long long)HEADS * HD > 10000000LL) badcfg("heads*head_dim", (long long)HEADS * HD);
            if ((long long)MH * MHD > 10000000LL ||
                (long long)MH * MHD + 2LL * NGROUP * NSTATE > 10000000LL)
                badcfg("mamba dims product", (long long)MH * MHD);
            if ((long long)LAYERS * MH * MHD > 1000000000LL)
                badcfg("layers*mamba product", (long long)LAYERS * MH * MHD);
        }
        DIN = MH * MHD;
        CONVD = DIN + 2 * NGROUP * NSTATE;
        std::string pat;
        if (const st::Json* j = cfg.get("hybrid_override_pattern")) pat = j->s;
        block_type.clear();
        for (char ch : pat)
            block_type.push_back(ch == 'M' ? "mamba" : ch == '*' ? "attention" : ch == '-' ? "mlp" : "moe");
        if ((int)block_type.size() != LAYERS) block_type.assign(LAYERS, "moe");
        // devices
        int ndev = 0;
        CK(cudaGetDeviceCount(&ndev));
        if (ndev < 2) { std::fprintf(stderr, "need 2 GPUs, found %d\n", ndev); std::exit(1); }
        for (int d = 0; d < 2; d++) {
            setdev(d);
            CK(cudaStreamCreate(&card[d].stream));
            auto A = [&](float*& p, size_t n) { CK(cudaMalloc(&p, n * 4)); };
            auto& c = card[d];
            A(c.x, H); A(c.res, H); A(c.h, H); A(c.acc, H); A(c.proj, DIN + CONVD + MH);
            A(c.bc, CONVD); A(c.y, DIN); A(c.gatebuf, DIN);
            A(c.q, HEADS * HD); A(c.k, KVH * HD); A(c.v, KVH * HD); A(c.attn, HEADS * HD);
            A(c.up, SHI); A(c.dn, H); A(c.score, (size_t)HEADS * ctx);
            A(c.logits, VOCAB / 2);
            c.logits_rows = VOCAB / 2;
        }
        lstate.assign(LAYERS, LayerState());
        // uploads
        for (int li = 0; li < LAYERS; li++) {
            int home = li & 1;
            std::string p = "backbone.layers." + std::to_string(li);
            std::string mx = p + ".mixer";
            plain_bf16(p + ".norm.weight", home);
            const std::string& t = block_type[li];
            if (t == "mamba") {
                upload_q(mx + ".in_proj", home);
                upload_q(mx + ".out_proj", home);
                plain_bf16(mx + ".norm.weight", home);
                plain_f32(mx + ".dt_bias", home);
                plain_f32(mx + ".A_log", home);
                plain_f32(mx + ".D", home);
                plain_f32(mx + ".conv1d.bias", home);
                // conv weight -> f32 [C][4] (both stage layouts flatten the same)
                const st::Tensor& cw = store.need(mx + ".conv1d.weight");
                std::vector<float> host((size_t)cw.numel());
                for (int64_t i = 0; i < cw.numel(); i++) host[(size_t)i] = st::elem_f32(cw.ptr, cw.dtype, i);
                std::string key = mx + ".conv1d.weightf";
                plainf[key] = (float*)dupload(host.data(), host.size() * 4, home);
                setdev(home);
                CK(cudaMalloc(&lstate[li].ssm, (size_t)MH * MHD * NSTATE * 4));
                CK(cudaMemsetAsync(lstate[li].ssm, 0, (size_t)MH * MHD * NSTATE * 4, stream(home)));
                CK(cudaMalloc(&lstate[li].convhist, (size_t)3 * CONVD * 4));
                CK(cudaMemsetAsync(lstate[li].convhist, 0, (size_t)3 * CONVD * 4, stream(home)));
            } else if (t == "attention") {
                upload_q(mx + ".q_proj", home);
                upload_q(mx + ".k_proj", home);
                upload_q(mx + ".v_proj", home);
                upload_q(mx + ".o_proj", home);
                setdev(home);
                CK(cudaMalloc(&lstate[li].Kc, (size_t)ctx * KVH * HD * 2));
                CK(cudaMalloc(&lstate[li].Vc, (size_t)ctx * KVH * HD * 2));
            } else if (t == "mlp") {
                upload_q(mx + ".shared_experts.up_proj", home);
                upload_q(mx + ".shared_experts.down_proj", home);
            } else {  // moe
                upload_q(mx + ".shared_experts.up_proj", home);
                upload_q(mx + ".shared_experts.down_proj", home);
                for (int e = 0; e < NEXP; e++) {
                    int dev = e < NEXP / 2 ? 0 : 1;
                    upload_q(mx + ".switch_mlp.fc1", dev, e);
                    upload_q(mx + ".switch_mlp.fc2", dev, e);
                }
            }
            if (li % 8 == 7) std::fprintf(stderr, "uploaded %d/%d layers\n", li + 1, LAYERS);
        }
        plain_bf16("backbone.norm_f.weight", 0);
        plain_bf16("backbone.norm_f.weight", 1);
        // lm_head halves
        upload_q("lm_head", 0, -1, 0, VOCAB / 2);
        upload_q("lm_head", 1, -1, VOCAB / 2, VOCAB);
        // MTP (optional but present in stage-1 / stage-2 trees)
        if (store.has("mtp.layers.0.eh_proj.weight")) {
            upload_q("mtp.layers.0.eh_proj", 0);
            upload_q("mtp.layers.0.mixer.q_proj", 0);
            upload_q("mtp.layers.0.mixer.k_proj", 0);
            upload_q("mtp.layers.0.mixer.v_proj", 0);
            upload_q("mtp.layers.0.mixer.o_proj", 0);
            upload_q("mtp.layers.1.mixer.shared_experts.up_proj", 0);
            upload_q("mtp.layers.1.mixer.shared_experts.down_proj", 0);
            for (int e = 0; e < NEXP; e++) {
                int dev = e < NEXP / 2 ? 0 : 1;
                upload_q("mtp.layers.1.mixer.switch_mlp.fc1", dev, e);
                upload_q("mtp.layers.1.mixer.switch_mlp.fc2", dev, e);
            }
            plain_bf16("mtp.layers.0.enorm.weight", 0);
            plain_bf16("mtp.layers.0.hnorm.weight", 0);
            plain_bf16("mtp.layers.0.norm.weight", 0);
            plain_bf16("mtp.layers.1.norm.weight", 0);
            plain_bf16("mtp.layers.1.final_layernorm.weight", 0);
            plain_bf16("mtp.layers.1.mixer.gate.weight", 0);
        }
        for (int d = 0; d < 2; d++) { setdev(d); CK(cudaStreamSynchronize(stream(d))); }
        emb_row_host = (float*)std::malloc(H * 4);
        std::fprintf(stderr, "casc3: loaded %d layers, ctx=%d\n", LAYERS, ctx);
    }

    // ---- host-side pieces ----------------------------------------------
    float* embed_row(int token) {
        const st::Tensor& w = store.need("backbone.embeddings.weight");
        const st::Tensor& s = store.need("backbone.embeddings.scales");
        const st::Tensor& b = store.need("backbone.embeddings.biases");
        if (!st::dequant_row(w, s, b, token, emb_row_host, H)) {
            std::fprintf(stderr, "casc3: embedding dequant failed for token %lld\n",
                         (long long)token);
            std::exit(1);
        }
        return emb_row_host;
    }
    // router on CPU (bf16 gate in mmap)
    int router(const float* x, const std::string& prefix, int* idx, float* wts) {
        const st::Tensor& g = store.need(prefix + ".gate.weight");
        const st::Tensor& cb = store.need(prefix + ".gate.e_score_correction_bias");
        std::vector<float> scores(NEXP);
        for (int e = 0; e < NEXP; e++) {
            float acc = 0.0f;
            const uint8_t* row = g.ptr + (size_t)e * H * 2;
            for (int i = 0; i < H; i++) {
                uint16_t v; std::memcpy(&v, row + 2 * i, 2);
                acc += st::bf16_to_f32(v) * x[i];
            }
            scores[e] = 1.0f / (1.0f + std::exp(-acc));
        }
        std::vector<int> order(NEXP);
        for (int i = 0; i < NEXP; i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            float ca, cbv;
            std::memcpy(&ca, cb.ptr + 4 * a, 4);
            std::memcpy(&cbv, cb.ptr + 4 * b, 4);
            return scores[a] + ca > scores[b] + cbv;
        });
        float sum = 0.0f;
        for (int j = 0; j < TOPK; j++) { idx[j] = order[j]; wts[j] = scores[order[j]]; sum += wts[j]; }
        for (int j = 0; j < TOPK; j++) wts[j] = wts[j] / (sum + 1e-20f) * routed_scaling;
        return TOPK;
    }

    // ---- device helpers --------------------------------------------------
    void gemv(const QMat& m, const float* x, float* y) {
        setdev(m.dev);
        launch_gemv_q(m.packed, m.scales, m.biases, x, y, m.rows, m.cols, m.pw, m.bits, m.kind, stream(m.dev));
    }
    void to_dev(int dev, float* dst, const float* host, int n) {
        setdev(dev);
        CK(cudaMemcpyAsync(dst, host, n * 4, cudaMemcpyHostToDevice, stream(dev)));
    }
    void to_host(int dev, float* host, const float* src, int n) {
        setdev(dev);
        CK(cudaStreamSynchronize(stream(dev)));
        CK(cudaMemcpy(host, src, n * 4, cudaMemcpyDeviceToHost));
    }
    void rms(int dev, const float* x, float* y, const uint16_t* w, int cols, int group = -1) {
        setdev(dev);
        int g = group < 0 ? cols : group;
        k_rmsnorm<<<cols / g, 256, 0, stream(dev)>>>(x, w, y, g, eps);
    }

    // MoE for one token; xh = normalized input (host), returns delta on host (out_delta, H floats, zeroed by caller addition).
    void moe_delta(const std::string& mx, const float* xh, float* out_delta) {
        int idx[64];
        float wts[64];
        router(xh, mx, idx, wts);
        // shared expert on card 0..1 chosen by caller placement: find its dev from qm
        const QMat& sup = q(mx + ".shared_experts.up_proj");
        const QMat& sdn = q(mx + ".shared_experts.down_proj");
        int sdev = sup.dev;
        setdev(sdev);
        to_dev(sdev, card[sdev].h, xh, H);
        gemv(sup, card[sdev].h, card[sdev].up);
        k_relu2<<<(SHI + 255) / 256, 256, 0, stream(sdev)>>>(card[sdev].up, SHI);
        gemv(sdn, card[sdev].up, card[sdev].dn);
        to_host(sdev, out_delta, card[sdev].dn, H);
        // routed experts grouped by owner
        for (int own = 0; own < 2; own++) {
            bool any = false;
            for (int j = 0; j < TOPK; j++) if ((idx[j] < NEXP / 2 ? 0 : 1) == own) any = true;
            if (!any) continue;
            setdev(own);
            to_dev(own, card[own].h, xh, H);
            CK(cudaMemsetAsync(card[own].acc, 0, H * 4, stream(own)));
            for (int j = 0; j < TOPK; j++) {
                int e = idx[j];
                if ((e < NEXP / 2 ? 0 : 1) != own) continue;
                const QMat& fc1 = q(mx + ".switch_mlp.fc1", e);
                const QMat& fc2 = q(mx + ".switch_mlp.fc2", e);
                gemv(fc1, card[own].h, card[own].up);
                k_relu2<<<(EPSI + 255) / 256, 256, 0, stream(own)>>>(card[own].up, EPSI);
                gemv(fc2, card[own].up, card[own].dn);
                k_axpy<<<(H + 255) / 256, 256, 0, stream(own)>>>(card[own].acc, card[own].dn, wts[j], H);
            }
            std::vector<float> part(H);
            to_host(own, part.data(), card[own].acc, H);
            for (int i = 0; i < H; i++) out_delta[i] += part[i];
        }
    }

    // One token step. Returns argmax token (temp==0) and optionally samples.
    // hidden_out (host, H) receives post-norm_f hidden at this position.
    int step_token(int token, float temp, float* hidden_out, float* logits_host /*VOCAB or null*/) {
        std::vector<float> xhost(emb_row_host ? H : H);
        std::memcpy(xhost.data(), embed_row(token), H * 4);
        std::vector<float> delta(H);
        for (int li = 0; li < LAYERS; li++) {
            int home = li & 1;
            std::string p = "backbone.layers." + std::to_string(li);
            std::string mx = p + ".mixer";
            setdev(home);
            to_dev(home, card[home].x, xhost.data(), H);
            CK(cudaMemcpyAsync(card[home].res, card[home].x, H * 4, cudaMemcpyDeviceToDevice, stream(home)));
            rms(home, card[home].x, card[home].h, plain_bf16(p + ".norm.weight", home), H);
            const std::string& t = block_type[li];
            if (t == "mamba") {
                gemv(q(mx + ".in_proj"), card[home].h, card[home].proj);
                float* gate = card[home].proj;
                float* bc = card[home].proj + DIN;
                float* dtraw = bc + CONVD;
                float* cw = plainf[mx + ".conv1d.weightf"];
                float* cbias = plainf[mx + ".conv1d.bias"];
                k_conv_silu<<<(CONVD + 255) / 256, 256, 0, stream(home)>>>(
                    cw, cbias, bc, lstate[li].convhist, card[home].bc, CONVD);
                k_hist_shift<<<(CONVD + 255) / 256, 256, 0, stream(home)>>>(
                    lstate[li].convhist, bc, CONVD);
                k_mamba_step<<<MH, MHD, 0, stream(home)>>>(
                    card[home].bc, card[home].bc + DIN, card[home].bc + DIN + NGROUP * NSTATE,
                    dtraw, plainf[mx + ".dt_bias"], plainf[mx + ".A_log"], plainf[mx + ".D"],
                    lstate[li].ssm, card[home].y, MH, MHD, NSTATE, NGROUP);
                int gsz = DIN / NGROUP;
                setdev(home);
                k_gated_rmsnorm<<<DIN / gsz, 256, 0, stream(home)>>>(
                    card[home].y, gate, plain_bf16(mx + ".norm.weight", home), card[home].h, gsz, eps);
                gemv(q(mx + ".out_proj"), card[home].h, card[home].dn);
                k_add<<<(H + 255) / 256, 256, 0, stream(home)>>>(card[home].res, card[home].dn, H);
                to_host(home, xhost.data(), card[home].res, H);
            } else if (t == "attention") {
                gemv(q(mx + ".q_proj"), card[home].h, card[home].q);
                gemv(q(mx + ".k_proj"), card[home].h, card[home].k);
                gemv(q(mx + ".v_proj"), card[home].h, card[home].v);
                auto& ls = lstate[li];
                k_f32_to_half<<<1, 256, 0, stream(home)>>>(
                    card[home].k, ls.Kc + (size_t)pos * KVH * HD, KVH * HD);
                k_f32_to_half<<<1, 256, 0, stream(home)>>>(
                    card[home].v, ls.Vc + (size_t)pos * KVH * HD, KVH * HD);
                int T = pos + 1;
                k_attn_scores<<<HEADS, 256, 0, stream(home)>>>(
                    card[home].q, ls.Kc, card[home].score, T, HEADS, KVH, HD, ctx);
                k_softmax_rows<<<HEADS, 256, 0, stream(home)>>>(card[home].score, HEADS, T);
                k_attn_apply<<<HEADS, HD, 0, stream(home)>>>(
                    card[home].score, ls.Vc, card[home].attn, T, HEADS, KVH, HD);
                gemv(q(mx + ".o_proj"), card[home].attn, card[home].dn);
                k_add<<<(H + 255) / 256, 256, 0, stream(home)>>>(card[home].res, card[home].dn, H);
                to_host(home, xhost.data(), card[home].res, H);
            } else if (t == "moe") {
                std::vector<float> hhost(H), dhost(H, 0.0f);
                to_host(home, hhost.data(), card[home].h, H);
                moe_delta(mx, hhost.data(), dhost.data());
                for (int i = 0; i < H; i++) xhost[i] += dhost[i];
            } else {
                std::fprintf(stderr, "unsupported block type %s at layer %d\n", t.c_str(), li);
                std::exit(1);
            }
        }
        pos++;
        // final norm + lm_head
        setdev(0);
        to_dev(0, card[0].x, xhost.data(), H);
        rms(0, card[0].x, card[0].h, plain_bf16("backbone.norm_f.weight", 0), H);
        if (hidden_out) to_host(0, hidden_out, card[0].h, H);
        to_dev(1, card[1].h, [&] {
            static std::vector<float> tmp;
            tmp.assign(H, 0);
            return tmp.data();
        }(), H);  // replaced below (host copy path)
        // copy normed hidden card0 -> host -> card1 (small)
        {
            std::vector<float> hh(H);
            to_host(0, hh.data(), card[0].h, H);
            to_dev(1, card[1].h, hh.data(), H);
        }
        int best_i[2] = {-1, -1};
        float best_v[2] = {-1e30f, -1e30f};
        // lm_head halves are stored under keys with @row0 suffix
        const QMat& lm0 = qm["lm_head@0"];
        const QMat& lm1 = qm["lm_head@" + std::to_string(VOCAB / 2)];
        gemv(lm0, card[0].h, card[0].logits);
        gemv(lm1, card[1].h, card[1].logits);
        if (logits_host) {
            to_host(0, logits_host, card[0].logits, VOCAB / 2);
            to_host(1, logits_host + VOCAB / 2, card[1].logits, VOCAB / 2);
        }
        int* di[2];
        float* dv[2];
        for (int d = 0; d < 2; d++) {
            setdev(d);
            CK(cudaMalloc(&di[d], 4));
            CK(cudaMalloc(&dv[d], 4));
            k_argmax<<<1, 256, 0, stream(d)>>>(card[d].logits, VOCAB / 2, di[d], dv[d]);
            CK(cudaStreamSynchronize(stream(d)));
            CK(cudaMemcpy(&best_i[d], di[d], 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&best_v[d], dv[d], 4, cudaMemcpyDeviceToHost));
            CK(cudaFree(di[d]));
            CK(cudaFree(dv[d]));
        }
        int token_out = (best_v[1] > best_v[0]) ? best_i[1] + VOCAB / 2 : best_i[0];
        if (temp > 0.0f && logits_host) {
            // temperature sampling on host over full logits
            float mx = -1e30f;
            for (int i = 0; i < VOCAB; i++) mx = std::max(mx, logits_host[i]);
            std::vector<double> ex(VOCAB);
            double sum = 0;
            for (int i = 0; i < VOCAB; i++) { ex[i] = std::exp((logits_host[i] - mx) / temp); sum += ex[i]; }
            double r = std::uniform_real_distribution<double>(0, sum)(rng);
            double acc = 0;
            token_out = VOCAB - 1;
            for (int i = 0; i < VOCAB; i++) { acc += ex[i]; if (r <= acc) { token_out = i; break; } }
        }
        return token_out;
    }

    int mtp_draft(int prev_token, const float* hidden_normed_host) {
        if (!store.has("mtp.layers.0.eh_proj.weight")) return -1;
        // fused input on host: [enorm(emb[prev]), hnorm(hidden)] -> card0
        std::vector<float> ehost(H), hhost(H), fused(2 * H);
        std::memcpy(ehost.data(), embed_row(prev_token), H * 4);
        // norms on CPU (small)
        auto rms_cpu = [&](const float* x, const float* w, float* y) {
            double ss = 0;
            for (int i = 0; i < H; i++) ss += (double)x[i] * x[i];
            double inv = 1.0 / std::sqrt(ss / H + eps);
            for (int i = 0; i < H; i++) y[i] = (float)(x[i] * inv * w[i]);
        };
        auto getf = [&](const std::string& n) {
            const st::Tensor& t = store.need(n);
            std::vector<float> v((size_t)t.numel());
            for (int64_t i = 0; i < t.numel(); i++) v[(size_t)i] = st::elem_f32(t.ptr, t.dtype, i);
            return v;
        };
        auto ew = getf("mtp.layers.0.enorm.weight");
        auto hw = getf("mtp.layers.0.hnorm.weight");
        rms_cpu(ehost.data(), ew.data(), fused.data());
        rms_cpu(hidden_normed_host, hw.data(), fused.data() + H);
        setdev(0);
        to_dev(0, card[0].proj, fused.data(), 2 * H);
        gemv(q("mtp.layers.0.eh_proj"), card[0].proj, card[0].x);
        // attention sub-block (single position: repeat v)
        rms(0, card[0].x, card[0].h, plain_bf16("mtp.layers.0.norm.weight", 0), H);
        gemv(q("mtp.layers.0.mixer.k_proj"), card[0].h, card[0].k);
        gemv(q("mtp.layers.0.mixer.v_proj"), card[0].h, card[0].v);
        k_repeat_kv<<<(HEADS * HD + 255) / 256, 256, 0, stream(0)>>>(card[0].v, card[0].attn, KVH, HEADS, HD);
        gemv(q("mtp.layers.0.mixer.o_proj"), card[0].attn, card[0].dn);
        k_add<<<(H + 255) / 256, 256, 0, stream(0)>>>(card[0].x, card[0].dn, H);
        // moe sub-block
        std::vector<float> uhost(H);
        rms(0, card[0].x, card[0].h, plain_bf16("mtp.layers.1.norm.weight", 0), H);
        to_host(0, uhost.data(), card[0].h, H);
        std::vector<float> dhost(H, 0.0f);
        moe_delta("mtp.layers.1.mixer", uhost.data(), dhost.data());
        to_host(0, uhost.data(), card[0].x, H);
        for (int i = 0; i < H; i++) uhost[i] += dhost[i];
        to_dev(0, card[0].x, uhost.data(), H);
        rms(0, card[0].x, card[0].h, plain_bf16("mtp.layers.1.final_layernorm.weight", 0), H);
        to_host(0, uhost.data(), card[0].h, H);
        // lm_head argmax (both halves; hidden on card0 -> copy to card1)
        to_dev(1, card[1].h, uhost.data(), H);
        const QMat& lm0 = qm["lm_head@0"];
        const QMat& lm1 = qm["lm_head@" + std::to_string(VOCAB / 2)];
        gemv(lm0, card[0].h, card[0].logits);
        gemv(lm1, card[1].h, card[1].logits);
        int bi = -1;
        float bv = -1e30f;
        int doff[2] = {0, VOCAB / 2};
        for (int d = 0; d < 2; d++) {
            int* di;
            float* dv;
            setdev(d);
            CK(cudaMalloc(&di, 4));
            CK(cudaMalloc(&dv, 4));
            k_argmax<<<1, 256, 0, stream(d)>>>(card[d].logits, VOCAB / 2, di, dv);
            CK(cudaStreamSynchronize(stream(d)));
            int ii;
            float vv;
            CK(cudaMemcpy(&ii, di, 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&vv, dv, 4, cudaMemcpyDeviceToHost));
            CK(cudaFree(di));
            CK(cudaFree(dv));
            if (vv > bv) { bv = vv; bi = ii + doff[d]; }
        }
        return bi;
    }
};

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) out.push_back(std::stoi(s.substr(p, q - p)));
        p = q + 1;
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model, prompt_ids, tokens_file;
    int gen = 16, ctx = 524288, mtp_test = 0;
    float temp = 0.0f;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nxt = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model") model = nxt();
        else if (a == "--ctx") ctx = std::stoi(nxt());
        else if (a == "--gen") gen = std::stoi(nxt());
        else if (a == "--prompt-ids") prompt_ids = nxt();
        else if (a == "--tokens") tokens_file = nxt();
        else if (a == "--temp") temp = std::stof(nxt());
        else if (a == "--mtp-test") mtp_test = 1;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model.empty()) { std::fprintf(stderr, "usage: casc3 --model DIR [--ctx 524288] [--gen 16] [--prompt-ids 1,2,3|--tokens ids.bin] [--temp 0] [--mtp-test]\n"); return 2; }
    Engine e;
    e.ctx = ctx;
    e.load(model);
    std::vector<int> prompt = parse_ids(prompt_ids);
    if (!tokens_file.empty()) {
        FILE* f = std::fopen(tokens_file.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", tokens_file.c_str()); return 1; }
        int32_t v;
        while (std::fread(&v, 4, 1, f) == 1) prompt.push_back(v);
        std::fclose(f);
    }
    if (prompt.empty()) prompt = {1};
    std::vector<float> hidden(e.H), logits(e.VOCAB);
    int cur = prompt[0];
    for (size_t i = 0; i < prompt.size(); i++) {
        float* lp = (i + 1 == prompt.size() && gen > 0) ? logits.data() : nullptr;
        if (temp > 0 && i + 1 == prompt.size()) lp = logits.data();
        cur = e.step_token(prompt[i], temp, hidden.data(), lp);
        if (mtp_test && e.store.has("mtp.layers.0.eh_proj.weight")) {
            int d = e.mtp_draft(prompt[i], hidden.data());
            std::printf("mtp-draft after prompt[%zu]=%d -> %d\n", i, prompt[i], d);
        }
    }
    std::printf("generated:");
    for (int g = 0; g < gen; g++) {
        std::printf(" %d", cur);
        std::fflush(stdout);
        float* lp = temp > 0 ? logits.data() : nullptr;
        cur = e.step_token(cur, temp, hidden.data(), lp);
    }
    std::printf("\n");
    return 0;
}
