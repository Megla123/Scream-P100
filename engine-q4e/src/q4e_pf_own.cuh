// q4e_pf_own.cuh (1 Jan 2027): a prompt's chunk with every row's work done once (Q4E_PF_RD's 16; the P100's f16 read)
//
// Reader::chunk has both cards make much of a chunk twice: the mixers and the sums around them before the PLE layer and in chunks of under 128
// tokens, the router, the indexer's keys and its queries' halves, the residual's sum apart from the norm after it, the experts' weights
// once a half. Here, a layer over the chunk's halves:
//   - each card takes the exchange, mixes and routes ITS rows of a half only (k_pf_cxi: the sum, the norm and the mixer's inject rows in one pass
//     over the residual); then only the other card's rows of the mixed input go over the link, in f16, with the router's picks, weights and gates
//     (68 bytes a token) or the indexer's keys: three quarters of the bytes there were;
//   - QSA's selection: a card's own rows of each half, its lists over the link as block numbers (2 KB a token, not 8); each half's attention waits
//     for its own lists only, and its exchange runs under the other half's;
//   - PLE: a card's own rows too, card 1 from 9 rows before them (the convolution's reach); its history back to card 0;
//   - a chunk of up to a half's buffers takes the experts of both halves in one pass (RD_JOIN: an expert's weights are decoded once, its tiles are full);
//   - the MTP layer's cache: its mixer over the own rows, as the other layers', instead of a copy of the whole residual.
// The same products and sums in the same order as Reader::chunk's (each kernel works a token at a time), so the same bits in every state a chunk
// leaves. Pieces of fewer than g_ownmin tokens: both cards make every row (an exchange costs more than a mixer over so few); fewer than g_two: in
// one piece, the copies on the main streams.
#pragma once

namespace q4e {
namespace pf {

// a half's buffers from row r on (the ones with a row a token that outlive a step; a mixer's scratch goes from its start)
inline Bufs from_row(const Bufs& b, int r) {
    Bufs v = b;
    const size_t o = (size_t) r;
    v.res += o * D, v.sqp += o * 32, v.li += o * (LR + HC), v.mixed += o * N, v.mixed_h += o * N;
    v.part += o * N, v.full += o * N, v.recv += o * N;
    v.o_sel += o * 8, v.o_w += o * 8, v.o_gate += o, v.o_ik += o * IDX_D;
    return v;
}

// QSA's attention of a card's nh halves. staged: the rows from the cache's host memory in segments, copied while the segment before is read (the rows
// before the chunk and the halves' own, as far as segments 0 and 1 go, are on their way already); else from the card's own rows. before(i): half i's
// lists are wanted now; after(i): its last segment is queued
inline void Reader::own_qsa(int c, const Layer& L, Bufs* const* bs, const int* ps, int nh, bool staged, const std::function<void(int)>& before,
                            const std::function<void(int)>& after) {
    const int G = std::min(g_qg, g_qk);
    cudaStream_t st = en.k[c].st;
    const int pend = ps[nh - 1] + hlen[nh - 1];
    if (Chunk::qsa_first(L, hlen[nh - 1], ps[nh - 1]) >= hlen[nh - 1]) {   // no token selects
        for (int i = 0; i < nh; ++i) before(i), after(i);
        return;
    }
    const int nseg = cdiv(pend, QSA_SEG);
    auto last = [&](int i) { return (ps[i] + hlen[i] - 1) / QSA_SEG; };
    if (Chunk::miss_ok(L, *bs[0], nh == 2 ? hlen[0] + hlen[1] : hlen[0])) {
        for (int i = 0; i < nh; ++i) before(i);
        Chunk::miss_list(bs, hlen, ps, nh, L);
        for (int s = 0; s < nseg; ++s) {
            Chunk::miss_seg(bs, hlen, ps, nh, L, s, false);
            for (int i = 0; i < nh; ++i) {
                Chunk::miss_run(bs, hlen, ps, i, L, s);
                if (s == last(i)) after(i);
            }
        }
        return;
    }
    if (!staged) {
        for (int i = 0; i < nh; ++i) {
            before(i);
            Bufs& b = *bs[i];
            const int td = Chunk::qsa_first(L, hlen[i], ps[i]), Tq = hlen[i] - td;
            if (Tq > 0) pf_qsa(dim3(G, Tq), st, b.qkv + (size_t) td * 4608, L.Kc, L.Vc, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart, g_kid ? KvTier{} : L.kt);
            after(i);
        }
        return;
    }
    Stage& sg = stage[c];
    for (int s = 0; s < nseg; ++s) {
        if (s + 1 < nseg && s + 1 >= 2) Chunk::stage_copy(sg, L, s + 1, pend, st);
        CK(cudaStreamWaitEvent(st, sg.ready[s & 1], 0));
        for (int i = 0; i < nh; ++i) {
            Bufs& b = *bs[i];
            const int td = Chunk::qsa_first(L, hlen[i], ps[i]), Tq = hlen[i] - td;
            if (s == 0) before(i);
            if (Tq > 0 && s * QSA_SEG < ps[i] + hlen[i])
                pf_qsa(dim3(G, Tq), st, b.qkv + (size_t) td * 4608, L.Kc, L.Vc, b.pl, b.pln, QSA_PL, 1.f / 16.f, b.apart, L.kt, s, s + 1, sg.K[s & 1], sg.V[s & 1],
                       (const int*) nullptr);
            if (s == last(i)) after(i);
        }
    }
}

inline void Reader::own_chunk(const int* toks, int T, int pos0) {
    const int set = host_rows(toks, T, pos0);
    const int cap = b[0][0].TM;   // a half's rows
    const bool own = T >= std::max(64, g_ownmin);
    const int nh = T >= g_two || T > cap ? 2 : 1;
    hlen[0] = nh == 2 ? (T / 2 + 3) / 4 * 4 : T;
    if (nh == 2) {   // the prompt's first chunk: the halves part where QSA's selection begins (no launch over the three tokens between)
        const int d = QSA_LONG - pos0;
        if (d >= T / 4 && T - d >= T / 4 && d <= cap && T - d <= cap) hlen[0] = d;
    }
    hlen[1] = T - hlen[0];
    const int ps[2] = {pos0, pos0 + hlen[0]};
    const bool join = nh == 2 && (g_rd & RD_JOIN) && T <= cap;
    Bufs B[2][2];   // the halves as this chunk sees them: joined, half 1's experts' rows follow half 0's
    for (int c = 0; c < 2; ++c) {
        B[c][0] = b[c][0], B[c][1] = b[c][1];
        if (join) {
            const Bufs a = from_row(b[c][0], hlen[0]);
            Bufs& w = B[c][1];
            w.mixed_h = a.mixed_h, w.part = a.part, w.full = a.full, w.recv = a.recv, w.o_sel = a.o_sel, w.o_w = a.o_w, w.o_gate = a.o_gate;
        }
    }
    auto at = [&](int c) {   // card c's turn: its main stream
        CK(cudaSetDevice(en.k[c].dev));
        return en.k[c].st;
    };
    auto wait = [](cudaStream_t q, cudaEvent_t e) { CK(cudaStreamWaitEvent(q, e, 0)); };
    auto xq = [&](int c) { return nh == 2 ? xs[c] : en.k[c].st; };
    auto r0 = [&](int c, int h) { return own ? own0(c, hlen[h]) : 0; };
    auto rn = [&](int c, int h) { return own ? ownn(c, hlen[h]) : hlen[h]; };
    auto pull = [&](int c, void* dst, const void* src, size_t n, cudaStream_t q) {
        CK(cudaMemcpyPeerAsync(dst, en.k[c].dev, src, en.k[1 - c].dev, n, q));
    };
    constexpr int PH = 9;   // the rows PLE's convolution reaches back

    for (int c = 0; c < 2; ++c) {
        cudaStream_t q = at(c);
        for (int h = 0; h < nh; ++h) {
            Bufs& bb = b[c][h];
            const int a = r0(c, h), n = rn(c, h), t0 = h ? hlen[0] : 0, pa = own && c ? a - PH : a;
            bb.set_chunk(hlen[h], ps[h], set, a, n);
            CK(cudaMemcpyAsync(bb.emb, h_emb[set] + (size_t) (t0 + a) * N, (size_t) n * N * 4, cudaMemcpyHostToDevice, q));
            CK(cudaMemcpyAsync(bb.pemb + (size_t) pa * N, h_pemb[set] + (size_t) (t0 + pa) * N, (size_t) (a + n - pa) * N * 4, cudaMemcpyHostToDevice, q));
            k_w_init<<<dim3(D / 256, n), 256, 0, q>>>(bb.emb, bb.res + (size_t) a * D, bb.sqp + (size_t) a * 32, bb.dT);
        }
        CK(cudaEventRecord(cp[set][c], q));
    }
    cp_on[set] = true;
    mark("start");

    // ---- the exchanges
    // half h's partial sums are queued on both cards (P recorded there): each card gets the other's for its rows; sum: added there and then, for the steps
    // that do not add them themselves (k_pf_cxi does)
    auto made = [&](int c, int h) { CK(cudaEventRecord(P[c][h], en.k[c].st)); };
    auto send = [&](int h, bool sum) {
        for (int c = 0; c < 2; ++c) {
            at(c);
            cudaStream_t q = xq(c);
            const Bufs v = from_row(B[c][h], r0(c, h));
            const size_t n = (size_t) rn(c, h) * N;
            if (nh == 2) wait(q, P[c][h]);   // (its own stream past the last reads of recv)
            wait(q, P[1 - c][h]);
            pull(c, v.recv, B[1 - c][h].part + (size_t) r0(c, h) * N, n * 4, q);
            if (sum) k_pf_add<<<128, 256, 0, q>>>(v.part, v.recv, v.full, c, n);
            CK(cudaEventRecord(X[c][h], q));
        }
    };
    // the cards' own rows of half h are mixed: each card gets the other's: the input in f16 and, with them, kind 1: the indexer's keys, 2: the experts' picks
    auto share = [&](int h, int kind) {
        if (!own) return;
        for (int c = 0; c < 2; ++c) {
            at(c);
            CK(cudaEventRecord(M[c][h], en.k[c].st));
        }
        for (int c = 0; c < 2; ++c) {
            at(c);
            cudaStream_t q = xq(c);
            const int a = r0(1 - c, h);
            const size_t n = (size_t) rn(1 - c, h);
            const Bufs v = from_row(B[c][h], a), w = from_row(B[1 - c][h], a);
            if (nh == 2) wait(q, M[c][h]);   // (its own stream past the last layer's reads of these rows)
            wait(q, M[1 - c][h]);
            pull(c, v.mixed_h, w.mixed_h, n * N * 2, q);
            if (kind == 1) pull(c, v.o_ik, w.o_ik, n * IDX_D * 4, q);
            if (kind == 2) pull(c, v.o_sel, w.o_sel, n * 32, q), pull(c, v.o_w, w.o_w, n * 32, q), pull(c, v.o_gate, w.o_gate, n * 4, q);
            CK(cudaEventRecord(G[c][h], q));
        }
    };
    auto shared_in = [&](int c, int h) {   // card c's stream goes on with the other card's rows of half h
        if (own) wait(en.k[c].st, G[c][h]);
    };
    // half h's last exchange: X[c][h]: the other card's sums are here; X[1 - c][h]: the other card has this one's and, before them, its rows of the
    // mixed input: they may be written again (`read` below: a mixer writes them last)
    auto taken = [&](int c, int h) { wait(en.k[c].st, X[c][h]); };

    // ---- a mixer over n rows (v: from the first of them). cx: it takes the last exchange in with it, else the residual is current
    auto mixer = [&](int c, const Bufs& v, int n, const float* norm, const Mat& di, const Mat& up, bool cx, cudaEvent_t read) {
        cudaStream_t q = en.k[c].st;
        if (cx) k_pf_cxi<<<dim3(HC, n), 256, 0, q>>>(di.q8, di.q8d, v.res, c ? v.recv : v.part, c ? v.part : v.recv, norm, v.li, v.sqp, v.xn, v.rs, v.ip, EPS);
        else k_pf_xn<<<dim3(D / 256, n), 256, 0, q>>>(v.res, norm, v.sqp, v.xn, v.rs, EPS);
        dense8(di, LR, N, HC, v.xn, D, n, v.lip, LR, (size_t) n * LR, 1.f / HC, 0, nullptr, 0, q, 2);
        if (cx) k_pf_lo2<<<n, LR, 0, q>>>(v.lip, (size_t) n * LR, v.ip, v.li, v.lo);
        else {
            k_pf_inject<<<cdiv(n, 2), 256, 0, q>>>(di.q8, di.q8d, v.res, norm, v.rs, v.li, n);
            k_pf_lo<<<n, LR, 0, q>>>(v.lip, (size_t) n * LR, v.li, v.lo);
        }
        if (read) wait(q, read);
        const HcUp p{up.q8, up.q8d, v.lo, n, LR, v.res, v.rs, norm, v.mixed, v.mixed_h};
        if (!hcup_g3(up, p, q)) run_gemm<HcUp, 128, 8, 8, 4>(p, dim3(D / 64, cdiv(n, 64)), q);
    };
    auto combine = [&](int c, const Bufs& v, int n) { k_w_combine<<<dim3(D / 256, n), 256, 0, en.k[c].st>>>(v.res, v.full, v.li, v.sqp, v.dT); };

    // ---- a layer's first mixer for half h: the exchange before it, PLE, the mixer, QSA's keys
    auto mix_a = [&](int il, int h) {
        const int Th = hlen[h], cut = own ? own0(1, Th) : 0;
        const bool ple = en.k[0].L[il].ple;
        for (int c = 0; c < 2; ++c) {
            cudaStream_t q = at(c);
            const Layer& L = en.k[c].L[il];
            Bufs v = from_row(B[c][h], r0(c, h));
            const int n = rn(c, h);
            if (il > 0) taken(c, h);
            if (ple) {
                if (il > 0) combine(c, v, n);
                if (!own) Chunk::ple(B[c][h], L, Th);
                else {
                    float* hr = B[c][h].res + (size_t) (cut - PH) * D;
                    if (c == 0) {   // the rows before card 1's own, as they are now
                        CK(cudaMemcpyAsync(halo, hr, (size_t) PH * D * 4, cudaMemcpyDeviceToDevice, q));
                        CK(cudaEventRecord(RH, q));
                    } else {
                        wait(q, RH);
                        pull(c, hr, halo, (size_t) PH * D * 4, q);
                        wait(q, Q0);   // (card 0 has the history of the half before)
                    }
                    Chunk::ple_rows(B[c][h], L, c ? cut - PH : 0, c ? Th : cut);
                    k_w_part<<<dim3(D / 256, n), 256, 0, q>>>(v.res, v.sqp, v.dT);
                    if (c == 1) CK(cudaEventRecord(Q1, q));
                }
                if (c == 0) mark("ple");
            }
            mixer(c, v, n, L.hca_norm, L.hca_di, L.hca_up, il > 0 && !ple, il > 0 ? X[1 - c][h] : nullptr);
            if (L.attn && L.idx_k.d) sgemm(L.idx_k, IDX_D, N, v.mixed, N, n, v.o_ik, IDX_D, q);
            if (c == 0) mark("mixers (waits)");
        }
        if (ple && own) {   // the history the next half, the next chunk and the windows go on from: the half's last 9 rows, which card 1 made
            cudaStream_t q = at(0);
            wait(q, Q1);
            pull(0, en.k[0].L[il].ple_hist, en.k[1].L[il].ple_hist, (size_t) PH * D * 4, q);
            CK(cudaEventRecord(Q0, q));
        }
        share(h, en.k[0].L[il].attn ? 1 : 0);
    };
    // ---- its second one: the exchange before it, the mixer, the router
    auto mix_f = [&](int il, int h) {
        for (int c = 0; c < 2; ++c) {
            cudaStream_t q = at(c);
            const Layer& L = en.k[c].L[il];
            const Bufs v = from_row(B[c][h], r0(c, h));
            const int n = rn(c, h);
            taken(c, h);
            mixer(c, v, n, L.hcf_norm, L.hcf_di, L.hcf_up, true, X[1 - c][h]);
            sgemm((const float*) L.router.d, NEXP + 1, N, v.mixed, N, n, v.rlog, NEXP + 1, q);
            k_route3<<<n, 32, 0, q>>>(v.rlog, NEXP + 1, v.o_sel, v.o_w);
            k_pf_gate<<<1, 256, 0, q>>>(v.rlog, NEXP + 1, v.o_gate, n);
            if (c == 0) mark("mixers (waits)");
        }
        share(h, 2);
    };
    // ---- the experts and the shared one over Tx tokens from half h's first on
    auto moe = [&](int c, int il, int h, int Tx) {
        const Layer& L = en.k[c].L[il];
        Bufs w = B[c][h];
        w.sel = w.o_sel, w.wsel = w.o_w, w.sgate = w.o_gate;
        Chunk::group(w, L, Tx);
        if (c == 0) mark("group (waits)");
        Chunk::experts(w, L, Tx);
        if (c == 0) mark("experts");
        Chunk::shared(w, L, Tx);
        k_pf_moe_sum<<<dim3(N / 256, Tx), 256, 0, en.k[c].st>>>(w.ye, w.ysh, w.part);
        if (c == 0) mark("shared + sum");
    };
    // ---- QSA: half h on card c up to its lists; the other card's rows of them
    auto own_q = [&](int c, int h, int& a, int& n) {   // card c's own selecting rows, from the half's first selecting one
        const int td = Bufs::dense_tokens(hlen[h], ps[h]), x = std::max(td, r0(c, h));
        a = x - td, n = std::max(0, r0(c, h) + rn(c, h) - x);
    };
    auto pack = [&](int c, int h) { return (int*) B[c][h].iqr; };   // (the indexer's raw q, used by then)
    auto attn_a = [&](int c, int il, int h, bool staged) {
        cudaStream_t q = at(c);
        const Layer& L = en.k[c].L[il];
        Bufs& bb = B[c][h];
        const int Th = hlen[h];
        shared_in(c, h);
        if (c == 0) mark("mixed (waits)");
        d2_tap(c, h, il, Th, ps[h], bb.mixed_h);
        dense8(L.wqkv, 4608, N, 1, bb.mixed_h, N, Th, bb.qkv, 4608, 0, 1.f, 0, nullptr, 0, q);
        if (L.kt.bt) k_kv_claim<<<1, 32, 0, q>>>(L.Kc, L.Vc, L.kt, bb.dpos, bb.dT);
        k_w_attn_prep<<<dim3(9, Th), 256, 0, q>>>(bb.qkv, L.q_norm, L.k_norm, L.Kc, L.Vc, bb.dpos, ROPE_BASE, EPS, bb.dT, L.kt);
        const bool qsa = L.idx_k.d != nullptr;
        if (qsa) k_idx_kp<<<Th, IDX_D, 0, q>>>(bb.o_ik, L.idx_kn, bb.dpos, ROPE_BASE, EPS, L.Kraw, L.Kpool, bb.dT);
        // the half's own rows into the staging while the selection and the other half go on (segments past 1 are copied whole, later)
        for (int s = 0; staged && s < 2; ++s) Chunk::stage_rows(stage[c], L, s, std::max(ps[h], s * QSA_SEG), ps[h] + Th, q);
        const int td = Chunk::qsa_first(L, Th, ps[h]);
        if (td > 0) k_pf_attn<<<cdiv(td, 4), 256, 0, q>>>(bb.qkv, L.Kc, L.Vc, ps[h], td, 1.f / 16.f, bb.att, g_kid ? KvTier{} : L.kt);
        if (c == 0) mark("attn: qkv, keys");
        if (!qsa) return;
        int a, n;
        own_q(c, h, a, n);
        if (n > 0) {
            Chunk::select(bb, L, bb.mixed + (size_t) (td + a) * N, n, ps[h] + td + a, bb.dposo, bb.dTo, bb.pl + (size_t) a * QSA_PL, bb.pln + a);
            if (own) k_pf_sel_pack<<<n, 256, 0, q>>>(bb.pl + (size_t) a * QSA_PL, pack(c, h) + (size_t) a * QSA_TOP);
        }
        if (own) CK(cudaEventRecord(SL[c][h], q));
        if (c == 0) mark("attn: selection");
    };
    auto lists_over = [&](int h) {
        for (int c = 0; own && c < 2; ++c) {
            int a, n;
            own_q(1 - c, h, a, n);
            if (n <= 0) continue;
            at(c);
            cudaStream_t q = xq(c);
            if (nh == 2) wait(q, SL[c][h]);
            wait(q, SL[1 - c][h]);
            pull(c, pack(c, h) + (size_t) a * QSA_TOP, pack(1 - c, h) + (size_t) a * QSA_TOP, (size_t) n * QSA_TOP * 4, q);
            CK(cudaEventRecord(SM[c][h], q));
        }
    };
    auto lists_in = [&](int c, int h) {
        int a, n;
        own_q(1 - c, h, a, n);
        if (!own || n <= 0) return;
        cudaStream_t q = en.k[c].st;
        Bufs& bb = B[c][h];
        wait(q, SM[c][h]);
        k_pf_sel_open<<<n, 128, 0, q>>>(pack(c, h) + (size_t) a * QSA_TOP, ps[h] + Bufs::dense_tokens(hlen[h], ps[h]) + a, bb.pl + (size_t) a * QSA_PL, bb.pln + a);
    };

    const bool gside = nh == 2 && gdnside();
    for (int il = 0; il < NL; ++il) {
        const Layer& L0 = en.k[0].L[il];
        // who takes this layer's last exchange: k_pf_cxi, but before PLE and at the end the sum is wanted by itself
        const bool sum_f = il + 1 == NL || en.k[0].L[il + 1].ple;
        // an attention over the staged segments: the rows before the chunk are on their way while the halves get ready
        const bool staged = L0.attn && L0.idx_k.d && L0.kt.bt && !kid && stage[0].cs && !Chunk::miss_ok(L0, b[0][0], T) && pos0 + T > QSA_LONG;
        if (staged && pos0 > 0)
            for (int c = 0; c < 2; ++c) {
                cudaStream_t q = at(c);
                for (int s = 0; s < 2; ++s) Chunk::stage_rows(stage[c], en.k[c].L[il], s, s * QSA_SEG, pos0, q);
            }
        for (int h = 0; h < nh; ++h) mix_a(il, h);
        if (!L0.attn) {
            for (int h = 0; h < nh; ++h) {
                for (int c = 0; c < 2; ++c) {
                    at(c);
                    const Layer& L = en.k[c].L[il];
                    shared_in(c, h);
                    if (c == 0) mark("mixed (waits)");
                    d2_tap(c, h, il, hlen[h], ps[h], B[c][h].mixed_h);
                    if (gside) gdn_head(B[c][h], c, h, L, hlen[h]);
                    else Chunk::gdn(B[c][h], L, hlen[h]), made(c, h);
                    if (c == 0) mark("gdn");
                }
                if (!gside) send(h, false);
            }
            for (int h = 0; gside && h < nh; ++h) {
                for (int c = 0; c < 2; ++c) {
                    cudaStream_t q = at(c);
                    wait(q, GB[c][h]);
                    Chunk::gdn_c(B[c][h], en.k[c].L[il], hlen[h]), made(c, h);
                    if (c == 0) mark("gdn: norm, out (waits)");
                }
                send(h, false);
            }
        } else {
            for (int h = 0; h < nh; ++h) {
                for (int c = 0; c < 2; ++c) attn_a(c, il, h, staged);
                lists_over(h);
            }
            for (int c = 0; c < 2; ++c) {
                at(c);
                const Layer& L = en.k[c].L[il];
                Bufs* bs[2] = {&B[c][0], &B[c][1]};
                own_qsa(c, L, bs, ps, nh, staged, [&](int h) { lists_in(c, h); }, [&](int h) {
                    if (c == 0) mark("attn: qsa (waits)");
                    Chunk::attn_post(B[c][h], L, hlen[h], ps[h]), made(c, h);
                    if (c == 0) mark("attn: out");
                });
            }
            for (int h = 0; h < nh; ++h) send(h, false);
        }
        for (int h = 0; h < nh; ++h) mix_f(il, h);
        if (join || nh == 1) {
            for (int c = 0; c < 2; ++c) {
                at(c);
                for (int h = 0; h < nh; ++h) shared_in(c, h);
                moe(c, il, 0, T);
                for (int h = 0; h < nh; ++h) made(c, h);
            }
            for (int h = 0; h < nh; ++h) send(h, sum_f);
        } else
            for (int h = 0; h < nh; ++h) {
                for (int c = 0; c < 2; ++c) at(c), shared_in(c, h), moe(c, il, h, hlen[h]), made(c, h);
                send(h, sum_f);
            }
    }
    // ---- the last residual; with the drafter, the MTP layer's K / V and QSA keys of the pairs (Chunk::mtp_kv, its mixer over the own rows)
    for (int h = 0; h < nh; ++h)
        for (int c = 0; c < 2; ++c) at(c), taken(c, h), wait(en.k[c].st, X[1 - c][h]), combine(c, from_row(B[c][h], r0(c, h)), rn(c, h));
    mark("combine (waits)");
    if (mtp) {
        static const bool eh5 = [] { const char* e = std::getenv("Q4E_PF_EH5"); return !(e && std::string(e) == "0"); }();
        for (int h = 0; h < nh; ++h) {
            for (int c = 0; c < 2; ++c) {
                cudaStream_t q = at(c);
                const Card& kc = en.k[c];
                const Layer& L = kc.mtp;
                const int a = r0(c, h), n = rn(c, h), t0 = h ? hlen[0] : 0;
                Bufs m = from_row(B[c][h], a);
                CK(cudaMemcpyAsync(m.memb, h_memb[set] + (size_t) (t0 + a) * N, (size_t) n * N * 4, cudaMemcpyHostToDevice, q));
                k_pf_mtp_in<<<dim3(HC + 1, n), 256, 0, q>>>(m.memb, m.res, kc.enorm, kc.hnorm, m.mx, n, EPS);
                for (int s = 0; s < HC; ++s) {
                    const __half* xh = m.mx + (size_t) s * n * 2 * N;
                    if (eh5) dense8(kc.eh, N, N, 1, xh + N, 2 * N, n, m.mres + s * N, D, 0, 1.f, 0, nullptr, 0, q, -1, N);
                    else dense8(kc.eh, N, 2 * N, 1, xh, 2 * N, n, m.mres + s * N, D, 0, 1.f, 0, nullptr, 0, q);
                }
                if (eh5) {
                    dense8(kc.eh, N, N, 1, m.mx, 2 * N, n, m.mqkv, N, 0, 1.f, 0, nullptr, 0, q);
                    k_pf_eh_add<<<dim3(D / 256, n), 256, 0, q>>>(m.mqkv, m.mres);
                }
                k_w_part<<<dim3(D / 256, n), 256, 0, q>>>(m.mres, m.msqp, m.dT);
                m.res = m.mres, m.sqp = m.msqp, m.xn = m.mxn, m.rs = m.mrs, m.lip = m.mlip, m.lo = m.mlo;
                mixer(c, m, n, L.hca_norm, L.hca_di, L.hca_up, false, nullptr);
                if (L.idx_k.d) sgemm(L.idx_k, IDX_D, N, m.mixed, N, n, m.o_ik, IDX_D, q);
            }
            share(h, en.k[0].mtp.idx_k.d ? 1 : 0);
        }
        for (int h = 0; h < nh; ++h)
            for (int c = 0; c < 2; ++c) {
                cudaStream_t q = at(c);
                const Layer& L = en.k[c].mtp;
                Bufs& bb = B[c][h];
                const int Th = hlen[h];
                shared_in(c, h);
                Mat kv = L.wqkv;   // rows 4096..4607: k | v
                kv.q8 += (size_t) 4096 * N;
                kv.q8d += (size_t) 4096 * (N / 32);
                kv.nrows = 512;
                dense8(kv, 512, N, 1, bb.mixed_h, N, Th, bb.mqkv + 4096, 4608, 0, 1.f, 0, nullptr, 0, q);
                if (L.kt.bt) k_kv_claim<<<1, 32, 0, q>>>(L.Kc, L.Vc, L.kt, bb.dposm, bb.dT);
                k_w_attn_prep<<<dim3(9, Th), 256, 0, q>>>(bb.mqkv, L.q_norm, L.k_norm, L.Kc, L.Vc, bb.dposm, ROPE_BASE, EPS, bb.dT, L.kt);
                if (L.idx_k.d) k_idx_kp<<<Th, IDX_D, 0, q>>>(bb.o_ik, L.idx_kn, bb.dposm, ROPE_BASE, EPS, L.Kraw, L.Kpool, bb.dT);
            }
        mark("mtp cache");
        for (int c = 0; c < 2; ++c) {   // the set's rows are free only now
            at(c);
            CK(cudaEventRecord(cp[set][c], en.k[c].st));
        }
    }
    for (int c = 0; c < 2; ++c) {
        cudaStream_t q = at(c);
        if (own)
            for (int h = 0; h < nh; ++h) wait(q, G[1 - c][h]);   // (the next chunk writes the mixed rows the other card copies)
        CK(cudaEventRecord(fin[set][c], q));
    }
}

}  // namespace pf
}  // namespace q4e
