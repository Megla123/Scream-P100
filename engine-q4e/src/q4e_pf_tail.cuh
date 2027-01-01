// q4e_pf_tail.cuh (1 Jan 2027): a measurement: short pieces behind a long prompt, many settings of the read in one load
//
//   Q4E_PF_TAILS=50,300,1000[:R] Q4E_PF_SWEEP=r0,r63,... q4e --model .. --prompts ..
//
// The first prompt's tokens but the longest tail (and one) are read once. Then every setting (pf::set_knobs) reads every tail R times (default 9) from the
// same states: the median ms, and whether what the tail leaves on both cards (the recurrent states, PLE's history, the K / V and QSA rows of its positions,
// the MTP layer's too) is bit for bit what the first setting left.
#pragma once

#ifdef Q4E_G3
namespace q4e {
namespace pf {

inline void tail_bench(Engine& en, const std::vector<int>& ids, std::string tails, std::vector<std::string> sets) {
    int R = 9;
    if (const size_t q = tails.find(':'); q != std::string::npos) R = std::max(1, std::atoi(tails.c_str() + q + 1)), tails.resize(q);
    std::vector<int> ks;
    std::stringstream ss(tails);
    for (std::string w; std::getline(ss, w, ',');) ks.push_back(std::max(1, std::atoi(w.c_str())));
    if (!en.pf || ks.empty()) throw std::runtime_error("q4e: Q4E_PF_TAILS: no chunked read, or no tail");
    if (sets.empty()) sets.push_back("");
    const int most = *std::max_element(ks.begin(), ks.end()), base = (int) ids.size() - 1 - most;
    if (base < 1) throw std::runtime_error("q4e: Q4E_PF_TAILS: the prompt is shorter than the longest tail");
    if (!sets[0].empty()) set_knobs(sets[0]);
    en.reset();
    en.pf->read(ids.data(), base, 0);
    std::vector<std::pair<float*, std::vector<float>>> st[2];   // [card]: a state's place and what it held behind the base
    for (auto& kc : en.k) {
        CK(cudaSetDevice(kc.dev));
        en.each_state(kc, [&](float* p, size_t, size_t n) {
            st[kc.c].push_back({p, std::vector<float>(n)});
            CK(cudaMemcpy(st[kc.c].back().second.data(), p, n * 4, cudaMemcpyDeviceToHost));
        });
    }
    auto back = [&] {
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            for (auto& s : st[kc.c]) CK(cudaMemcpy(s.first, s.second.data(), s.second.size() * 4, cudaMemcpyHostToDevice));
        }
        CK(cudaSetDevice(en.k[0].dev));
        en.hist.resize(base);
    };
    std::vector<uint8_t> buf;
    auto sums = [&](int k) {   // a sum an array of what the tail left
        std::vector<uint64_t> v;
        auto add = [&](const void* p, size_t n) {
            buf.resize(n);
            CK(cudaMemcpy(buf.data(), p, n, cudaMemcpyDefault));
            v.push_back(Engine::bytes_sum(buf.data(), n));
        };
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            en.each_state(kc, [&](float* p, size_t, size_t n) { add(p, n * 4); });
            auto rows = [&](const Layer& L, int r0) {
                if (!L.attn && &L != &kc.mtp) return;
                const __half *K = L.kt.bt ? L.kt.Kh : L.Kc, *V = L.kt.bt ? L.kt.Vh : L.Vc;
                if (!K) return;
                add(K + (size_t) r0 * kv_row_hs(), (size_t) k * kv_row_bytes_h()), add(V + (size_t) r0 * kv_row_hs(), (size_t) k * kv_row_bytes_h());
                if (L.Kraw) add(L.Kraw + (size_t) r0 * IDX_D, (size_t) k * IDX_D * 2);
                const int b0 = r0 / 4, b1 = (r0 + k) / 4;
                if (L.Kpool && b1 > b0) add(L.Kpool + (size_t) b0 * IDX_D, (size_t) (b1 - b0) * IDX_D * 2);
            };
            for (const Layer& L : kc.L) rows(L, base);
            if (en.pf->mtp) rows(kc.mtp, base + 1);
        }
        CK(cudaSetDevice(en.k[0].dev));
        return v;
    };
    std::printf("tails behind %d tokens, median ms of %d (differ: arrays that are not the first setting's)\n%-40s", base, R, "setting");
    for (int k : ks) std::printf("%9d", k);
    std::printf("\n");
    std::vector<std::vector<uint64_t>> ref(ks.size());
    for (size_t s = 0; s < sets.size(); ++s) {
        if (!sets[s].empty()) set_knobs(sets[s]);
        std::printf("%-40s", sets[s].c_str());
        std::string bad;
        for (size_t i = 0; i < ks.size(); ++i) {
            std::vector<double> ms;
            for (int r = 0; r < R + 1; ++r) {   // (the first one is not counted)
                back();
                const auto a = std::chrono::steady_clock::now();
                en.pf->read(ids.data() + base, ks[i], base);
                const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                if (r) ms.push_back(t);
            }
            std::sort(ms.begin(), ms.end());
            std::printf("%9.2f", ms[ms.size() / 2]);
            std::fflush(stdout);
            const auto v = sums(ks[i]);
            if (!s) ref[i] = v;
            size_t n = 0;
            for (size_t j = 0; j < v.size(); ++j) n += j >= ref[i].size() || v[j] != ref[i][j];
            if (n) bad += " " + std::to_string(ks[i]) + ":" + std::to_string(n) + "/" + std::to_string(v.size());
        }
        std::printf("   %s\n", s ? (bad.empty() ? "the same" : ("DIFFER" + bad).c_str()) : "");
        std::fflush(stdout);
    }
    back();
}

}  // namespace pf
}  // namespace q4e
#endif
