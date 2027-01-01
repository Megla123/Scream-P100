// q4e_sam.hpp: incremental suffix automaton (SAM) for prompt lookup across the full context.
//
// Replaces the 65,536-token linear scan ceiling (LOOKUP_SCAN) with O(1) amortized append and
// O(nmax) longest-suffix query, preserving exact newest-position tie-breaking and IMAGE_TOK
// barriers at any context length (up to 768K+ tokens). Plain C++17, 0 bytes of GPU VRAM.
//
// Runtime controls:
//   Q4E_LOOKUP_SAM=0           : disable SAM and fall back to the original 64K linear scan (default 1 = on)
//   Q4E_LOOKUP_SAM_HORIZON=N   : max lookback horizon in tokens (default 0 = unlimited full context;
//                                65536 matches lookup_drafts() bit-for-bit)
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4e {

#ifndef Q4E_IMAGE_TOK
#define Q4E_IMAGE_TOK
constexpr int IMAGE_TOK = 1 << 30;
#endif

inline bool lookup_sam_on() {
    static const bool v = [] {
        const char* e = std::getenv("Q4E_LOOKUP_SAM");
        return !(e && std::string(e) == "0");
    }();
    return v;
}

inline int lookup_sam_horizon() {
    static const int v = [] {
        const char* e = std::getenv("Q4E_LOOKUP_SAM_HORIZON");
        if (!e || !*e) return 0;   // 0 = full context (no 65,536-token cap)
        const int x = std::atoi(e);
        return x > 0 ? x : 0;
    }();
    return v;
}

// Online Suffix Automaton maintaining exact last_end for all states with min_len <= SAM_MAX_M.
//   - append(): O(1) amortized per token (at most SAM_MAX_M suffix-link steps for last_end)
//   - query():  O(nmax) longest-suffix lookup with exact newest-position tie-breaking
//   - sync_to(): incremental prefix reuse across turns/windows; automatic reset on divergence
//   - release(): frees all dynamic memory when a batch slot finishes or a large prompt ends
class IncrementalSAM {
public:
    static constexpr int SAM_MAX_M = 64;

    IncrementalSAM() { reset(); }

    void reset() {
        st_.clear();
        ovf_.clear();
        root_next_.clear();
        indexed_.clear();
        st_.push_back(Node{0, -1, -1, 0, -1, {0, 0, 0, 0}, {0, 0, 0, 0}});
        last_ = 0;
        win_v_ = 0;
        win_len_ = 0;
    }

    void release() {
        std::vector<Node>().swap(st_);
        std::vector<std::unordered_map<int, int>>().swap(ovf_);
        std::unordered_map<int, int>().swap(root_next_);
        std::vector<int>().swap(indexed_);
        st_.push_back(Node{0, -1, -1, 0, -1, {0, 0, 0, 0}, {0, 0, 0, 0}});
        last_ = 0;
        win_v_ = 0;
        win_len_ = 0;
    }

    int size() const { return (int) indexed_.size(); }
    int num_states() const { return (int) st_.size(); }
    // the tokens it lacks of ctx: the new ones, or all of them when ctx is another text
    size_t missing(const std::vector<int>& ctx) const {
        const size_t h = indexed_.size();
        return h && h <= ctx.size() && std::memcmp(indexed_.data(), ctx.data(), h * sizeof(int)) == 0 ? ctx.size() - h : ctx.size();
    }

    // O(1) amortized append of one token at position pos = indexed_.size().
    void append(int tok) {
        const int pos = (int) indexed_.size();
        indexed_.push_back(tok);

        // Shrink the bounded-length (<= SAM_MAX_M) suffix cursor by 1 if full before extending.
        if (win_len_ == SAM_MAX_M) {
            if (win_v_ > 0 && st_[(size_t) st_[(size_t) win_v_].link].len >= SAM_MAX_M - 1) {
                win_v_ = st_[(size_t) win_v_].link;
            }
            win_len_ = SAM_MAX_M - 1;
        }

        const int cur = (int) st_.size();
        st_.push_back(Node{st_[(size_t) last_].len + 1, 0, pos, 0, -1, {0, 0, 0, 0}, {0, 0, 0, 0}});

        int p = last_;
        while (p != -1 && find_edge(p, tok) < 0) {
            set_edge(p, tok, cur);
            p = st_[(size_t) p].link;
        }
        if (p == -1) {
            st_[(size_t) cur].link = 0;
        } else {
            const int q = find_edge(p, tok);
            if (st_[(size_t) p].len + 1 == st_[(size_t) q].len) {
                st_[(size_t) cur].link = q;
            } else {
                const int clone = (int) st_.size();
                Node cn = st_[(size_t) q];
                cn.len = st_[(size_t) p].len + 1;
                if (cn.overflow >= 0) {
                    const int new_ovf = (int) ovf_.size();
                    std::unordered_map<int, int> copy = ovf_[(size_t) cn.overflow];
                    ovf_.push_back(std::move(copy));
                    cn.overflow = new_ovf;
                }
                st_.push_back(cn);

                // Keep win_v_ pointing to the exact state of the (<= SAM_MAX_M - 1) suffix.
                if (win_v_ == q && win_len_ <= st_[(size_t) clone].len) {
                    win_v_ = clone;
                }

                while (p != -1 && find_edge(p, tok) == q) {
                    set_edge(p, tok, clone);
                    p = st_[(size_t) p].link;
                }
                st_[(size_t) q].link = st_[(size_t) cur].link = clone;
            }
        }
        last_ = cur;

        // Advance win_v_ by tok (guaranteed to exist since suffix[pos - win_len_ .. pos] is in SAM).
        const int nxt = find_edge(win_v_, tok);
        if (nxt >= 0) {
            win_v_ = nxt;
            ++win_len_;
        } else {
            win_v_ = 0;
            win_len_ = 0;
            const int s0 = std::max(0, (int) indexed_.size() - SAM_MAX_M);
            for (int i = s0; i < (int) indexed_.size(); ++i) {
                const int e = find_edge(win_v_, indexed_[(size_t) i]);
                if (e < 0) break;
                win_v_ = e;
                ++win_len_;
            }
        }

        // Exact last_end maintenance for every state with min_len <= SAM_MAX_M (<= SAM_MAX_M steps).
        for (int u = win_v_; u > 0; u = st_[(size_t) u].link) {
            st_[(size_t) u].last_end = pos;
        }
    }

    // Synchronize the SAM to exact prefix data[0..n).
    // When trust_append is true (decode loop appending to an unchanged slot ctx), verifies endpoints
    // in O(1) before appending only the new suffix; otherwise verifies full prefix equality.
    void sync_to(const int* data, int n, bool trust_append = false) {
        if (n <= 0) {
            if (!indexed_.empty()) reset();
            return;
        }
        const int cur_n = (int) indexed_.size();
        bool prefix_ok = false;
        if (cur_n == 0) {
            prefix_ok = true;
        } else if (cur_n <= n) {
            if (trust_append) {
                prefix_ok = (indexed_[0] == data[0] &&
                             indexed_[(size_t) (cur_n >> 1)] == data[cur_n >> 1] &&
                             indexed_[(size_t) (cur_n - 1)] == data[cur_n - 1]);
            } else {
                prefix_ok = (std::memcmp(indexed_.data(), data, (size_t) cur_n * sizeof(int)) == 0);
            }
        }
        if (!prefix_ok) {
            if (st_.capacity() > 262144u && (size_t) n * 4u < st_.capacity()) release();
            else reset();
        }
        const int start = (int) indexed_.size();
        if (start == 0 && n > 64) {
            st_.reserve((size_t) n * 2 + 16);
            indexed_.reserve((size_t) n + 64);
        }
        for (int i = start; i < n; ++i) append(data[i]);
    }

    // Longest-suffix prompt lookup matching lookup_drafts() semantics across [lo, L - 2], where
    // lo = (horizon > 0 && L > horizon) ? (L - horizon) : 0 (horizon == 0 searches all of ctx).
    std::vector<int> query(const std::vector<int>& ctx, int k, int nmin = 3, int nmax = 16,
                           int horizon = 0, int* matched = nullptr, bool trust_append = false) {
        const int L = (int) ctx.size();
        if (matched) *matched = 0;
        if (L < 2 || k <= 0 || nmax < 1 || nmin > nmax) return {};
        const int lo = (horizon > 0 && L > horizon) ? (L - horizon) : 0;

        // Defensive linear fallback if caller requests Q4E_LOOKUP_LONG > SAM_MAX_M
        if (nmax > SAM_MAX_M) {
            int best = 0, at = -1;
            const int last = ctx[(size_t) (L - 1)];
            for (int e = L - 2; e >= lo; --e) {
                if (ctx[(size_t) e] != last) continue;
                int m = 1;
                while (m < nmax && e - m >= 0 && ctx[(size_t) (e - m)] == ctx[(size_t) (L - 1 - m)]) ++m;
                if (m > best) {
                    best = m, at = e;
                    if (m == nmax) break;
                }
            }
            if (best < nmin || at < 0) return {};
            std::vector<int> d;
            for (int j = at + 1; j < L && (int) d.size() < k && ctx[(size_t) j] < IMAGE_TOK; ++j) d.push_back(ctx[(size_t) j]);
            if (matched && !d.empty()) *matched = best;
            return d;
        }

        // Index ctx[0 .. L - 2] (strictly earlier positions)
        sync_to(ctx.data(), L - 1, trust_append);

        // Walk suffix ctx[max(0, L - nmax) .. L - 1] in SAM (at most nmax <= SAM_MAX_M steps)
        int v = 0, cur_len = 0;
        const int s0 = std::max(0, L - nmax);
        for (int i = s0; i < L; ++i) {
            const int tok = ctx[(size_t) i];
            while (v != -1 && find_edge(v, tok) < 0) {
                v = st_[(size_t) v].link;
                cur_len = (v < 0) ? 0 : st_[(size_t) v].len;
            }
            if (v < 0) {
                v = 0;
                cur_len = 0;
            } else {
                v = find_edge(v, tok);
                ++cur_len;
            }
        }

        // Walk suffix links until last_end >= lo (monotonic non-decreasing along suffix links)
        int best = 0, at = -1;
        int m = std::min(cur_len, nmax);
        while (v > 0 && m >= nmin) {
            if (st_[(size_t) v].last_end >= lo) {
                best = m;
                at = st_[(size_t) v].last_end;
                break;
            }
            v = st_[(size_t) v].link;
            m = (v > 0) ? std::min(st_[(size_t) v].len, nmax) : 0;
        }

        if (best < nmin || at < 0) return {};
        std::vector<int> d;
        d.reserve((size_t) k);
        for (int j = at + 1; j < L && (int) d.size() < k && ctx[(size_t) j] < IMAGE_TOK; ++j) {
            d.push_back(ctx[(size_t) j]);
        }
        if (matched && !d.empty()) *matched = best;
        return d;
    }

private:
    struct Node {
        int len;
        int link;
        int last_end;
        int8_t deg;
        int overflow;
        int key[4];
        int val[4];
    };

    int find_edge(int v, int tok) const {
        if (v == 0) {
            auto it = root_next_.find(tok);
            return it == root_next_.end() ? -1 : it->second;
        }
        const Node& nd = st_[(size_t) v];
        if (nd.overflow >= 0) {
            const auto& mp = ovf_[(size_t) nd.overflow];
            auto it = mp.find(tok);
            return it == mp.end() ? -1 : it->second;
        }
        for (int i = 0; i < (int) nd.deg; ++i)
            if (nd.key[i] == tok) return nd.val[i];
        return -1;
    }

    void set_edge(int v, int tok, int to) {
        if (v == 0) {
            root_next_[tok] = to;
            return;
        }
        Node& nd = st_[(size_t) v];
        if (nd.overflow >= 0) {
            ovf_[(size_t) nd.overflow][tok] = to;
            return;
        }
        for (int i = 0; i < (int) nd.deg; ++i) {
            if (nd.key[i] == tok) {
                nd.val[i] = to;
                return;
            }
        }
        if (nd.deg < 4) {
            nd.key[nd.deg] = tok;
            nd.val[nd.deg] = to;
            ++nd.deg;
            return;
        }
        const int idx = (int) ovf_.size();
        std::unordered_map<int, int> mp;
        mp.reserve(8);
        for (int i = 0; i < 4; ++i) mp[nd.key[i]] = nd.val[i];
        mp[tok] = to;
        ovf_.push_back(std::move(mp));
        nd.overflow = idx;
    }

    std::vector<Node> st_;
    std::vector<std::unordered_map<int, int>> ovf_;
    std::unordered_map<int, int> root_next_;
    std::vector<int> indexed_;
    int last_ = 0;
    int win_v_ = 0;
    int win_len_ = 0;
};

inline std::vector<int> lookup_drafts_sam(IncrementalSAM& sam, const std::vector<int>& ctx, int k,
                                          int nmin = 3, int nmax = 16, int horizon = 0,
                                          int* matched = nullptr, bool trust_append = false) {
    return sam.query(ctx, k, nmin, nmax, horizon, matched, trust_append);
}

// When a reply goes over from the scan to the automaton. On a Xeon Bronze 3106 a scan costs about 1.2 ns a token it passes and an append about 340 ns, so
// building it for a new prompt costs as much as ~280 windows' scans (13 ms against 49 us at 41,000 tokens): a reply begins with the scans and goes over once
// they have cost as much as the missing tokens would. A conversation that only grew is missing its new tokens alone, and goes over after a few windows. In one
// longer than the scan reaches the automaton finds more than the scan: there a window pays for 8,192 tokens, about a quarter of its own time
struct SamTurn {
    size_t looks = 0, missing = 0, n0 = 0;
    bool on = false;
    void begin() { looks = 0, on = false; }
    bool pays(const IncrementalSAM& sam, const std::vector<int>& ctx, int scan) {
        if (on) return true;
        if (!looks++) missing = sam.missing(ctx), n0 = ctx.size();
        const size_t n = ctx.size(), add = missing + n - n0;
        return on = n > (size_t) scan ? looks * 8192 >= add : looks * n >= 280 * add;
    }
};

}  // namespace q4e
