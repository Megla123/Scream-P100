#pragma once

#include "session.hpp"
#include "speculative_window.hpp"

#include <algorithm>

namespace fnx {

// For a known draft distribution q, accept with min(1, p / q). On rejection,
// draw from normalized max(0, p - q). An empty q denotes a fixed proposal.
template <typename Distribution>
int sample_speculative_window(const int* window, int rows, int* tokens, const std::vector<Dist>& drafts,
                              std::mt19937_64& rng, std::uniform_real_distribution<double>& unif, Distribution&& target) {
    return scream::verify_speculative_window(rows, [&](int row, bool has_draft) {
        Dist p = target(row);
        if (has_draft) {
            const int proposal = window[row + 1];
            const Dist& q = drafts[row];
            const bool fixed = q.ids.empty();
            if (unif(rng) * (fixed ? 1.0 : q.prob(proposal)) < p.prob(proposal)) {
                tokens[row] = proposal;
                return true;
            }
            const Dist original = p;
            double rest = 0.0;
            for (size_t i = 0; i < p.ids.size(); ++i) {
                const double qi = fixed ? (p.ids[i] == proposal ? 1.0 : 0.0) : q.prob(p.ids[i]);
                p.p[i] = std::max(0.0, p.p[i] - qi);
                rest += p.p[i];
            }
            // Rounding can cause rejection with p == q. Keep the original distribution then.
            if (rest > 1e-12) for (double& prob : p.p) prob /= rest;
            else p = original;
        }
        tokens[row] = draw(p, unif(rng));
        return false;
    });
}

}  // namespace fnx
