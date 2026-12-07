// q4e-mock: the serving side (q4e_serve.cpp) over a toy engine on the CPU, so the protocol and Strata's server can be tested on
// any machine without the cards. The engine's own arguments (--serve --native MODEL ...; the model file is not read).
//
// The toy model answers from a script (Q4E_MOCK_SCRIPT, read again whenever it changes), lines of:
//   when <ids csv>    a rule's trigger
//   reply <ids csv>   its reply (the rule ends here)
//   eos <id>          the token after every reply (default 248046, Qwen4's <|im_end|>)
// The rule whose trigger ends latest in the conversation answers: its reply from where the conversation already continues
// it, then eos. No rule: the reply 1000, 1001, ..., 1023 and eos.
// As a hybrid model, it can go back only to copies of its recurrent states: rewind(p) keeps every token when p is the end,
// else lands on a multiple of Q4E_MOCK_CKPT (256). A prompt is read in chunks of Q4E_MOCK_CHUNK tokens (64), Q4E_MOCK_CHUNK_MS
// each (0); a window takes Q4E_MOCK_TOKEN_MS (0) and holds up to Q4E_MOCK_WINDOW tokens (16). The draft layer (--spec):
// the true continuation with every Q4E_MOCK_DRAFT_MISS-th draft (5) wrong. A row's logits: 10 for its token, 10 - m and
// 9.5 - m for two others (m: Q4E_MOCK_MARGIN, 2; a sampled reply keeps to the script with 40), 0 for the rest.
// Q4E_MOCK_LOG: a JSON line for every rewind and prompt read (the tests read what the engine got).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include "q4e_serve.hpp"

namespace {

int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) : def;
}

std::vector<int> csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');)
        if (!t.empty()) out.push_back(std::stoi(t));
    return out;
}

class Mock : public q4e::ServeEngine {
public:
    explicit Mock(const q4e::ServeArgs& a)
        : ctx_(a.max_ctx), vocab_(env_int("Q4E_MOCK_VOCAB", 248320)), window_(std::max(1, env_int("Q4E_MOCK_WINDOW", 16))),
          ckpt_(std::max(1, env_int("Q4E_MOCK_CKPT", 256))), chunk_(std::max(1, env_int("Q4E_MOCK_CHUNK", 64))),
          chunk_ms_(env_int("Q4E_MOCK_CHUNK_MS", 0)), token_ms_(env_int("Q4E_MOCK_TOKEN_MS", 0)),
          miss_(std::max(1, env_int("Q4E_MOCK_DRAFT_MISS", 5))), margin_((float) env_int("Q4E_MOCK_MARGIN", 2)), mtp_(a.spec > 0), vision_(a.vision) {
        if (const char* p = std::getenv("Q4E_MOCK_SCRIPT")) script_path_ = p;
        if (const char* p = std::getenv("Q4E_MOCK_LOG")) log_path_ = p;
        row_.assign((size_t) vocab_, 0.f);
        load_script();
    }

    int vocab() const override { return vocab_; }
    int max_context() const override { return ctx_; }
    bool is_eos(int t) const override { return t == 248046 || t == 248044 || t == eos_; }
    int max_window() const override { return window_; }
    const std::vector<int>& tokens() const override { return toks_; }
    // pictures (--vision): rows of 8 floats; the log shows each picture's cell, grid and first value (null rows: -1)
    int image_pad() const override { return vision_ ? 248056 : -1; }
    int image_width() const override { return vision_ ? 8 : 0; }
    void set_images(const std::vector<q4e::Image>& images) override {
        if (!images.empty() && !vision_) throw std::runtime_error("q4e-mock: images need --vision");
        std::string s;
        for (const q4e::Image& im : images)
            s += std::string(s.empty() ? "" : ",") + "[" + std::to_string(im.cell) + "," + std::to_string(im.n) + "," + std::to_string(im.nx) +
                 "," + std::to_string(im.ny) + "," + (im.rows ? std::to_string(im.rows[0]) : std::string("-1")) + "]";
        log("{\"ev\":\"images\",\"images\":[" + s + "]}");
    }

    int rewind(int p) override {
        const int kept = p >= (int) toks_.size() ? (int) toks_.size() : p / ckpt_ * ckpt_;
        toks_.resize((size_t) kept);
        log("{\"ev\":\"rewind\",\"p\":" + std::to_string(p) + ",\"kept\":" + std::to_string(kept) + "}");
        return kept;
    }

    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        load_script();
        const int from = (int) toks_.size();
        int done = 0;
        bool stopped = false;
        while (done < n) {
            const int c = std::min(chunk_, n - done);
            if (chunk_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(chunk_ms_));
            toks_.insert(toks_.end(), ids + done, ids + done + c);
            done += c;
            if (!chunk_done(done)) {
                stopped = done < n;
                if (stopped) break;
            }
        }
        std::string all;
        for (int t : toks_) all += (all.empty() ? "" : ",") + std::to_string(t);
        log("{\"ev\":\"read\",\"from\":" + std::to_string(from) + ",\"n\":" + std::to_string(n) + ",\"done\":" + std::to_string(done) +
            ",\"stopped\":" + (stopped ? "true" : "false") + ",\"tokens\":[" + all + "]}");
        if (stopped) return -1;
        rows_.assign(1, predict(toks_));
        return rows_[0];
    }

    void verify(const int* win, int n, int* next) override {
        if (n < 1 || n > window_) throw std::runtime_error("q4e-mock: window of " + std::to_string(n));
        if ((int) toks_.size() + n > ctx_) throw std::runtime_error("q4e-mock: the window passes the context");
        if (token_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(token_ms_));
        win_.assign(win, win + n);
        rows_.clear();
        std::vector<int> h = toks_;
        for (int i = 0; i < n; ++i) {
            h.push_back(win[i]);
            rows_.push_back(next[i] = predict(h));
        }
    }

    void commit(int a) override {
        if (a < 0 || a >= (int) win_.size()) throw std::runtime_error("q4e-mock: commit(" + std::to_string(a) + ") after a window of " + std::to_string(win_.size()));
        toks_.insert(toks_.end(), win_.begin(), win_.begin() + a + 1);
        win_.clear();
    }

    const float* logits(int r) override {
        for (int i : hot_) row_[(size_t) i] = 0.f;
        const int t = rows_.at((size_t) r);
        hot_ = {t, (t + 1) % vocab_, (t + 7) % vocab_};
        row_[(size_t) hot_[0]] = 10.f;
        row_[(size_t) hot_[1]] = 10.f - margin_;
        row_[(size_t) hot_[2]] = 9.5f - margin_;
        return row_.data();
    }

    int draft(int last, int k, int* out) override {
        if (!mtp_) return 0;
        std::vector<int> h = toks_;
        h.push_back(last);
        for (int i = 0; i < k; ++i) {
            int t = predict(h);
            if (++drafted_ % miss_ == 0) t = (t + 1) % vocab_;
            out[i] = t;
            h.push_back(t);
        }
        return k;
    }

    std::string info() const override { return "mock=1"; }

private:
    struct Rule {
        std::vector<int> when, reply;
    };

    // the toy model: the next token after h
    int predict(const std::vector<int>& h) const {
        static const std::vector<int> fallback = [] {
            std::vector<int> v;
            for (int i = 0; i < 24; ++i) v.push_back(1000 + i);
            return v;
        }();
        const std::vector<int>* reply = &fallback;
        size_t from = 0;   // the reply starts after this position
        size_t best = 0;
        for (const Rule& r : rules_) {
            const size_t w = r.when.size();
            if (w == 0 || w > h.size()) continue;
            for (size_t end = h.size(); end >= w; --end)
                if (std::equal(r.when.begin(), r.when.end(), h.begin() + (long) (end - w))) {
                    if (end >= best) {
                        best = end;
                        reply = &r.reply;
                        from = end;
                    }
                    break;
                }
        }
        // the longest start of the reply that h already ends with, after the trigger
        const size_t most = std::min(reply->size(), h.size() - from);
        for (size_t k = most + 1; k-- > 0;)
            if (std::equal(reply->begin(), reply->begin() + (long) k, h.end() - (long) k))
                return k < reply->size() ? (*reply)[k] : eos_;
        return eos_;
    }

    void load_script() {
        if (script_path_.empty()) return;
        struct stat st {};
        if (stat(script_path_.c_str(), &st) != 0) throw std::runtime_error("q4e-mock: no script " + script_path_);
        if ((long long) st.st_mtime == script_mtime_ && (long long) st.st_size == script_size_) return;
        std::ifstream f(script_path_);
        std::vector<Rule> rules;
        Rule cur;
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("when ", 0) == 0) cur.when = csv_ints(line.substr(5));
            else if (line.rfind("reply ", 0) == 0) {
                cur.reply = csv_ints(line.substr(6));
                rules.push_back(cur);
                cur = Rule{};
            } else if (line.rfind("eos ", 0) == 0) eos_ = std::stoi(line.substr(4));
        }
        rules_ = std::move(rules);
        script_mtime_ = (long long) st.st_mtime;
        script_size_ = (long long) st.st_size;
        std::fprintf(stderr, "q4e-mock: script %s: %zu rules\n", script_path_.c_str(), rules_.size());
    }

    void log(const std::string& line) const {
        if (log_path_.empty()) return;
        if (std::FILE* f = std::fopen(log_path_.c_str(), "a")) {
            std::fprintf(f, "%s\n", line.c_str());
            std::fclose(f);
        }
    }

    const int ctx_, vocab_, window_, ckpt_, chunk_, chunk_ms_, token_ms_, miss_;
    const float margin_;
    const bool mtp_, vision_;
    int eos_ = 248046;
    long drafted_ = 0;
    std::string script_path_, log_path_;
    long long script_mtime_ = -1, script_size_ = -1;
    std::vector<Rule> rules_;
    std::vector<int> toks_, win_, rows_, hot_;
    std::vector<float> row_;
};

}  // namespace

int main(int argc, char** argv) {
    int code = 2;
    try {
        if (!q4e::wants_serve(argc, argv)) throw std::runtime_error("q4e-mock runs as --serve (with Strata's engine arguments)");
        const q4e::ServeArgs a = q4e::parse_serve_args(argc, argv);
        Mock m(a);
        std::fprintf(stderr, "q4e-mock: context %d, window %d, lookup %d, MTP %d\n", m.max_context(), m.max_window(), a.lookup, a.spec);
        code = q4e::serve(m, a);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "q4e-mock: %s\n", ex.what());
    }
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(code);   // the stdin reader may still wait for a line
}
