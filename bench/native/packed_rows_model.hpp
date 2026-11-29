// Included in each engine namespace after its source-derived geometry.
constexpr int IMAGE_TOK = 1 << 30;
constexpr int T_Q8_0 = 8;

struct Tensor {
    const uint8_t* data;
    int type;
    size_t row_bytes() const { return (PLE_DIM / 32) * (type == T_Q8_0 ? 34 : 18); }
};

struct Model {
    const Tensor* ple_table;
    std::array<uint64_t, PLE_ORDERS> ple_mult;
    std::array<uint64_t, PLE_HEADS> ple_vocab, ple_off;
    int ple_eos, ple_image;
};

// This fixture isolates RAM-resident PLE preparation.
inline int env_int(const char*, int fallback) { return fallback; }

struct Engine {
    const Model& m_;
    void embed_rows(int p0, int count, const std::function<int(int)>& token, float* embedding, float* ple) const;
    void embed_token(int, int, float*) const {}
};
