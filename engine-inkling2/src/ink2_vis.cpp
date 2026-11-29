// ink2_vis.cpp (2026-11-21, p17): Inkling 2's image encoder for ink2_server.py, through llama.cpp's mtmd (the mmproj GGUF, its
// preprocessing and ViT, the same code llama-server runs). Loads the text model's vocabulary only (mtmd wants the model for
// its input width) and the projector, then reads lines "IMAGE_PATH OUT_PATH" on stdin; for each it writes the image's rows
// (n_tokens x n_embd f32) to OUT_PATH and prints "ok N_TOKENS N_EMBD MS", or "err CATEGORY". Runs on the CPU unless --gpu
// with a CUDA backend available. CUDA_VISIBLE_DEVICES selects the card for this process.
#include "ggml-backend.h"
//   ink2_vis --mmproj M.gguf --model Inkling.gguf [--threads N] [--gpu] [--warmup] [--max-tokens N]
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>


static const float * encode_bitmap(mtmd_context * ctx, const mtmd_bitmap * bitmap, size_t & n_tokens) {
    const char * marker = mtmd_default_marker();
    mtmd_input_text text{marker, std::strlen(marker), false, true};
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    const int rc = mtmd_tokenize(ctx, chunks.get(), &text, &bitmap, 1);
    if (rc != 0) {
        std::fprintf(stderr, "ink2_vis: image preprocessing failed (%d)\n", rc);
        return nullptr;
    }
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks.get()); ++c) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.get(), c);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        if (n_tokens != 0 && mtmd_encode_chunk(ctx, chunk) == 0) return mtmd_get_output_embd(ctx);
        break;
    }
    std::fprintf(stderr, "ink2_vis: image encoding failed\n");
    return nullptr;
}

static bool warmup_projector(mtmd_context * ctx, int n_embd) {
    // A screenshot-sized image exercises graph allocation and computation.
    // mtmd's initialization warmup only reserves the graph.
    constexpr uint32_t width = 1600, height = 900;
    const std::vector<unsigned char> pixels(size_t(width) * height * 3, 127);
    mtmd::bitmap_ptr bitmap(mtmd_bitmap_init(width, height, pixels.data()));
    size_t n_tokens = 0;
    const float * embeddings = encode_bitmap(ctx, bitmap.get(), n_tokens);
    return embeddings && std::all_of(embeddings, embeddings + n_tokens * n_embd,
                                     [](float value) { return std::isfinite(value); });
}

static bool read_image(const std::string & path, std::vector<unsigned char> & data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size < 0) return false;
    data.resize(static_cast<size_t>(size));
    file.seekg(0);
    return bool(file.read(reinterpret_cast<char *>(data.data()), data.size()));
}

static bool write_embeddings(const std::string & path, const float * embeddings, size_t count) {
    FILE * file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool written = std::fwrite(embeddings, sizeof(float), count, file) == count;
    const bool closed = std::fclose(file) == 0;
    return written && closed;
}

int main(int argc, char ** argv) {
    std::string mmproj, model;
    int threads = (int) std::thread::hardware_concurrency(), max_tokens = 0;
    bool gpu = false, warmup = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--mmproj") mmproj = nx();
        else if (a == "--model") model = nx();
        else if (a == "--threads") threads = std::stoi(nx());
        else if (a == "--max-tokens") max_tokens = std::stoi(nx());
        else if (a == "--gpu") gpu = true;
        else if (a == "--warmup") warmup = true;
    }
    if (mmproj.empty() || model.empty()) {
        std::fprintf(stderr, "usage: ink2_vis --mmproj M.gguf --model Inkling.gguf [--threads N] [--gpu] [--warmup] [--max-tokens N]\n");
        return 2;
    }
    llama_backend_init();
    ggml_backend_dev_t device = gpu ? ggml_backend_dev_by_name("CUDA0") : nullptr;
    if (gpu && !device) {
        std::fprintf(stderr, "ink2_vis: --gpu requires a visible CUDA device and a CUDA-enabled helper build\n");
        return 1;
    }
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> lm(
        llama_model_load_from_file(model.c_str(), mp), llama_model_free);
    if (!lm) {
        std::fprintf(stderr, "ink2_vis: cannot load %s\n", model.c_str());
        return 1;
    }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.device = device;
    cp.n_threads = threads;
    cp.print_timings = false;
    cp.warmup = false;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    mtmd::context_ptr ctx(mtmd_init_from_file(mmproj.c_str(), lm.get(), cp));
    if (!ctx || !mtmd_support_vision(ctx.get())) {
        std::fprintf(stderr, "ink2_vis: cannot load the projector %s\n", mmproj.c_str());
        return 1;
    }
    int n_embd = llama_model_n_embd_inp(lm.get());
    if (n_embd <= 0) n_embd = 2304;   // the vocabulary-only load has no hparams width; Inkling 2 Mini's embedding_length
    if (warmup && !warmup_projector(ctx.get(), n_embd)) {
        std::fprintf(stderr, "ink2_vis: projector readiness encode failed\n");
        return 1;
    }
    std::printf("ready %d%s%s\n", n_embd, gpu ? " gpu" : "", warmup ? " warmed" : "");
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string img, out;
        in >> img >> out;
        if (img.empty() || out.empty()) {
            std::printf("err protocol\n");
            std::fflush(stdout);
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<unsigned char> data;
        if (!read_image(img, data)) {
            std::printf("err read\n");
            std::fflush(stdout);
            return 1;
        }
        mtmd_helper_bitmap_wrapper decoded{};
        if (!data.empty()) {
            decoded = mtmd_helper_bitmap_init_from_buf(ctx.get(), data.data(), data.size(), false,
                                                       mtmd_helper_init_opt_default());
        }
        mtmd_helper::video_ptr video(decoded.video_ctx);
        mtmd::bitmap_ptr bitmap(decoded.bitmap);
        if (!bitmap || mtmd_bitmap_is_audio(bitmap.get())) {
            std::printf("err input\n");
            std::fflush(stdout);
            continue;
        }
        size_t n_tokens = 0;
        const float * embeddings = encode_bitmap(ctx.get(), bitmap.get(), n_tokens);
        if (!embeddings) {
            std::printf("err encode\n");
            std::fflush(stdout);
            return 1;
        }
        if (!write_embeddings(out, embeddings, n_tokens * n_embd)) {
            std::printf("err write\n");
            std::fflush(stdout);
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("ok %zu %d %.0f\n", n_tokens, n_embd, ms);
        std::fflush(stdout);
    }
    return 0;
}
