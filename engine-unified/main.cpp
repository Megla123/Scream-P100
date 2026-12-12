#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

// The unchanged Strata adapter looks for supported option strings in the
// executable file it launches. Report only options the alias's module accepts.
#if defined(SCREAM_STRATA_LAYER_ALIAS)
[[gnu::used]] constexpr char adapter_options[] =
    "--prompt-cache-spread --conversation-cache-min-tokens --conversation-cache-mib --draft-costs\n"
    "--draft-fallback\n"
    "--mtp-draft-vocab FILE (or --mtp DIR\n"
    "selector codebooks: Q4_0 rows";
#elif defined(SCREAM_STRATA_SPLIT_ALIAS)
[[gnu::used]] constexpr char adapter_options[] = "--conversation-cache-mib";
#endif

int load_worker(const char* name, int argc, char** argv) {
    const auto executable = std::filesystem::read_symlink("/proc/self/exe");
    const auto record = executable.parent_path() / "scream-native.path";
    std::ifstream location(record);
    std::string root;
    if (!std::getline(location, root) || root.empty())
        throw std::runtime_error("cannot read the native module directory from " + record.string());
    const auto library = (executable.parent_path() / root / (std::string(name) + ".so")).lexically_normal();
    // CUDA runtime registrations need the selected module until process exit.
    void* handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) throw std::runtime_error(dlerror());
    auto run = reinterpret_cast<int (*)(int, char**)>(dlsym(handle, "scream_run_native"));
    if (run == nullptr) throw std::runtime_error("cannot resolve scream_run_native in " + library.string());
    if (std::strcmp(name, "strata") == 0) {
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], "--draft-costs-key") != 0) continue;
            const auto launcher_key = "engine file " + std::to_string(std::filesystem::file_size(executable)) + " bytes";
            if (argv[i + 1] != launcher_key) continue;
            // The adapter derives this key from exe. Match that policy using
            // the native engine's size, since the launcher has no draft code.
            auto worker_key = "engine file " + std::to_string(std::filesystem::file_size(library)) + " bytes";
            char* original_key = argv[i + 1];
            argv[i + 1] = worker_key.data();
            const int status = run(argc, argv);
            argv[i + 1] = original_key;
            return status;
        }
    }
    return run(argc, argv);
}

int run_megla(int argc, char** argv) {
    const char* cards = nullptr;
    int out = 1;
    for (int i = 1; i < argc; ++i) {
        const char* value = nullptr;
        if (std::strcmp(argv[i], "--inkling-cards") == 0) {
            if (++i < argc) value = argv[i];
            else throw std::invalid_argument("--inkling-cards requires 1 or 2");
        } else if (std::strncmp(argv[i], "--inkling-cards=", sizeof("--inkling-cards=") - 1) == 0) {
            value = argv[i] + sizeof("--inkling-cards=") - 1;
        } else {
            argv[out++] = argv[i];
            continue;
        }
        if (cards) throw std::invalid_argument("--inkling-cards may be supplied once");
        if (std::strcmp(value, "1") != 0 && std::strcmp(value, "2") != 0)
            throw std::invalid_argument("--inkling-cards requires 1 or 2");
        cards = value;
    }
    argv[out] = nullptr;
    return load_worker(cards && cards[0] == '1' ? "ink2_v1-one-card" : "ink2_v1", out, argv);
}

constexpr struct Backend {
    const char* name;
    const char* executable;
} backends[] = {
    {"ink2_v1", "ink2_v1"},
#ifdef SCREAM_HAS_Q4E
    {"q4e", "q4e"},
#endif
    {"strata-inkling", "strata-inkling"},
    {"strata-split", "strata-split-2"},
#ifdef SCREAM_HAS_UPSTREAM_STRATA
    {"strata", "scream-strata-layer"},
#endif
};

int check_split_build() {
#ifndef SCREAM_HAS_SSD_EXPERTS
    const char* ssd = std::getenv("FNX_SSD_EXPERTS");
    if (ssd && std::atoi(ssd) != 0) {
        std::fprintf(stderr, "strata-split: FNX_SSD_EXPERTS requires a build with -DSCREAM_UNIFIED_32G=ON\n");
        return 2;
    }
#endif
    return 0;
}

int run_backend(const Backend& backend, int argc, char** argv) {
    if (std::strcmp(backend.name, "strata-split") == 0) {
        const int status = check_split_build();
        if (status != 0) return status;
    }
    try {
        if (std::strcmp(backend.name, "ink2_v1") == 0) return run_megla(argc, argv);
        return load_worker(backend.name, argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s: %s\n", backend.name, error.what());
        return 2;
    }
}

int run_launcher(int argc, char** argv) {
    std::error_code error;
    const auto executable = std::filesystem::read_symlink("/proc/self/exe", error);
    if (error) {
        std::fprintf(stderr, "scream-p100: cannot locate this executable: %s\n", error.message().c_str());
        return 2;
    }
    const auto record = executable.parent_path() / "scream-launcher.path";
    std::ifstream location(record);
    std::string script;
    if (!std::getline(location, script) || script.empty()) {
        std::fprintf(stderr, "scream-p100: cannot read the profile launcher path from %s\n", record.c_str());
        return 2;
    }
    if (setenv("SCREAM_ENTRY_BINARY", executable.c_str(), 1) != 0) {
        std::perror("scream-p100: set launcher environment");
        return 2;
    }
    std::string launcher = (executable.parent_path() / script).lexically_normal().string();
    char python[] = "python3";
    std::vector<char*> command{python, launcher.data()};
    const int first = argc > 1 && std::strcmp(argv[1], "--configured") == 0 ? 2 : 1;
    command.insert(command.end(), argv + first, argv + argc);
    command.push_back(nullptr);
    execvp(python, command.data());
    std::perror("scream-p100: launch python3");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    const char* slash = std::strrchr(argv[0], '/');
    const char* executable = slash ? slash + 1 : argv[0];
    for (const auto& backend : backends) {
        if (std::strcmp(executable, backend.executable) == 0) {
            return run_backend(backend, argc, argv);
        }
    }
    if (std::strcmp(executable, "ink2_1c") == 0) {
        try {
            return load_worker("ink2_v1-one-card", argc, argv);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "ink2_1c: %s\n", error.what());
            return 2;
        }
    }
    if (argc == 2 && std::strcmp(argv[1], "--check-split-build") == 0) return check_split_build();
    if (argc == 2 && std::strcmp(argv[1], "--list-backends") == 0) {
        for (const auto& backend : backends) std::puts(backend.name);
        return 0;
    }
    if (argc >= 3 && std::strcmp(argv[1], "--backend") == 0) {
        for (const auto& backend : backends) {
            if (std::strcmp(argv[2], backend.name) == 0) {
                return run_backend(backend, argc - 2, argv + 2);
            }
        }
        std::fprintf(stderr, "Unknown backend %s\n", argv[2]);
        return 2;
    }
    return run_launcher(argc, argv);
}
