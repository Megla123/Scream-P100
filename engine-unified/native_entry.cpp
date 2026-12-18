int SCREAM_NATIVE_ENTRY(int argc, char** argv);

extern "C" int scream_run_native(int argc, char** argv) {
    return SCREAM_NATIVE_ENTRY(argc, argv);
}
