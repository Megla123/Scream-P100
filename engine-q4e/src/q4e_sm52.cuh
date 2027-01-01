// q4e on Maxwell (sm_52) and Kepler (sm_35, sm_37): delegates to the shared f16 shim header in scripts/.
// An sm_52 / sm_35 / sm_37 build is always a Q4E_TITAN build (build.sh), so the prompt path runs in f32 and these f16
// shims exist so the unused f16 kernels compile cleanly. Inert on sm_53+.
#pragma once
#include "../../scripts/kepler_fp16_compat.cuh"
