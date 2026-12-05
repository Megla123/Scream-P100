#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
legacy="$here/../engine-inkling2/run.sh"
# Keep the original script path as $0 so it resolves its helpers normally.
script=$(patch --silent --fuzz=0 --output=- "$legacy" "$here/inkling-launcher.patch")
exec bash -c "$script" "$legacy" "$@"
