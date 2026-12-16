#!/bin/bash
# Regenerate the hashed uv lock files that ddistro_component installs from, one per PyTorch channel.
# Usage: scripts/lock.sh [path/to/uv]   (uv 0.13.15, the version DwemerDistro Core pins)
set -euo pipefail

cd "$(dirname "$0")/.."
uv="${1:-uv}"
input="$(mktemp)"
constraints="$(mktemp)"
trap 'rm -f "$input" "$constraints"' EXIT
{ grep -vE '^\s*#|^\s*$' requirements.txt; printf 'torch\ntorchvision\ntorchaudio\n'; } > "$input"
mkdir -p locks
compile() {
    "$uv" pip compile --quiet --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
        --torch-backend "$1" --generate-hashes --no-header --no-annotate "$input" -o "locks/$1.txt" "${@:2}"
}
for channel in cu130 cu128 cpu; do
    compile "$channel"
    # torchaudio 2.11 is built against newer torch; a channel whose newest torch is older (cu128 stops at 2.9)
    # needs the torchaudio of its own release, or torchaudio fails to load (undefined symbol).
    torch="$(sed -n 's/^torch==\([0-9]*\.[0-9]*\)\..*/\1/p' "locks/$channel.txt")"
    if [ "$(printf '%s\n2.11\n' "$torch" | sort -V | head -n 1)" != "2.11" ]; then
        printf 'torchaudio==%s.*\n' "$torch" > "$constraints"
        compile "$channel" -c "$constraints"
    fi
done
