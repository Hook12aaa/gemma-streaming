#!/usr/bin/env bash
# Verify the five integrity-locked research files against their SHA-256 sidecars.
# Each locked file carries an integrity block delimited by
# <!-- integrity-block:start --> / <!-- integrity-block:end -->; the sidecar
# records the SHA-256 of that block body, sealed before the measurement was taken.
# Run from anywhere: paths resolve relative to this script.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

files=(
  "$here/RESEARCH.md"
  "$here/predictions/GATE_PREDICTIONS.md"
  "$here/predictions/MEMBRANE_PREDICTIONS.md"
  "$here/predictions/RECOVERY_PREDICTIONS.md"
  "$here/predictions/SURGERY_PREDICTIONS.md"
)

verify_one() {
  local file="$1"
  # Sidecars live in predictions/ when a sibling predictions/ directory exists
  # (RESEARCH.md at the research root), else adjacent to the file (the
  # prediction files inside predictions/ itself).
  local dir sidecar
  dir=$(dirname "$file")
  if [[ -d "$dir/predictions" ]]; then
    sidecar="$dir/predictions/$(basename "$file").sha256"
  else
    sidecar="${file}.sha256"
  fi
  awk '/<!-- integrity-block:start -->/{inblock=1; next}
       /<!-- integrity-block:end -->/{inblock=0}
       inblock' "$file" > "${file}.blockbody"
  local hash recorded
  hash=$(shasum -a 256 "${file}.blockbody" | cut -d' ' -f1)
  rm "${file}.blockbody"
  recorded=$(cut -d' ' -f1 "$sidecar")
  if [[ "$hash" == "$recorded" ]]; then
    echo "INTEGRITY_OK  $(basename "$file")"
  else
    echo "BLOCKED_TAMPER $(basename "$file") expected=${recorded} got=${hash}"
    return 1
  fi
}

rc=0
for f in "${files[@]}"; do
  verify_one "$f" || rc=1
done
exit "$rc"
