#!/usr/bin/env bash
# Fetch the exact ESM-2 650M revision MIMIQ's Models 2 and 3 were run with,
# and verify every file against the sha256 pinned in the FILES array below, which
# is also what mimiq/esm2.py re-checks on every load.

# Usage:  scripts/download_esm2.sh [TARGET_DIR]
# Default TARGET_DIR: ./esm2_t33_650M_UR50D_08e4846e
#
# Afterwards, point MIMIQ at it:
#     export MIMIQ_ESM2_DIR=<TARGET_DIR>
set -euo pipefail

REPO_ID="facebook/esm2_t33_650M_UR50D"
REVISION="08e4846e537177426273712802403f7ba8261b6c"
BASE="https://huggingface.co/${REPO_ID}/resolve/${REVISION}"
TARGET="${1:-$(pwd)/esm2_t33_650M_UR50D_08e4846e}"

# file  bytes  sha256
FILES=(
  "model.safetensors        2609506392 a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"
  "config.json                     724 539095c22efc52a09d6147074ba4ca119f76a890df5901213b2b55f7d2f96b2b"
  "vocab.txt                        93 0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03"
  "tokenizer_config.json            95 7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad"
  "special_tokens_map.json         125 3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1"
)

total=0
for spec in "${FILES[@]}"; do
  read -r _ bytes _ <<<"$spec"
  total=$((total + bytes))
done
human=$(awk -v b="$total" 'BEGIN{printf "%.2f", b/1073741824}')
cat <<MSG
ESM-2 download
  repository : ${REPO_ID}
  revision   : ${REVISION}
  files      : ${#FILES[@]}
  total size : ${total} bytes (${human} GiB)
  target     : ${TARGET}

The weights alone are $(awk 'BEGIN{printf "%.2f", 2609506392/1073741824}') GiB. 
MSG
sleep 5

mkdir -p "$TARGET"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

fail=0
for spec in "${FILES[@]}"; do
  read -r name bytes want <<<"$spec"
  dest="${TARGET}/${name}"
  if [[ -f "$dest" ]] && [[ "$(stat -c %s "$dest" 2>/dev/null || stat -f %z "$dest")" == "$bytes" ]] \
     && [[ "$(sha256_of "$dest")" == "$want" ]]; then
    echo "OK (cached)  ${name}"
    continue
  fi
  echo "fetching     ${name}  (${bytes} bytes)"
  curl --fail --location --progress-bar --output "${dest}.part" "${BASE}/${name}?download=true"
  got_size=$(stat -c %s "${dest}.part" 2>/dev/null || stat -f %z "${dest}.part")
  if [[ "$got_size" != "$bytes" ]]; then
    echo "FAIL ${name}: got ${got_size} bytes, expected ${bytes}" >&2
    rm -f "${dest}.part"; fail=1; continue
  fi
  got=$(sha256_of "${dest}.part")
  if [[ "$got" != "$want" ]]; then
    echo "FAIL ${name}: sha256 ${got}, expected ${want}" >&2
    rm -f "${dest}.part"; fail=1; continue
  fi
  mv "${dest}.part" "$dest"
  echo "OK           ${name}"
done

if [[ "$fail" -ne 0 ]]; then
  echo "ESM-2 download INCOMPLETE -- see the failures above. Nothing was installed." >&2
  exit 1
fi

cat <<MSG

All ${#FILES[@]} files verified against revision ${REVISION}.

  export MIMIQ_ESM2_DIR="${TARGET}"

MSG
