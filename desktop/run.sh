#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ! -x node_modules/.bin/tauri ]]; then
  npm ci
fi

if [[ "${RAW_SR_PROD:-0}" == "1" ]]; then
  npm run package -- --no-bundle
  exec ./src-tauri/target/release/raw-sr "$@"
fi

exec npm run dev -- "$@"
