#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for command in node npm cargo rustc; do
  if ! command -v "$command" >/dev/null 2>&1; then
    printf 'Required command not found: %s. See the Tauri prerequisites in README.md.\n' "$command" >&2
    exit 1
  fi
done

exec bash "$root/desktop/run.sh" "$@"
