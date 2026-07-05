#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python3 run_local_demo.py --auto-port "$@"
