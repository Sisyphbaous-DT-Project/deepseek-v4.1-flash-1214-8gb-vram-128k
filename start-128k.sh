#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec python3 -B ./serve-1214.py --task read --context 132096 --group 8192 --host-sampling --online-plan --pair-refit --prefill-history half --adapt-readers "$@"
