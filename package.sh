#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Avoid reusing build/lib after moving or removing Python packages.
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
python setup.py egg_info --egg-base "$scratch" build --build-base "$scratch/build" \
    bdist_wheel --bdist-dir "$scratch/wheel" --dist-dir dist
