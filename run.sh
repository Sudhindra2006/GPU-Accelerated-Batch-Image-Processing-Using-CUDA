#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "Usage: ./run.sh <input_directory> <output_directory>"
  exit 1
fi
make
./build/sobel_batch "$1" "$2"
