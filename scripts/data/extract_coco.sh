#!/usr/bin/env bash
set -euo pipefail

if ! command -v unzip >/dev/null 2>&1; then
  echo "Error: unzip is not installed." >&2
  exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
dataset_dir="$repo_root/data/raw/coco2017"
archive_dir="$dataset_dir/archives"

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 {train2017|val2017|test2017|annotations}" >&2
  exit 2
fi

split="$1"
case "$split" in
  train2017 | val2017 | test2017) archive_name="$split.zip" ;;
  annotations) archive_name="annotations_trainval2017.zip" ;;
  *)
    echo "Error: unknown COCO target: $split" >&2
    exit 2
    ;;
esac

archive="$archive_dir/$archive_name"
if [[ ! -f "$archive" ]]; then
  echo "Error: archive not found: $archive" >&2
  exit 1
fi

echo "Checking $archive_name"
unzip -tq "$archive"

echo "Extracting $archive_name"
unzip -qo "$archive" -d "$dataset_dir"

echo "$split is ready in $dataset_dir/$split"
