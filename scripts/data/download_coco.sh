#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 {train2017|val2017|test2017|annotations_trainval2017}" >&2
  exit 2
fi

folder=zips
case "$1" in
  train2017) md5=cced6f7f71b7629ddf16f17bbcfab6b2 ;;
  val2017) md5=442b8da7639aecaf257c1dceb8ba8c80 ;;
  test2017) md5=77ad2c53ac5d0aea611d422c0938fb35 ;;
  annotations_trainval2017)
    folder=annotations
    md5=f4bbac642086de4f52a3fdda2de5fa2c
    ;;
  *)
    echo "Error: unknown COCO archive: $1" >&2
    exit 2
    ;;
esac

archive_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/data/raw/coco2017/archives"
mkdir -p "$archive_dir"

aria2c \
  --dir="$archive_dir" \
  --continue=true \
  --max-connection-per-server=8 \
  --split=8 \
  --min-split-size=20M \
  --max-tries=10 \
  --retry-wait=5 \
  --auto-file-renaming=false \
  --check-integrity=true \
  --checksum="md5=$md5" \
  "http://images.cocodataset.org/$folder/$1.zip"
