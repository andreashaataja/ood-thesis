#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "Downloading checkpoints into ${ROOT}/thesis/checkpoints..."

mkdir -p "${ROOT}/thesis/checkpoints/deeplabv3plus"
mkdir -p "${ROOT}/thesis/checkpoints/segformer"

DL="https://download.openmmlab.com/mmsegmentation/v0.5"

download_file() {
  local url="$1"
  local out="$2"

  if command -v curl >/dev/null 2>&1; then
    if [[ "${OS:-}" == "Windows_NT" || "$(uname -s 2>/dev/null || true)" =~ MINGW|MSYS|CYGWIN ]]; then
      curl --ssl-no-revoke -fL --retry 3 --retry-delay 2 -o "$out" "$url"
    else
      curl -fL --retry 3 --retry-delay 2 -o "$out" "$url"
    fi
    return
  fi

  if command -v wget >/dev/null 2>&1; then
    wget -O "$out" "$url"
    return
  fi

  if command -v powershell.exe >/dev/null 2>&1; then
    powershell.exe -NoProfile -Command "Invoke-WebRequest -Uri '$url' -OutFile '$out'"
    return
  fi

  echo "No supported download command found (curl, wget, powershell.exe)." >&2
  return 1
}

echo "Downloading DeepLabV3+ checkpoint..."
download_file \
  "${DL}/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth" \
  "${ROOT}/thesis/checkpoints/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth"

echo "Downloading SegFormer checkpoint..."
download_file \
  "${DL}/segformer/segformer_mit-b5_8x1_1024x1024_160k_cityscapes/segformer_mit-b5_8x1_1024x1024_160k_cityscapes_20211206_072934-87a052ec.pth" \
  "${ROOT}/thesis/checkpoints/segformer/segformer_mit-b5_8x1_1024x1024_160k_cityscapes_20211206_072934-87a052ec.pth"

echo "Download complete."
