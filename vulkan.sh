#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
pkg install -y vulkan-headers vulkan-loader-android shaderc
make CXX=clang++ vulkan
python server.py bench --backend auto
