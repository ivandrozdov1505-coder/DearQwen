#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -m) != aarch64 ]] || ! command -v pkg >/dev/null; then
    echo "Use a 64-bit Termux session" >&2
    exit 1
fi
pkg install -y python python-pip clang make curl libc++
python -m pip install regex
export CXX=clang++
make
python -c 'from engine import native; native()'
if [[ ${1:-} == --download ]]; then
    python download.py
    python server.py check
fi
