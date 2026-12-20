"""Compile a Vulkan 1.0 compute shader and atomically install its C initializer."""
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def build(source, target):
    commands = [
        ('glslc', '-c', '--target-env=vulkan1.0', '-O'),
        ('glslang', '-V', '--target-env', 'vulkan1.0'),
        ('glslangValidator', '-V', '--target-env', 'vulkan1.0'),
    ]
    tried = set()
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        for command in commands:
            exe = shutil.which(command[0])
            if not exe or Path(exe).resolve() in tried:
                continue
            tried.add(Path(exe).resolve())
            out = Path(tmp) / (command[0] + '.spv')
            print('Shader compiler:', command[0], flush=True)
            result = subprocess.run([*command, source, '-o', out])
            if result.returncode or not out.is_file():
                continue
            data = out.read_bytes()
            if len(data) < 20 or len(data) % 4 or data[:4] != b'\x03\x02\x23\x07':
                continue
            words = (f'0x{v:08x}' for v, in struct.iter_unpack('<I', data))
            inc = Path(tmp) / 'shader.inc'
            inc.write_text('{\n' + ',\n'.join(words) + '\n}\n')
            inc.replace(target)
            return
    raise SystemExit('Shader build failed. Check Termux packages: pkg upgrade && bash vulkan.sh')


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]))
