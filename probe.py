"""Read-only runtime diagnostics: CPU ISA, RAM, thermals, Vulkan, OpenCL, QNN/HTP. No root required."""
import ctypes as C
import os
import subprocess
import sys
from pathlib import Path


def load(name):
    home_qnn = str(Path.home() / '.dearqwen' / 'qnn') + '/'
    for prefix in ('', home_qnn, '/vendor/lib64/'):
        try:
            return C.CDLL(prefix + name)
        except OSError as exc:
            last = str(exc)
    raise RuntimeError(last)


def inspect_system():
    print('Platform:', os.uname().sysname, os.uname().machine) if hasattr(os, 'uname') else print('Platform:', sys.platform)
    meminfo = Path('/proc/meminfo')
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith(('MemTotal:', 'MemAvailable:', 'SwapTotal:')):
                print(line)
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith('Features'):
                feats = set(line.split(':', 1)[1].split())
                wanted = [k for k in ('asimd', 'fp', 'fphp', 'asimdhp', 'asimddp', 'i8mm', 'bf16') if k in feats]
                print('CPU ISA:', ' '.join(wanted))
                break
    tz_root = Path('/sys/class/thermal')
    if tz_root.is_dir():
        max_c = None
        for z in tz_root.glob('thermal_zone*/temp'):
            try:
                v = int(z.read_text().strip())
                if 0 < v < 200:
                    v *= 1000
                if 15000 <= v <= 130000:
                    c = v / 1000.0
                    if max_c is None or c > max_c:
                        max_c = c
            except OSError:
                pass
            except ValueError:
                pass
        if max_c is not None:
            print(f'Max thermal zone: {max_c:.1f} C')
    fastrpc = Path('/dev/fastrpc-cdsp')
    print('/dev/fastrpc-cdsp:', 'exists (rw=' + str(os.access(fastrpc, os.R_OK | os.W_OK)) + ')' if fastrpc.exists() else 'absent/hidden')
    qnn_dir = Path.home() / '.dearqwen' / 'qnn'
    print('~/.dearqwen/qnn:', sorted(p.name for p in qnn_dir.glob('*.so')) if qnn_dir.is_dir() else 'absent')


def inspect(kind):
    if kind == 'system':
        inspect_system()
    elif kind == 'vulkan':
        lib = load('libvulkan.so')
        class AppInfo(C.Structure):
            _fields_ = [('sType', C.c_int), ('pNext', C.c_void_p), ('pApp', C.c_char_p),
                        ('appVer', C.c_uint32), ('pEng', C.c_char_p), ('engVer', C.c_uint32), ('apiVer', C.c_uint32)]
        class InstInfo(C.Structure):
            _fields_ = [('sType', C.c_int), ('pNext', C.c_void_p), ('flags', C.c_uint32),
                        ('pAppInfo', C.POINTER(AppInfo)), ('nLayer', C.c_uint32), ('ppLayer', C.c_void_p),
                        ('nExt', C.c_uint32), ('ppExt', C.c_void_p)]
        inst = C.c_void_p()
        ci = InstInfo(1, None, 0, None, 0, None, 0, None)
        rc = lib.vkCreateInstance(C.byref(ci), None, C.byref(inst))
        print('Vulkan vkCreateInstance status:', rc)
        if rc == 0:
            cnt = C.c_uint32()
            lib.vkEnumeratePhysicalDevices(inst, C.byref(cnt), None)
            print('Vulkan physical devices:', cnt.value)
            lib.vkDestroyInstance(inst, None)
    elif kind == 'opencl':
        lib = load('libOpenCL.so')
        ids = (C.c_void_p * 16)()
        n = C.c_uint()
        code = lib.clGetPlatformIDs(16, ids, C.byref(n))
        print('OpenCL platforms:', n.value, 'status:', code)
        for platform in ids[:min(n.value, 16)]:
            dev = C.c_void_p()
            rc = lib.clGetDeviceIDs(C.c_void_p(platform), C.c_uint64(4), 1, C.byref(dev), None)
            if rc:
                print('GPU status:', rc)
                continue
            name = C.create_string_buffer(256)
            rc = lib.clGetDeviceInfo(dev, 0x102b, C.c_size_t(256), name, None)
            print('OpenCL GPU:', name.value.decode(errors='replace'), 'status:', rc)
    elif kind == 'htp':
        lib = load('libQnnHtp.so')
        providers = C.c_void_p()
        count = C.c_uint32()
        get = lib.QnnInterface_getProviders
        get.restype = C.c_uint64
        get.argtypes = [C.POINTER(C.c_void_p), C.POINTER(C.c_uint32)]
        rc = get(C.byref(providers), C.byref(count))
        print('QNN HTP providers:', count.value, 'status:', rc, '(enumeration only)')
    else:
        load(kind)
        print(kind, 'load OK')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        for kind in ['system', 'vulkan', 'opencl', 'htp', 'libQnnHtpV75Stub.so', 'libcdsprpc.so']:
            try:
                result = subprocess.run([sys.executable, __file__, kind], timeout=15)
                if result.returncode:
                    print(kind, 'exit', result.returncode)
            except subprocess.TimeoutExpired:
                print(kind, 'timeout')
    else:
        try:
            inspect(sys.argv[1])
        except (RuntimeError, AttributeError, OSError) as exc:
            print(sys.argv[1], str(exc))
