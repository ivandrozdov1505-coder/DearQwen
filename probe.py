"""Read-only runtime diagnostics. No root or model files required."""
import ctypes as C
import subprocess
import sys

def load(name):
    for prefix in ('','/vendor/lib64/'):
        try:
            return C.CDLL(prefix+name)
        except OSError as exc:
            last=str(exc)
    raise RuntimeError(last)

def inspect(kind):
    if kind=='opencl':
        lib=load('libOpenCL.so')
        ids=(C.c_void_p*16)()
        n=C.c_uint()
        code=lib.clGetPlatformIDs(16,ids,C.byref(n))
        print('OpenCL platforms:',n.value,'status:',code)
        for platform in ids[:min(n.value,16)]:
            dev=C.c_void_p()
            rc=lib.clGetDeviceIDs(C.c_void_p(platform),C.c_uint64(4),1,C.byref(dev),None)
            if rc:
                print('GPU status:',rc)
                continue
            name=C.create_string_buffer(256)
            rc=lib.clGetDeviceInfo(dev,0x102b,C.c_size_t(256),name,None)
            print('OpenCL GPU:',name.value.decode(errors='replace'),'status:',rc)
    elif kind=='htp':
        lib=load('libQnnHtp.so')
        providers=C.c_void_p()
        count=C.c_uint32()
        get=lib.QnnInterface_getProviders
        get.restype=C.c_uint64
        get.argtypes=[C.POINTER(C.c_void_p),C.POINTER(C.c_uint32)]
        rc=get(C.byref(providers),C.byref(count))
        print('QNN HTP providers:',count.value,'status:',rc,'(enumeration only)')
    else:
        load(kind)
        print(kind,'load OK')

if __name__=='__main__':
    if len(sys.argv)==1:
        for kind in ['opencl','htp','libQnnHtpV75Stub.so','libcdsprpc.so']:
            try:
                result=subprocess.run([sys.executable,__file__,kind],timeout=15)
                if result.returncode:
                    print(kind,'exit',result.returncode)
            except subprocess.TimeoutExpired:
                print(kind,'timeout')
    else:
        try:
            inspect(sys.argv[1])
        except (RuntimeError,AttributeError,OSError) as exc:
            print(sys.argv[1],str(exc))
