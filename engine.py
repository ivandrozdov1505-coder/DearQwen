"""SafeTensors loader and lifetime management for the DearQwen native core."""
import ctypes as C
import json
import math
import mmap
import re
import struct
from pathlib import Path

P, I, U = C.c_void_p, C.c_int, C.c_uint64
class Array(C.Structure):
    _fields_ = [('p', P), ('count', C.c_size_t), ('type', I)]

class Matrix(C.Structure):
    _fields_ = [('weights', Array), ('scale', Array), ('bias', Array),
                ('rows', I), ('cols', I), ('bits', I), ('banks', C.c_size_t)]

def native():
    lib = C.CDLL(str(Path(__file__).with_name('libdearqwen.so').resolve()))
    for name, result, args in [
        ('error', C.c_char_p, []), ('new', P, [C.POINTER(I)]), ('delete', None, [P]),
        ('add', I, [P, C.c_char_p, C.POINTER(Matrix), I]),
        ('tune', I, [P, I, C.c_char_p]), ('reset', I, [P]),
        ('step', I, [P, I, C.POINTER(U), I])]:
        fn = getattr(lib, 'sq_'+name)
        fn.argtypes, fn.restype = args, result
    return lib

def multipliers(seed, vocab):
    mask = (1 << 64)-1
    gamma = 0x9E3779B97F4A7C15
    values = []
    for i in range(3):
        z = (seed + (i+2)*gamma) & mask
        z = ((z ^ (z >> 30))*0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27))*0x94D049BB133111EB) & mask
        values.append(1+2*((z ^ (z >> 31)) % (((1 << 63)-1)//vocab//2)))
    return values

def primes(base):
    result = []
    while len(result)<16:
        if all(base % i for i in range(2,math.isqrt(base)+1)):
            result.append(base)
        base += 1
    return result

def canonical(key):
    for prefix in ('model.language_model.', 'language_model.', 'model.'):
        key = key.removeprefix(prefix)
    return key.replace('.mlp.experts.', '.mlp.switch_mlp.').replace('.ple.ple_embedding.', '.ple.')

def read_header(file):
    length, = struct.unpack('<Q',file.read(8))
    if not 2 <= length <= 100_000_000:
        raise ValueError('bad SafeTensors header length')
    header = json.loads(file.read(length))
    header.pop('__metadata__', None)
    return length+8,header

class Weights:
    def __init__(self, directory):
        self.maps, self.items, self.buffers = [], {}, {}
        for file in sorted(directory.glob('*.safetensors')):
            with file.open('rb') as f:
                start, header = read_header(f)
                mm = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
                self.maps.append(mm)
                ptr = C.addressof(C.c_char.from_buffer(mm))
            for raw, info in header.items():
                key = canonical(raw)
                if not key.startswith(('embed_tokens.', 'layers.', 'hyper_connection_mixer.', 'lm_head.')):
                    continue
                shape = info['shape']
                a,b = info['data_offsets']
                if not 0 <= a < b <= len(mm)-start:
                    raise ValueError('invalid offsets: '+raw)
                dtype = info['dtype']
                if dtype=='I64' and 'ple.' in key:
                    if b-a in (24,128):
                        self.buffers[key.split('.')[-1]]=struct.unpack_from('<'+'q'*((b-a)//8),mm,start+a)
                    continue
                if dtype not in ('BF16','F16','F32','U32'):
                    raise ValueError(f'{raw}: unsupported type {dtype}')
                typ = ('BF16','F16','F32','U32').index(dtype)
                if not all(type(d) is int and 0<d<2**31 for d in shape) or math.prod(shape)*(2 if typ<2 else 4)!=b-a:
                    raise ValueError('invalid shape: '+raw)
                if key in self.items:
                    raise ValueError('duplicate: '+key)
                self.items[key] = (shape,Array(ptr+start+a,math.prod(shape),typ))
                if 'ngram_embedding' in key and hasattr(mm,'madvise'):
                    page = (start+a)//mmap.PAGESIZE*mmap.PAGESIZE
                    try:
                        mm.madvise(mmap.MADV_RANDOM,page,start+b-page)
                    except (OSError,ValueError):
                        pass
        if not self.items:
            raise ValueError('no language tensors in '+str(directory))

    def matrices(self):
        def natural(k):
            return [int(a) if a.isdigit() else a for a in re.split(r'(\d+)',k)]
        for key in sorted(self.items,key=natural):
            if key.endswith(('.scales','.biases','.weight_scale')):
                continue
            name = key.removesuffix('.weight')
            dims,w = self.items[key]
            ple = 'ngram_embedding' in key
            rows = dims[-2] if len(dims)>1 else 1
            cols = dims[-1] if dims else 1
            banks = math.prod(dims[:-2])
            bits = 0
            scale,bias = Array(),Array()
            if w.type==3:
                gs,scale = self.items[name+'.scales']
                gb,bias = self.items[name+'.biases']
                if gs!=gb or dims[:-1]!=gs[:-1] or max(scale.type,bias.type)>2:
                    raise ValueError('affine shape: '+key)
                cols=gs[-1]*64
                bits=dims[-1]*32//cols
                if bits not in (2,8) or dims[-1]*32!=bits*cols:
                    raise ValueError('expected 2/8 bits, group 64: '+key)
            if ple:
                rows,banks=rows*banks,1
            if max(rows,cols)>=2**31:
                raise ValueError('oversized: '+key)
            yield name,Matrix(w,scale,bias,rows,cols,bits,banks),ple

    def norm_offset(self):
        _,data=self.items['layers.0.attn_hyper_connection.hc_norm.weight']
        if data.type==3:
            raise ValueError('packed norm')
        fmt=('H','e','f')[data.type]
        values=struct.unpack_from('<'+str(data.count)+fmt,C.string_at(data.p,data.count*struct.calcsize(fmt)))
        if data.type==0:
            values=[struct.unpack('<f',struct.pack('<I',v<<16))[0] for v in values]
        return int(abs(sum(values)/len(values))<0.5)

class Engine:
    handle = None
    def __init__(self,directory,ctx=4096,mode='auto',threads=0,*,tiny=False):
        directory=Path(directory)
        config=json.loads((directory/'config.json').read_text())
        c=config.get('text_config',config)
        fields=['hidden_size','hc_count','hc_lowrank','num_hidden_layers','num_experts_per_tok',
                'linear_num_key_heads','linear_key_head_dim','num_attention_heads',
                'num_key_value_heads','head_dim']
        dims=[c[k] for k in fields]
        if not tiny and (dims!=[2048,4,256,40,8,16,128,16,2,256] or c['vocab_size']!=248320
                         or c.get('ple_layer_ids',[2])!=[2] or c.get('num_experts')!=256):
            raise ValueError('expected Qwen4-35B-A3B text_config')
        if not 1<=ctx<=16384 or not 0<=threads<=8:
            raise ValueError('ctx 1..16384, threads 0..8')
        self.ctx=ctx
        self.eos=c.get('eos_token_id',248044)
        if isinstance(self.eos,list):
            self.eos=self.eos[0]
        self.weights=Weights(directory)
        buffers=self.weights.buffers
        self.mult=buffers.get('layer_multipliers',multipliers(c.get('seed',1234),c['vocab_size']))
        self.sizes=buffers.get('ngram_heads_vocab_sizes',primes(c.get('ngram_vocab_size_base',10000000)))
        self.offsets=buffers.get('ngram_heads_offsets',[sum(self.sizes[:i]) for i in range(16)])
        if len(self.mult)!=3 or len(self.sizes)!=16 or len(self.offsets)!=16 or min(self.sizes)<=0:
            raise ValueError('PLE buffers')
        self.lib=native()
        args=dims+[int(dims[-1]*.25),ctx,self.weights.norm_offset()]
        self.handle=self.lib.sq_new((I*13)(*args))
        if not self.handle:
            raise ValueError(self.lib.sq_error().decode())
        capacity=0
        for name,m,ple in self.weights.matrices():
            if ple:
                capacity+=m.rows
            self.check(self.lib.sq_add(self.handle,name.encode(),C.byref(m),ple))
        if capacity<max(a+b for a,b in zip(self.sizes,self.offsets)):
            raise ValueError('missing or incomplete PLE table')
        self.check(self.lib.sq_tune(self.handle,threads,mode.encode()))
        self.reset()

    def check(self,result):
        if result<0:
            raise RuntimeError(self.lib.sq_error().decode())
        return result

    def reset(self):
        self.prev=self.older=self.eos
        self.check(self.lib.sq_reset(self.handle))

    def step(self,token,predict=True):
        a,b,c=self.mult
        two=token*a ^ self.prev*b
        three=two ^ self.older*c
        indices=(U*16)(*(self.offsets[i]+(two if i<8 else three)%self.sizes[i] for i in range(16)))
        result=self.check(self.lib.sq_step(self.handle,token,indices,predict))
        self.older,self.prev=(self.eos if token==self.eos else self.prev),token
        return result

    def close(self):
        if self.handle:
            self.lib.sq_delete(self.handle)
            self.handle=None
            for mm in self.weights.maps:
                mm.close()

    def __del__(self):
        self.close()
