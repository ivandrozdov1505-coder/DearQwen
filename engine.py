"""SafeTensors loader, extensible model spec, and lifetime management for the DearQwen native core."""
import ctypes as C
import json
import math
import mmap
import os
import re
import struct
from pathlib import Path

P, I, U, F = C.c_void_p, C.c_int, C.c_uint64, C.c_float


class Array(C.Structure):
    _fields_ = [('p', P), ('count', C.c_size_t), ('type', I)]


class Matrix(C.Structure):
    _fields_ = [('weights', Array), ('scale', Array), ('bias', Array),
                ('rows', I), ('cols', I), ('bits', I), ('banks', C.c_size_t)]


def _library_path():
    base = Path(__file__).resolve().parent
    names = ('dearqwen.dll', 'libdearqwen.dll') if os.name == 'nt' else ('libdearqwen.so',)
    for name in names:
        p = base / name
        if p.exists():
            return p
    return base / names[0]


def native():
    lib = C.CDLL(str(_library_path()))
    specs = [
        ('error', C.c_char_p, []),
        ('new', P, [C.POINTER(I)]),
        ('new_ex', P, [C.POINTER(I), F]),
        ('delete', None, [P]),
        ('add', I, [P, C.c_char_p, C.POINTER(Matrix), I]),
        ('tune', I, [P, I, C.c_char_p]),
        ('tune_ex', I, [P, I, C.c_char_p, I, C.c_char_p, I]),
        ('reset', I, [P]),
        ('step', I, [P, I, C.POINTER(U), I]),
        ('step_ex', I, [P, I, C.POINTER(U), I, F, F, I, U]),
        ('prefill', I, [P, C.POINTER(I), C.POINTER(U), I, I, F, F, I, U]),
        ('stats', I, [P, C.c_char_p, I]),
        ('snapshot', I, [P]),
        ('restore', I, [P]),
        ('relieve_memory', I, [P]),
    ]
    for name, result, args in specs:
        fn = getattr(lib, 'sq_' + name, None)
        if fn is not None:
            fn.argtypes, fn.restype = args, result
    return lib


def multipliers(seed, vocab):
    mask = (1 << 64) - 1
    gamma = 0x9E3779B97F4A7C15
    values = []
    for i in range(3):
        z = (seed + (i + 2) * gamma) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        values.append(1 + 2 * ((z ^ (z >> 31)) % (((1 << 63) - 1) // vocab // 2)))
    return values


def primes(base):
    result = []
    while len(result) < 16:
        if all(base % i for i in range(2, math.isqrt(base) + 1)):
            result.append(base)
        base += 1
    return result


def canonical(key):
    for prefix in ('model.language_model.', 'language_model.', 'model.'):
        key = key.removeprefix(prefix)
    return key.replace('.mlp.experts.', '.mlp.switch_mlp.').replace('.ple.ple_embedding.', '.ple.')


def read_header(file):
    length, = struct.unpack('<Q', file.read(8))
    if not 2 <= length <= 100_000_000:
        raise ValueError('bad SafeTensors header length')
    header = json.loads(file.read(length))
    header.pop('__metadata__', None)
    return length + 8, header


def parse_model_spec(config, *, tiny=False):
    """Extensible config parser supporting Qwen4-35B-A3B and future Inkling 2 Mini layouts."""
    c = config.get('text_config', config)
    hidden = c['hidden_size']
    layers = c['num_hidden_layers']
    hc_count = c.get('hc_count', 1)
    hc_lowrank = c.get('hc_lowrank', 0)
    num_experts = c.get('num_experts', 0)
    k_experts = c.get('num_experts_per_tok', 0)
    lin_k_heads = c.get('linear_num_key_heads', 0)
    lin_k_dim = c.get('linear_key_head_dim', 0)
    attn_heads = c['num_attention_heads']
    kv_heads = c['num_key_value_heads']
    head_dim = c['head_dim']
    partial = c.get('partial_rotary_factor', 0.25 if hc_count > 1 else 1.0)
    rope_params = c.get('rope_parameters', {})
    rope_theta = float(rope_params.get('rope_theta', c.get('rope_theta', 1e7)))
    ple_ids = c.get('ple_layer_ids', [2] if hc_count > 1 else [])
    dims = [hidden, hc_count, hc_lowrank, layers, k_experts,
            lin_k_heads, lin_k_dim, attn_heads, kv_heads, head_dim]
    if not tiny:
        is_qwen4 = (dims == [2048, 4, 256, 40, 8, 16, 128, 16, 2, 256]
                    and c.get('vocab_size') == 248320
                    and ple_ids == [2]
                    and num_experts == 256)
        is_inkling = 'inkling' in str(c.get('model_type', config.get('model_type', ''))).lower()
        if not (is_qwen4 or is_inkling):
            raise ValueError('expected Qwen4-35B-A3B or Inkling 2 Mini text_config')
    rot = int(head_dim * partial)
    if rot % 2:
        rot -= 1
    return {
        'dims': dims,
        'rot': rot,
        'rope_theta': rope_theta,
        'vocab_size': c['vocab_size'],
        'eos': c.get('eos_token_id', 248044),
        'seed': c.get('seed', 1234),
        'ngram_vocab_size_base': c.get('ngram_vocab_size_base', 10000000),
        'ple_layer_ids': ple_ids,
        'model_type': c.get('model_type', config.get('model_type', 'qwen4_moe')),
    }


class Weights:
    def __init__(self, directory):
        self.maps, self.items, self.buffers = [], {}, {}
        for file in sorted(Path(directory).glob('*.safetensors')):
            with file.open('rb') as f:
                start, header = read_header(f)
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
                self.maps.append(mm)
                ptr = C.addressof(C.c_char.from_buffer(mm))
            for raw, info in header.items():
                key = canonical(raw)
                if not key.startswith(('embed_tokens.', 'layers.', 'hyper_connection_mixer.', 'lm_head.', 'norm.')):
                    continue
                shape = info['shape']
                a, b = info['data_offsets']
                if not 0 <= a < b <= len(mm) - start:
                    raise ValueError('invalid offsets: ' + raw)
                dtype = info['dtype']
                if dtype == 'I64' and 'ple.' in key:
                    if b - a in (24, 128):
                        self.buffers[key.split('.')[-1]] = struct.unpack_from('<' + 'q' * ((b - a) // 8), mm, start + a)
                    continue
                if dtype not in ('BF16', 'F16', 'F32', 'U32'):
                    raise ValueError(f'{raw}: unsupported type {dtype}')
                typ = ('BF16', 'F16', 'F32', 'U32').index(dtype)
                if not all(type(d) is int and 0 < d < 2**31 for d in shape) or math.prod(shape) * (2 if typ < 2 else 4) != b - a:
                    raise ValueError('invalid shape: ' + raw)
                if key in self.items:
                    raise ValueError('duplicate: ' + key)
                self.items[key] = (shape, Array(ptr + start + a, math.prod(shape), typ))
                if 'ngram_embedding' in key and hasattr(mm, 'madvise') and hasattr(mmap, 'MADV_RANDOM'):
                    page = (start + a) // mmap.PAGESIZE * mmap.PAGESIZE
                    try:
                        mm.madvise(mmap.MADV_RANDOM, page, start + b - page)
                    except (OSError, ValueError):
                        pass
        if not self.items:
            raise ValueError('no language tensors in ' + str(directory))

    def matrices(self):
        def natural(k):
            return [int(a) if a.isdigit() else a for a in re.split(r'(\d+)', k)]

        for key in sorted(self.items, key=natural):
            if key.endswith(('.scales', '.biases', '.weight_scale')):
                continue
            name = key.removesuffix('.weight')
            dims, w = self.items[key]
            ple = 'ngram_embedding' in key
            rows = dims[-2] if len(dims) > 1 else 1
            cols = dims[-1] if dims else 1
            banks = math.prod(dims[:-2])
            bits = 0
            scale, bias = Array(), Array()
            if w.type == 3:
                gs, scale = self.items[name + '.scales']
                gb, bias = self.items[name + '.biases']
                if gs != gb or dims[:-1] != gs[:-1] or max(scale.type, bias.type) > 2:
                    raise ValueError('affine shape: ' + key)
                cols = gs[-1] * 64
                bits = dims[-1] * 32 // cols
                if bits not in (2, 8) or dims[-1] * 32 != bits * cols:
                    raise ValueError('expected 2/8 bits, group 64: ' + key)
            if ple:
                rows, banks = rows * banks, 1
            if max(rows, cols) >= 2**31:
                raise ValueError('oversized: ' + key)
            yield name, Matrix(w, scale, bias, rows, cols, bits, banks), ple

    def norm_offset(self):
        for candidate in ('layers.0.attn_hyper_connection.hc_norm.weight', 'layers.0.attn_hyper_connection.norm.weight', 'norm.weight'):
            if candidate in self.items:
                _, data = self.items[candidate]
                break
        else:
            return 0
        if data.type == 3:
            raise ValueError('packed norm')
        fmt = ('H', 'e', 'f')[data.type]
        values = struct.unpack_from('<' + str(data.count) + fmt, C.string_at(data.p, data.count * struct.calcsize(fmt)))
        if data.type == 0:
            values = [struct.unpack('<f', struct.pack('<I', v << 16))[0] for v in values]
        return int(abs(sum(values) / len(values)) < 0.5)


class Engine:
    handle = None

    def __init__(self, directory, ctx=4096, mode='auto', threads=0, *,
                 tiny=False, vram_mb=0, retune=False, tuning_path=None):
        directory = Path(directory)
        config = json.loads((directory / 'config.json').read_text())
        self.spec = parse_model_spec(config, tiny=tiny)
        if not 1 <= ctx <= 16384 or not 0 <= threads <= 16:
            raise ValueError('ctx 1..16384, threads 0..16')
        self.ctx = ctx
        self.eos = self.spec['eos']
        if isinstance(self.eos, list):
            self.eos = self.eos[0]
        self.weights = Weights(directory)
        buffers = self.weights.buffers
        self.mult = buffers.get('layer_multipliers', multipliers(self.spec['seed'], self.spec['vocab_size']))
        self.sizes = buffers.get('ngram_heads_vocab_sizes', primes(self.spec['ngram_vocab_size_base']))
        self.offsets = buffers.get('ngram_heads_offsets', [sum(self.sizes[:i]) for i in range(16)])
        if len(self.mult) != 3 or len(self.sizes) != 16 or len(self.offsets) != 16 or min(self.sizes) <= 0:
            raise ValueError('PLE buffers')
        self.lib = native()
        args = self.spec['dims'] + [self.spec['rot'], ctx, self.weights.norm_offset()]
        if hasattr(self.lib, 'sq_new_ex'):
            self.handle = self.lib.sq_new_ex((I * 13)(*args), F(self.spec['rope_theta']))
        else:
            self.handle = self.lib.sq_new((I * 13)(*args))
        if not self.handle:
            raise ValueError(self.lib.sq_error().decode())
        capacity = 0
        has_ple_weights = False
        for name, m, ple in self.weights.matrices():
            if ple:
                has_ple_weights = True
                capacity += m.rows
            self.check(self.lib.sq_add(self.handle, name.encode(), C.byref(m), ple))
        self.has_ple = has_ple_weights
        if has_ple_weights and capacity < max(a + b for a, b in zip(self.sizes, self.offsets)):
            raise ValueError('missing or incomplete PLE table')
        if tuning_path is None:
            tuning_path = '' if tiny else str(Path.home() / '.dearqwen' / 'tuning.json')
        if hasattr(self.lib, 'sq_tune_ex'):
            self.check(self.lib.sq_tune_ex(
                self.handle, threads, mode.encode(), int(vram_mb),
                str(tuning_path).encode(), int(bool(retune))
            ))
        else:
            self.check(self.lib.sq_tune(self.handle, threads, mode.encode()))
        self.reset()

    def check(self, result):
        if result < 0:
            raise RuntimeError(self.lib.sq_error().decode())
        return result

    def reset(self):
        self.check(self.lib.sq_reset(self.handle))
        self.prev = self.older = self.eos
        self.pos = 0
        self._snapshot = None

    @staticmethod
    def _validate_sampling(temperature, top_p, top_k=0):
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError('temperature must be finite and >= 0')
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
            raise ValueError('top_p must be finite and in (0, 1]')
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError('top_k must be an integer >= 0')

    def _ple_indices(self, token):
        a, b, c = self.mult
        two = token * a ^ self.prev * b
        three = two ^ self.older * c
        ids = [self.offsets[i] + (two if i < 8 else three) % self.sizes[i] for i in range(16)]
        self.older, self.prev = (self.eos if token == self.eos else self.prev), token
        return ids

    def step(self, token, predict=True, *, temperature=0.0, top_p=1.0, top_k=0, seed=0):
        self._validate_sampling(temperature, top_p, top_k)
        saved_ple = (self.prev, self.older)
        indices = (U * 16)(*self._ple_indices(token))
        try:
            if (temperature > 0.0 or seed) and hasattr(self.lib, 'sq_step_ex'):
                out = self.check(self.lib.sq_step_ex(
                    self.handle, token, indices, int(bool(predict)),
                    F(temperature), F(top_p), int(top_k), U(seed)
                ))
            else:
                out = self.check(self.lib.sq_step(self.handle, token, indices, int(bool(predict))))
        except BaseException:
            self.prev, self.older = saved_ple
            raise
        self.pos += 1
        return out

    def prefill(self, tokens, predict_last=True, *, temperature=0.0, top_p=1.0, top_k=0, seed=0):
        self._validate_sampling(temperature, top_p, top_k)
        if not tokens:
            return 0
        if len(tokens) == 1:
            return self.step(tokens[0], predict_last, temperature=temperature,
                             top_p=top_p, top_k=top_k, seed=seed)
        if not hasattr(self.lib, 'sq_prefill'):
            val = 0
            for i, t in enumerate(tokens):
                val = self.step(t, predict_last and i == len(tokens) - 1,
                                temperature=temperature, top_p=top_p, top_k=top_k, seed=seed)
            return val
        n = len(tokens)
        c_tokens = (I * n)(*tokens)
        saved_ple = (self.prev, self.older)
        all_ids = []
        for t in tokens:
            all_ids.extend(self._ple_indices(t))
        c_ids = (U * (16 * n))(*all_ids)
        try:
            out = self.check(self.lib.sq_prefill(
                self.handle, c_tokens, c_ids, n, int(bool(predict_last)),
                F(temperature), F(top_p), int(top_k), U(seed)
            ))
        except BaseException:
            self.prev, self.older = saved_ple
            raise
        self.pos += n
        return out

    def snapshot(self):
        if not hasattr(self.lib, 'sq_snapshot'):
            return -1
        pos = self.check(self.lib.sq_snapshot(self.handle))
        self._snapshot = (self.prev, self.older, pos)
        self.pos = pos
        return pos

    def restore(self):
        if not hasattr(self.lib, 'sq_restore') or self._snapshot is None:
            return -1
        pos = self.lib.sq_restore(self.handle)
        if pos < 0:
            self._snapshot = None
            return -1
        self.prev, self.older, _ = self._snapshot
        self.pos = pos
        return pos

    def relieve_memory(self):
        if not hasattr(self.lib, 'sq_relieve_memory'):
            return 0
        return self.check(self.lib.sq_relieve_memory(self.handle))

    def stats(self):
        if not hasattr(self.lib, 'sq_stats'):
            return {}
        buf = C.create_string_buffer(4096)
        n = self.check(self.lib.sq_stats(self.handle, buf, len(buf)))
        return json.loads(buf.raw[:n].decode('utf8'))

    def close(self):
        if self.handle:
            self.lib.sq_delete(self.handle)
            self.handle = None
            for mm in self.weights.maps:
                mm.close()

    def __del__(self):
        self.close()
