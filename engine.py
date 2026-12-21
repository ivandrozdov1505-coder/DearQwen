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
        ('new_inkling', P, [C.POINTER(I), C.POINTER(F), C.POINTER(C.c_uint8)]),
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


_CANON_REPLACEMENTS = (
    ('.ple.ple_embedding.', '.ple.'),
    ('.mlp.experts.', '.mlp.switch_mlp.'),
    ('message_queries', 'message_input.query'),
    ('.attn_sconv.conv.', '.post_attention_convolution.conv1d.'),
    ('.mlp_sconv.conv.', '.post_mlp_convolution.conv1d.'),
    ('.k_sconv.conv.', '.k_sconv.conv1d.'),
    ('.v_sconv.conv.', '.v_sconv.conv1d.'),
    ('.controllers.attn.', '.q_message_gate.'),
    ('.controllers.k.', '.k_message_gate.'),
    ('.controllers.v.', '.v_message_gate.'),
    ('.controllers.mlp.', '.mlp_message_gate.'),
    ('.down_weight', '.down_proj.weight'),
    ('.forget_weight', '.forget_gate_proj.weight'),
    ('.gain_weight', '.message_gate_proj.weight'),
    ('.mlp.gate_weight', '.mlp.gate.weight'),
    ('.mlp.e_score_correction_bias', '.mlp.gate.e_score_correction_bias'),
    ('.self_attn.q_l2_clip.scale', '.self_attn.q_scale'),
    ('.self_attn.rel_l2_clip.scale', '.self_attn.rel_scale'),
    ('.self_attn.rel_logits_proj.proj', '.self_attn.rel_proj'),
)


def canonical(key):
    for prefix in ('model.language_model.', 'language_model.', 'model.'):
        key = key.removeprefix(prefix)
    for old, new in _CANON_REPLACEMENTS:
        key = key.replace(old, new)
    return key


def read_header(file):
    length, = struct.unpack('<Q', file.read(8))
    if not 2 <= length <= 100_000_000:
        raise ValueError('bad SafeTensors header length')
    header = json.loads(file.read(length))
    header.pop('__metadata__', None)
    return length + 8, header


_INKLING_MODEL_TYPES = ('inkling2_loop', 'inkling2', 'inkling2_loop_text', 'inkling2_mini')


def parse_model_spec(config, *, tiny=False):
    """Extensible config parser supporting Qwen4-35B-A3B and Inkling 2 Mini layouts."""
    c = config.get('text_config', config)
    model_type = str(c.get('model_type', config.get('model_type', 'qwen4_moe')))
    mt_low = model_type.lower()
    is_inkling = mt_low in _INKLING_MODEL_TYPES or 'inkling' in mt_low

    if is_inkling:
        hidden = int(c['hidden_size'])
        layers = int(c['num_hidden_layers'])
        loop_cfg = c.get('loop_config') or {}
        loop_start = int(c.get('loop_layer_index_start', loop_cfg.get('core_start', 6 if layers >= 18 else 0)))
        loop_end = int(c.get('loop_layer_index_end', loop_cfg.get('core_end', 18 if layers >= 18 else 0)))
        loop_passes = int(c.get('loop_num_passes', loop_cfg.get('num_passes', 3 if loop_end > loop_start else 1)))
        loop_gate_rank = int(c.get('loop_gate_rank', loop_cfg.get('gate_rank', 64)))
        attn_heads = int(c['num_attention_heads'])
        kv_heads = int(c['num_key_value_heads'])
        head_dim = int(c['head_dim'])
        sliding_window = int(c.get('sliding_window_size', c.get('sliding_window', 1024)))
        d_rel = int(c.get('d_rel', 16))
        rel_extent = int(c.get('rel_extent', 1024))
        log_scaling_n_floor = int(c.get('log_scaling_n_floor', 8192))
        n_layers_per_block = int(c.get('n_layers_per_attn_res_block', 6))
        conv_kernel = int(c.get('conv_kernel_size', c.get('sconv_kernel_size', 4)))
        top_k = int(c.get('num_experts_per_tok', 8))
        n_experts = int(c.get('n_routed_experts', c.get('num_local_experts', c.get('num_experts', 128))))
        vocab_size = int(c['vocab_size'])
        unpadded_vocab = int(c.get('unpadded_vocab_size', vocab_size))
        ctx = int(c.get('max_position_embeddings', 4096))

        if 'local_layer_ids' in c and c['local_layer_ids'] is not None:
            local_set = set(int(x) for x in c['local_layer_ids'])
            sliding_mask = [1 if i in local_set else 0 for i in range(layers)]
        elif 'layer_types' in c and isinstance(c['layer_types'], list) and len(c['layer_types']) == layers:
            sliding_mask = [1 if 'sliding' in str(lt).lower() else 0 for lt in c['layer_types']]
        else:
            sliding_mask = [1 if (i + 1) % 6 != 0 else 0 for i in range(layers)]

        ints = [
            hidden, layers, loop_start, loop_end, loop_passes, loop_gate_rank,
            attn_heads, kv_heads, head_dim, sliding_window, d_rel, rel_extent,
            log_scaling_n_floor, n_layers_per_block, conv_kernel, top_k,
            n_experts, unpadded_vocab, ctx,
        ]
        floats = [
            float(c.get('rms_norm_eps', 1e-6)),
            float(c.get('log_scaling_alpha', 0.1)),
            float(c.get('qk_l2_clip_threshold', 22.627416997969522)),
            float(c.get('rel_l2_clip_threshold', 8.0)),
            float(c.get('route_scale', c.get('routed_scaling_factor', 8.0))),
            float(c.get('mlp_gate_softcap', 4.0)),
            float(c.get('mlp_up_softcap', 25.0)),
            float(c.get('final_logit_softcapping', c.get('final_logit_softcap', 30.0))),
        ]
        partial = c.get('partial_rotary_factor', 1.0)
        rot = int(head_dim * partial)
        if rot % 2:
            rot -= 1
        dims = [hidden, 1, 0, layers, top_k, 0, 0, attn_heads, kv_heads, head_dim]
        rope_params = c.get('rope_parameters', {})
        rope_theta = float(rope_params.get('rope_theta', c.get('rope_theta', 1e7)))
        eos = c.get('eos_token_id', config.get('eos_token_id', 200006))
        return {
            'family': 'inkling2',
            'dims': dims,
            'ints': ints,
            'floats': floats,
            'sliding_mask': sliding_mask,
            'rot': rot,
            'rope_theta': rope_theta,
            'vocab_size': vocab_size,
            'unpadded_vocab_size': unpadded_vocab,
            'eos': eos,
            'seed': c.get('seed', 1234),
            'ngram_vocab_size_base': c.get('ngram_vocab_size_base', 10000000),
            'ple_layer_ids': [],
            'model_type': model_type,
        }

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
        if not is_qwen4:
            raise ValueError('expected Qwen4-35B-A3B or Inkling 2 Mini text_config')
    rot = int(head_dim * partial)
    if rot % 2:
        rot -= 1
    return {
        'family': 'qwen4',
        'dims': dims,
        'rot': rot,
        'rope_theta': rope_theta,
        'vocab_size': c['vocab_size'],
        'eos': c.get('eos_token_id', 248044),
        'seed': c.get('seed', 1234),
        'ngram_vocab_size_base': c.get('ngram_vocab_size_base', 10000000),
        'ple_layer_ids': ple_ids,
        'model_type': model_type,
    }


_KEEP_PREFIXES = (
    'embed_tokens.',
    'embed_norm.',
    'layers.',
    'hyper_connection_mixer.',
    'final_input.',
    'message_input.',
    'lm_head.',
    'norm.',
)
_SKIP_SUFFIXES = ('.scales', '.biases', '.weight_scale', '.weight_scale_2', '.global_scale')
_DTYPES = ('BF16', 'F16', 'F32', 'U32', 'U8')


def _read_floats(arr):
    if arr.type == 2:
        return list(struct.unpack_from('<' + str(arr.count) + 'f', C.string_at(arr.p, arr.count * 4)))
    if arr.type == 1:
        return list(struct.unpack_from('<' + str(arr.count) + 'e', C.string_at(arr.p, arr.count * 2)))
    if arr.type == 0:
        raw = struct.unpack_from('<' + str(arr.count) + 'H', C.string_at(arr.p, arr.count * 2))
        return [struct.unpack('<f', struct.pack('<I', v << 16))[0] for v in raw]
    raise ValueError(f'expected float scale array, got type {arr.type}')


class Weights:
    def __init__(self, directory):
        self.maps, self.items, self.buffers, self._owned_bufs = [], {}, {}, []
        for file in sorted(Path(directory).glob('*.safetensors')):
            with file.open('rb') as f:
                start, header = read_header(f)
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
                self.maps.append(mm)
                ptr = C.addressof(C.c_char.from_buffer(mm))
            for raw, info in header.items():
                key = canonical(raw)
                if not key.startswith(_KEEP_PREFIXES):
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
                if dtype not in _DTYPES:
                    raise ValueError(f'{raw}: unsupported type {dtype}')
                typ = _DTYPES.index(dtype)
                elem_size = 1 if typ == 4 else (2 if typ < 2 else 4)
                if not all(type(d) is int and 0 < d < 2**31 for d in shape) or math.prod(shape) * elem_size != b - a:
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

    def _nvfp4_global_scale(self, name, banks):
        if name + '.weight_scale_2' in self.items:
            _, g2 = self.items[name + '.weight_scale_2']
            if g2.type == 2 and g2.count == banks:
                return Array(g2.p, banks, 2)
            vals = _read_floats(g2)
            if len(vals) == 1 and banks > 1:
                vals = vals * banks
            elif len(vals) != banks:
                raise ValueError(f'weight_scale_2 size mismatch for {name}: {len(vals)} != {banks}')
            buf = (C.c_float * banks)(*vals)
            self._owned_bufs.append(buf)
            return Array(C.addressof(buf), banks, 2)
        if name + '.global_scale' in self.items:
            _, g2 = self.items[name + '.global_scale']
            vals = [v / 2688.0 for v in _read_floats(g2)]
            if len(vals) == 1 and banks > 1:
                vals = vals * banks
            elif len(vals) != banks:
                raise ValueError(f'global_scale size mismatch for {name}: {len(vals)} != {banks}')
            buf = (C.c_float * banks)(*vals)
            self._owned_bufs.append(buf)
            return Array(C.addressof(buf), banks, 2)
        return Array()

    def matrices(self):
        def natural(k):
            return [int(a) if a.isdigit() else a for a in re.split(r'(\d+)', k)]

        for key in sorted(self.items, key=natural):
            if key.endswith(_SKIP_SUFFIXES):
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
                if name + '.scales' not in self.items:
                    raise ValueError('missing scales: ' + key)
                gs, scale = self.items[name + '.scales']
                if scale.type == 4:
                    # NVFP4 group-16 (U8 FP8 E4M3 scales + optional FP32 global scale)
                    if dims[:-1] != gs[:-1]:
                        raise ValueError('nvfp4 scale shape: ' + key)
                    cols = gs[-1] * 16
                    bits = 4
                    if dims[-1] * 8 != cols:
                        raise ValueError('expected nvfp4 4 bits, group 16: ' + key)
                    bias = self._nvfp4_global_scale(name, banks)
                else:
                    # MLX affine group-64
                    if name + '.biases' not in self.items:
                        raise ValueError('missing biases: ' + key)
                    gb, bias = self.items[name + '.biases']
                    if gs != gb or dims[:-1] != gs[:-1] or max(scale.type, bias.type) > 2:
                        raise ValueError('affine shape: ' + key)
                    cols = gs[-1] * 64
                    bits = dims[-1] * 32 // cols
                    if bits not in (2, 4, 8) or dims[-1] * 32 != bits * cols:
                        raise ValueError('expected 2/4/8 bits, group 64: ' + key)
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
        if data.type >= 3:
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
        from gguf_loader import GGUFWeights, find_gguf_file
        directory = Path(directory)
        gguf_path = find_gguf_file(directory)
        if gguf_path is not None:
            self.weights = GGUFWeights(gguf_path)
            self.spec = self.weights.spec
        else:
            config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
            self.spec = parse_model_spec(config, tiny=tiny)
        self.family = self.spec.get('family', 'qwen4')
        if not 1 <= ctx <= 16384 or not 0 <= threads <= 16:
            raise ValueError('ctx 1..16384, threads 0..16')
        self.ctx = ctx
        self.eos = self.spec['eos']
        if isinstance(self.eos, list):
            self.eos = self.eos[0]
        if gguf_path is None:
            self.weights = Weights(directory)
        self.lib = native()

        if self.family == 'inkling2':
            if not hasattr(self.lib, 'sq_new_inkling'):
                raise RuntimeError('native library lacks sq_new_inkling')
            ints = list(self.spec['ints'])
            ints[18] = ctx
            floats = self.spec['floats']
            mask = self.spec['sliding_mask']
            self.handle = self.lib.sq_new_inkling(
                (I * 19)(*ints),
                (F * 8)(*floats),
                (C.c_uint8 * len(mask))(*mask),
            )
            if not self.handle:
                raise ValueError(self.lib.sq_error().decode())
            self.mult = self.sizes = self.offsets = None
            self.has_ple = False
            for name, m, ple in self.weights.matrices():
                self.check(self.lib.sq_add(self.handle, name.encode(), C.byref(m), 0))
        else:
            buffers = self.weights.buffers
            self.mult = buffers.get('layer_multipliers', multipliers(self.spec['seed'], self.spec['vocab_size']))
            self.sizes = buffers.get('ngram_heads_vocab_sizes', primes(self.spec['ngram_vocab_size_base']))
            self.offsets = buffers.get('ngram_heads_offsets', [sum(self.sizes[:i]) for i in range(16)])
            if len(self.mult) != 3 or len(self.sizes) != 16 or len(self.offsets) != 16 or min(self.sizes) <= 0:
                raise ValueError('PLE buffers')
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
            if tiny:
                tuning_path = ''
            elif self.family == 'inkling2':
                tuning_path = str(Path.home() / '.dearqwen' / 'tuning_inkling2.json')
            else:
                tuning_path = str(Path.home() / '.dearqwen' / 'tuning.json')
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
        if self.family == 'inkling2':
            indices = None
        else:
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
        if self.family == 'inkling2':
            c_ids = None
        else:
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
            self.weights._owned_bufs.clear()
            for mm in self.weights.maps:
                mm.close()

    def __del__(self):
        self.close()
