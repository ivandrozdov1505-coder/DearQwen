"""Zero-dependency native GGUF v2/v3 reader and mmap binder for DearQwen (Inkling 2 Mini)."""
import ctypes as C
import math
import mmap
import re
import struct
from pathlib import Path

# GGML tensor type IDs supported natively by DearQwen.
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14
GGML_IQ2_XXS = 16
GGML_IQ4_NL = 20
GGML_BF16 = 30
GGML_Q2_0 = 42

# Matches enum DqGgufQuant in src/gguf_quants.hpp:
# type_id -> (dq_bits, block_elems, block_bytes)
GGUF_QUANT_INFO = {
    GGML_Q8_0: (108, 32, 34),
    GGML_Q4_K: (112, 256, 144),
    GGML_Q6_K: (114, 256, 210),
    GGML_IQ2_XXS: (116, 256, 66),
    GGML_IQ4_NL: (120, 32, 18),
    GGML_Q2_0: (142, 64, 18),
}

# Unquantized type_id -> (DearQwen Array::type, elem_bytes)
GGUF_DENSE_INFO = {
    GGML_BF16: (0, 2),
    GGML_F16: (1, 2),
    GGML_F32: (2, 4),
}

_SCALAR_FMTS = {
    0: '<B',   # uint8
    1: '<b',   # int8
    2: '<H',   # uint16
    3: '<h',   # int16
    4: '<I',   # uint32
    5: '<i',   # int32
    6: '<f',   # float32
    7: '<?',   # bool
    10: '<Q',  # uint64
    11: '<q',  # int64
    12: '<d',  # float64
}


def _read_str(f):
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError('truncated GGUF string length')
    (n,) = struct.unpack('<Q', raw)
    if n > 256 * 1024 * 1024:
        raise ValueError(f'oversized GGUF string: {n}')
    data = f.read(n)
    if len(data) != n:
        raise ValueError('truncated GGUF string body')
    return data.decode('utf-8', errors='replace')


def _read_val(f, vtype, *, skip_large_arrays=False, skip_keys=False):
    fmt = _SCALAR_FMTS.get(vtype)
    if fmt is not None:
        sz = struct.calcsize(fmt)
        raw = f.read(sz)
        if len(raw) != sz:
            raise ValueError('truncated GGUF scalar')
        return struct.unpack(fmt, raw)[0]
    if vtype == 8:
        return _read_str(f)
    if vtype == 9:
        raw = f.read(12)
        if len(raw) != 12:
            raise ValueError('truncated GGUF array header')
        et, cnt = struct.unpack('<IQ', raw)
        if skip_large_arrays and cnt > 1024:
            efmt = _SCALAR_FMTS.get(et)
            if efmt is not None:
                f.seek(cnt * struct.calcsize(efmt), 1)
            elif et == 8:
                for _ in range(cnt):
                    (slen,) = struct.unpack('<Q', f.read(8))
                    f.seek(slen, 1)
            else:
                for _ in range(cnt):
                    _read_val(f, et, skip_large_arrays=skip_large_arrays)
            return None
        efmt = _SCALAR_FMTS.get(et)
        if efmt is not None:
            sz = struct.calcsize(efmt)
            buf = f.read(cnt * sz)
            if len(buf) != cnt * sz:
                raise ValueError('truncated GGUF numeric array')
            return list(struct.unpack('<' + efmt[1:] * cnt, buf))
        return [_read_val(f, et, skip_large_arrays=skip_large_arrays) for _ in range(cnt)]
    raise ValueError(f'unsupported GGUF value type: {vtype}')


def read_gguf_header(path, *, include_tokenizer=False, read_tensors=True):
    """Parse GGUF v2/v3 header returning (version, metadata, tensors, data_start)."""
    path = Path(path)
    with path.open('rb') as f:
        magic = f.read(4)
        if magic != b'GGUF':
            raise ValueError(f'not a GGUF file: {path}')
        version, n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))
        if version not in (2, 3):
            raise ValueError(f'unsupported GGUF version: {version}')
        meta = {}
        for _ in range(n_kv):
            key = _read_str(f)
            (vtype,) = struct.unpack('<I', f.read(4))
            skip = (not include_tokenizer) and key.startswith((
                'tokenizer.ggml.tokens',
                'tokenizer.ggml.merges',
                'tokenizer.ggml.scores',
                'tokenizer.ggml.token_type',
            ))
            val = _read_val(f, vtype, skip_large_arrays=skip)
            if not skip:
                meta[key] = val
        tensors = []
        if read_tensors:
            for _ in range(n_tensors):
                name = _read_str(f)
                (nd,) = struct.unpack('<I', f.read(4))
                if not 1 <= nd <= 8:
                    raise ValueError(f'invalid ndims {nd} for tensor {name}')
                dims = struct.unpack(f'<{nd}Q', f.read(8 * nd))
                ttype, offset = struct.unpack('<IQ', f.read(12))
                tensors.append((name, dims, ttype, offset))
        align = int(meta.get('general.alignment', 32))
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f'invalid GGUF alignment: {align}')
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
    return version, meta, tensors, data_start


def find_gguf_file(path):
    """Return the main model GGUF path if `path` is a .gguf file or dir containing one."""
    p = Path(path)
    if p.is_file():
        return p if p.suffix.lower() == '.gguf' else None
    if not p.is_dir():
        return None
    candidates = sorted(p.glob('*.gguf'))
    if not candidates:
        return None
    # Skip auxiliary projector / draft GGUFs if a main model file exists.
    filtered = [
        c for c in candidates
        if not c.name.lower().startswith(('mmproj', 'dspark'))
    ]
    pool = filtered or candidates
    for c in pool:
        try:
            _, meta, _, _ = read_gguf_header(c, include_tokenizer=False, read_tensors=False)
            arch = str(meta.get('general.architecture', '')).lower()
            if arch in ('inkling2_loop', 'inkling2', 'inkling2_loop_text', 'inkling2_mini'):
                return c
        except (OSError, ValueError, struct.error):
            continue
    return max(pool, key=lambda x: x.stat().st_size)


def parse_gguf_inkling_spec(meta):
    """Build DearQwen Inkling 2 Mini model spec dict from GGUF metadata."""
    arch = str(meta.get('general.architecture', '')).lower()
    if arch not in ('inkling2_loop', 'inkling2', 'inkling2_loop_text', 'inkling2_mini'):
        raise ValueError(f'unsupported GGUF architecture: {arch!r}')
    prefix = arch + '.'

    def req(key):
        full = prefix + key
        if full not in meta:
            raise ValueError(f'missing GGUF metadata key: {full}')
        return meta[full]

    def opt(key, default):
        return meta.get(prefix + key, default)

    hidden = int(req('embedding_length'))
    layers = int(req('block_count'))
    loop_start = int(opt('loop.start', 0))
    loop_end = int(opt('loop.end', 0))
    loop_passes = int(opt('loop.count', 1))
    loop_gate_rank = int(opt('loop.gate_rank', 64))

    hc_raw = req('attention.head_count')
    hkv_raw = req('attention.head_count_kv')
    attn_heads = int(hc_raw[0] if isinstance(hc_raw, list) else hc_raw)
    kv_heads = int(hkv_raw[0] if isinstance(hkv_raw, list) else hkv_raw)
    if isinstance(hc_raw, list) and len(set(int(x) for x in hc_raw)) != 1:
        raise ValueError('variable per-layer head_count is not supported')
    if isinstance(hkv_raw, list) and len(set(int(x) for x in hkv_raw)) != 1:
        raise ValueError('variable per-layer head_count_kv is not supported')

    head_dim = int(req('attention.key_length'))
    sliding_window = int(opt('attention.sliding_window', 1024))
    d_rel = int(opt('attention.relative_length', 16))
    rel_extent = int(opt('attention.relative_extent', 1024))
    log_scaling_n_floor = int(opt('attention.log_scale_floor', 8192))
    n_layers_per_block = int(opt('attn_res.block_size', 6))
    conv_kernel = int(opt('shortconv.l_cache', 4))
    top_k = int(opt('expert_used_count', 8))
    n_experts = int(opt('expert_count', 128))
    vocab_size = int(opt('vocab_size', 0))
    unpadded_vocab = int(opt('vocab_size_unpadded', vocab_size))
    ctx = int(opt('context_length', 4096))

    swa_pat = opt('attention.sliding_window_pattern', None)
    if isinstance(swa_pat, list) and len(swa_pat) == layers:
        sliding_mask = [1 if bool(x) else 0 for x in swa_pat]
    else:
        sliding_mask = [1 if (i + 1) % 6 != 0 else 0 for i in range(layers)]

    ints = [
        hidden, layers, loop_start, loop_end, loop_passes, loop_gate_rank,
        attn_heads, kv_heads, head_dim, sliding_window, d_rel, rel_extent,
        log_scaling_n_floor, n_layers_per_block, conv_kernel, top_k,
        n_experts, unpadded_vocab, ctx,
    ]
    floats = [
        float(opt('attention.layer_norm_rms_epsilon', 1e-6)),
        float(opt('attention.log_scale_alpha', 0.1)),
        float(opt('attention.qk_clip', 22.627416997969522)),
        float(opt('attention.relative_clip', 8.0)),
        float(opt('expert_weights_scale', 8.0)),
        float(opt('activation.situ_beta', 4.0)),
        float(opt('activation.situ_linear_beta', 25.0)),
        float(opt('final_logit_softcapping', 30.0)),
    ]
    dims = [hidden, 1, 0, layers, top_k, 0, 0, attn_heads, kv_heads, head_dim]
    eos = int(meta.get('tokenizer.ggml.eos_token_id', 200006))
    return {
        'family': 'inkling2',
        'dims': dims,
        'ints': ints,
        'floats': floats,
        'sliding_mask': sliding_mask,
        'rot': 0,
        'rope_theta': 0.0,
        'vocab_size': vocab_size,
        'unpadded_vocab_size': unpadded_vocab,
        'eos': eos,
        'seed': 1234,
        'ngram_vocab_size_base': 10000000,
        'ple_layer_ids': [],
        'model_type': arch,
    }


def _gguf_tensor_byte_len(dims, ttype):
    if ttype in GGUF_DENSE_INFO:
        _, elem_bytes = GGUF_DENSE_INFO[ttype]
        return math.prod(dims) * elem_bytes
    if ttype in GGUF_QUANT_INFO:
        _, be, bb = GGUF_QUANT_INFO[ttype]
        cols = dims[0]
        if cols % be != 0:
            raise ValueError(f'GGUF tensor cols {cols} not divisible by block size {be}')
        rows_total = math.prod(dims[1:]) if len(dims) > 1 else 1
        return rows_total * (cols // be) * bb
    raise ValueError(f'unsupported GGUF tensor type: {ttype}')


_TOP_LEVEL_MAP = {
    'token_embd.weight': 'embed_tokens',
    'token_embd_norm.weight': 'embed_norm',
    'output.weight': 'lm_head',
    'output_norm.weight': 'norm',
    'output_res_query.weight': 'final_input.query',
}

_BLOCK_MAP = {
    'attn_norm.weight': 'input_layernorm',
    'attn_q_inp_norm.weight': 'q_input_layernorm',
    'attn_k_inp_norm.weight': 'k_input_layernorm',
    'attn_v_inp_norm.weight': 'v_input_layernorm',
    'ffn_norm.weight': 'post_attention_layernorm',
    'attn_res_query.weight': 'attention_input.query',
    'ffn_res_query.weight': 'mlp_input.query',
    'attn_q.weight': 'self_attn.q_proj',
    'attn_k.weight': 'self_attn.k_proj',
    'attn_v.weight': 'self_attn.v_proj',
    'attn_gate.weight': 'self_attn.gate_proj',
    'attn_output.weight': 'self_attn.o_proj',
    'attn_rel.weight': 'self_attn.r_proj',
    'attn_sink_proj.weight': 'self_attn.sink_proj',
    'attn_q_clip.weight': 'self_attn.q_scale',
    'attn_rel_clip.weight': 'self_attn.rel_scale',
    'attn_k_conv_proj.weight': 'self_attn.k_sconv.weight_proj',
    'attn_v_conv_proj.weight': 'self_attn.v_sconv.weight_proj',
    'attn_post_conv.weight': 'post_attention_convolution.conv1d',
    'ffn_post_conv.weight': 'post_mlp_convolution.conv1d',
    'ffn_gate_inp.weight': 'mlp.gate',
    'exp_probs_b.bias': 'mlp.gate.e_score_correction_bias',
    'ffn_gate_up_exps.weight': 'mlp.switch_mlp.gate_up_proj',
    'ffn_down_exps.weight': 'mlp.switch_mlp.down_proj',
    'loop_q_ctrl_down.weight': 'q_message_gate.down_proj',
    'loop_q_ctrl_forget.weight': 'q_message_gate.forget_gate_proj',
    'loop_q_ctrl_gain.weight': 'q_message_gate.message_gate_proj',
    'loop_k_ctrl_down.weight': 'k_message_gate.down_proj',
    'loop_k_ctrl_forget.weight': 'k_message_gate.forget_gate_proj',
    'loop_k_ctrl_gain.weight': 'k_message_gate.message_gate_proj',
    'loop_v_ctrl_down.weight': 'v_message_gate.down_proj',
    'loop_v_ctrl_forget.weight': 'v_message_gate.forget_gate_proj',
    'loop_v_ctrl_gain.weight': 'v_message_gate.message_gate_proj',
    'loop_ffn_ctrl_down.weight': 'mlp_message_gate.down_proj',
    'loop_ffn_ctrl_forget.weight': 'mlp_message_gate.forget_gate_proj',
    'loop_ffn_ctrl_gain.weight': 'mlp_message_gate.message_gate_proj',
}

_BLK_RE = re.compile(r'^blk\.(\d+)\.(.+)$')


class GGUFWeights:
    """Zero-copy mmap loader exposing GGUF Inkling 2 Mini tensors as DearQwen Matrices."""

    def __init__(self, path):
        from engine import Array, Matrix
        self._Array = Array
        self._Matrix = Matrix
        self.path = Path(path)
        self.maps = []
        self.items = {}
        self.buffers = {}
        self._owned_bufs = []
        self._matrices = []

        _, meta, tensors, data_start = read_gguf_header(self.path, include_tokenizer=False, read_tensors=True)
        self.meta = meta
        self.spec = parse_gguf_inkling_spec(meta)
        sliding_mask = self.spec['sliding_mask']
        loop_start = self.spec['ints'][2]
        loop_end = self.spec['ints'][3]
        loop_passes = self.spec['ints'][4]

        with self.path.open('rb') as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.maps.append(mm)
            base_ptr = C.addressof(C.c_char.from_buffer(mm))
        mm_len = len(mm)

        def read_f32_slice(dims, ttype, off):
            n = math.prod(dims)
            if ttype == GGML_F32:
                byte_len = n * 4
                if not (0 <= off and data_start + off + byte_len <= mm_len):
                    raise ValueError(f'GGUF F32 tensor out of bounds at offset {off}')
                return list(struct.unpack_from(f'<{n}f', mm, data_start + off))
            if ttype == GGML_F16:
                byte_len = n * 2
                if not (0 <= off and data_start + off + byte_len <= mm_len):
                    raise ValueError(f'GGUF F16 tensor out of bounds at offset {off}')
                return [float(v) for v in struct.unpack_from(f'<{n}e', mm, data_start + off)]
            if ttype == GGML_BF16:
                byte_len = n * 2
                if not (0 <= off and data_start + off + byte_len <= mm_len):
                    raise ValueError(f'GGUF BF16 tensor out of bounds at offset {off}')
                raw = struct.unpack_from(f'<{n}H', mm, data_start + off)
                return [struct.unpack('<f', struct.pack('<I', v << 16))[0] for v in raw]
            raise ValueError(f'expected dense tensor for layout transform, got type {ttype}')

        def bind_owned_f32(name, values, rows, cols, banks=1):
            buf = (C.c_float * len(values))(*values)
            self._owned_bufs.append(buf)
            arr = self._Array(C.addressof(buf), len(values), 2)
            self._matrices.append((name, self._Matrix(arr, self._Array(), self._Array(), rows, cols, 0, banks), False))

        def bind_mmap_tensor(name, dims, ttype, off):
            byte_len = _gguf_tensor_byte_len(dims, ttype)
            if not (0 <= off and data_start + off + byte_len <= mm_len):
                raise ValueError(f'GGUF tensor out of bounds: {name}')
            # GGUF dims are reversed: dims[0] = contiguous cols, dims[1] = rows, dims[2:] = banks.
            cols = int(dims[0])
            rows = int(dims[1]) if len(dims) >= 2 else 1
            banks = int(math.prod(dims[2:])) if len(dims) >= 3 else 1
            if max(rows, cols) >= 2**31:
                raise ValueError(f'oversized GGUF tensor: {name}')
            if ttype in GGUF_DENSE_INFO:
                atype, elem_bytes = GGUF_DENSE_INFO[ttype]
                count = byte_len // elem_bytes
                arr = self._Array(base_ptr + data_start + off, count, atype)
                self._matrices.append((name, self._Matrix(arr, self._Array(), self._Array(), rows, cols, 0, banks), False))
            else:
                dq_bits, _, _ = GGUF_QUANT_INFO[ttype]
                arr = self._Array(base_ptr + data_start + off, byte_len, 4)
                self._matrices.append((name, self._Matrix(arr, self._Array(), self._Array(), rows, cols, dq_bits, banks), False))

        loop_msg_queries = {}
        for name, dims, ttype, off in tensors:
            if name in _TOP_LEVEL_MAP:
                bind_mmap_tensor(_TOP_LEVEL_MAP[name], dims, ttype, off)
                continue
            m = _BLK_RE.match(name)
            if not m:
                continue
            idx = int(m.group(1))
            suf = m.group(2)
            if idx < 0 or idx >= len(sliding_mask):
                raise ValueError(f'GGUF block index out of range: {name}')
            lp = f'layers.{idx}.'
            if suf == 'attn_rel_bias.weight':
                # GGUF stores [extent=1024, d_rel=16] (dims=(16, 1024)).
                # Transpose to [d_rel=16, extent=1024] for InklingEngine::init_metadata().
                if len(dims) != 2:
                    raise ValueError(f'unexpected attn_rel_bias dims: {dims}')
                d_rel, extent = int(dims[0]), int(dims[1])
                vals = read_f32_slice(dims, ttype, off)
                tr = [0.0] * (d_rel * extent)
                for e in range(extent):
                    row_off = e * d_rel
                    for d in range(d_rel):
                        tr[d * extent + e] = vals[row_off + d]
                bind_owned_f32(lp + 'self_attn.rel_proj', tr, d_rel, extent)
                continue
            if suf in ('attn_k_conv.weight', 'attn_v_conv.weight'):
                kind = 'k' if 'attn_k' in suf else 'v'
                if sliding_mask[idx]:
                    bind_mmap_tensor(lp + f'self_attn.{kind}_sconv.conv1d', dims, ttype, off)
                else:
                    # Full-attention static conv: GGUF stores [C, K] oldest-first.
                    # Reverse columns and transpose to [K, C] newest-first.
                    if len(dims) != 2:
                        raise ValueError(f'unexpected {name} dims: {dims}')
                    k_tap, channels = int(dims[0]), int(dims[1])
                    vals = read_f32_slice(dims, ttype, off)
                    ft = [0.0] * (k_tap * channels)
                    for c in range(channels):
                        row_off = c * k_tap
                        for lag in range(k_tap):
                            ft[lag * channels + c] = vals[row_off + (k_tap - 1 - lag)]
                    bind_owned_f32(lp + f'self_attn.{kind}_sconv.static_weight', ft, k_tap, channels)
                continue
            if suf == 'loop_msg_query.weight':
                # GGUF stores [4, D] in [q, k, v, mlp] order.
                loop_msg_queries[idx] = (dims, ttype, off)
                continue
            target = _BLOCK_MAP.get(suf)
            if target is not None:
                bind_mmap_tensor(lp + target, dims, ttype, off)

        if loop_passes > 1 and loop_end > loop_start:
            d_model = self.spec['ints'][0]
            all_mq = []
            for idx in range(loop_start, loop_end):
                if idx not in loop_msg_queries:
                    raise ValueError(f'missing blk.{idx}.loop_msg_query.weight in GGUF')
                dims, ttype, off = loop_msg_queries[idx]
                vals = read_f32_slice(dims, ttype, off)
                if len(vals) != 4 * d_model:
                    raise ValueError(f'bad loop_msg_query size for layer {idx}: {len(vals)}')
                all_mq.extend(vals)
            bind_owned_f32('message_input.query', all_mq, 4, d_model, banks=loop_end - loop_start)

        if not self._matrices:
            raise ValueError(f'no compatible tensors found in GGUF: {self.path}')

    def matrices(self):
        for item in self._matrices:
            yield item

    def norm_offset(self):
        return 0
