"""Comprehensive Inkling 2 Mini loader, tokenizer, API, and pure-Python parity tests."""
import http.client
import json
import math
import os
import random
import re
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from chat import Tokenizer, byte_alphabet, parse_calls, parse_inkling2_calls, prompt, prompt_inkling2
from download import DIR as DEFAULT_QWEN_DIR, MODELS as DOWNLOAD_MODELS
from engine import Engine, Weights, canonical, parse_model_spec
from server import Handler, INKLING_MODEL, InklingStreamFilter, MODEL, Session, ThreadingHTTPServer, provider

FP4_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def fp8_e4m3_to_f32(b):
    if b in (0x7F, 0xFF):
        return 0.0
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0:
        return sign * (mant / 8.0) * (1.0 / 64.0)
    return sign * (1.0 + mant / 8.0) * math.ldexp(1.0, exp - 7)


def f32_to_bf16_u16(x):
    return struct.unpack('<I', struct.pack('<f', float(x)))[0] >> 16


def bf16_u16_to_f32(h):
    return struct.unpack('<f', struct.pack('<I', h << 16))[0]


def pack_affine_q4(rows_f32):
    """Pack 2D/3D matrix [banks][rows][cols] into MLX affine Q4 group-64 + BF16 scales/biases."""
    flat_w = bytearray()
    flat_s = bytearray()
    flat_b = bytearray()
    unpacked = []
    for bank in rows_f32:
        bank_u = []
        for row in bank:
            assert len(row) % 64 == 0
            row_u = [0.0] * len(row)
            for g in range(0, len(row), 64):
                blk = row[g:g + 64]
                lo, hi = min(blk), max(blk)
                scale = (hi - lo) / 15.0 if hi > lo else 1.0 / 15.0
                scale_bf = bf16_u16_to_f32(f32_to_bf16_u16(scale))
                bias_bf = bf16_u16_to_f32(f32_to_bf16_u16(lo))
                if scale_bf == 0.0:
                    scale_bf = 1.0 / 15.0
                flat_s += struct.pack('<H', f32_to_bf16_u16(scale_bf))
                flat_b += struct.pack('<H', f32_to_bf16_u16(bias_bf))
                nibbles = []
                for j, val in enumerate(blk):
                    q = max(0, min(15, round((val - bias_bf) / scale_bf)))
                    nibbles.append(q)
                    row_u[g + j] = scale_bf * q + bias_bf
                for j in range(0, 64, 8):
                    word = 0
                    for k in range(8):
                        word |= (nibbles[j + k] & 0xF) << (4 * k)
                    flat_w += struct.pack('<I', word)
            bank_u.append(row_u)
        unpacked.append(bank_u)
    return bytes(flat_w), bytes(flat_s), bytes(flat_b), unpacked


def _nearest_e2m1(val):
    best_i, best_d = 0, float('inf')
    for i, c in enumerate(FP4_E2M1):
        d = abs(val - c)
        if d < best_d:
            best_d, best_i = d, i
    return best_i


def pack_nvfp4(rows_f32, global_scales):
    """Pack [banks][rows][cols] into NVFP4 group-16 (U32 E2M1 + U8 FP8 E4M3 + FP32 gs)."""
    # Use clean positive FP8 E4M3 scales (exp=6..8, mant=0..7) so encoding is exact.
    e4m3_candidates = [b for b in range(0x10, 0x58) if b != 0x7F and fp8_e4m3_to_f32(b) > 0.0]
    flat_w = bytearray()
    flat_s = bytearray()
    unpacked = []
    for bi, bank in enumerate(rows_f32):
        gs = float(global_scales[bi])
        bank_u = []
        for row in bank:
            assert len(row) % 16 == 0
            row_u = [0.0] * len(row)
            for g in range(0, len(row), 16):
                blk = row[g:g + 16]
                amax = max(abs(v) for v in blk)
                target = amax / (6.0 * gs) if amax > 0 else fp8_e4m3_to_f32(0x38)
                sb = min(e4m3_candidates, key=lambda b: abs(fp8_e4m3_to_f32(b) - target))
                sf = fp8_e4m3_to_f32(sb)
                flat_s.append(sb)
                denom = sf * gs
                nibbles = []
                for j, val in enumerate(blk):
                    qi = _nearest_e2m1(val / denom if denom else 0.0)
                    nibbles.append(qi)
                    row_u[g + j] = FP4_E2M1[qi] * denom
                for j in range(0, 16, 8):
                    word = 0
                    for k in range(8):
                        word |= (nibbles[j + k] & 0xF) << (4 * k)
                    flat_w += struct.pack('<I', word)
            bank_u.append(row_u)
        unpacked.append(bank_u)
    return bytes(flat_w), bytes(flat_s), unpacked


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _matvec(mat, x):
    return [_dot(row, x) for row in mat]


def _unweighted_rmsnorm(x, eps):
    s = math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v / s for v in x]


def _rmsnorm(x, w, eps):
    s = math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * wi / s for v, wi in zip(x, w)]


def _l2_clip(x, thr):
    norm = math.sqrt(sum(v * v for v in x))
    scale = min(thr / (norm + 1e-6), 1.0)
    return [v * scale for v in x]


def _log_scale(x, pos, n_floor, alpha):
    tau = 1.0 + alpha * math.log(max((pos + 1) / float(n_floor), 1.0))
    return [v * tau for v in x]


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _softcap(x, beta):
    return beta * math.tanh(x / beta) if beta > 0.0 else x


def _situ(x, beta):
    return _softcap(x, beta) * _sigmoid(x)


def _softmax(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _block_attn_res(queries, block_states, partial, D, eps=1e-6):
    """queries: [Q][D], block_states: list of [D], partial: [D] -> list of Q vectors [D]."""
    stacked = list(block_states) + [partial]
    normed = [_unweighted_rmsnorm(s, eps) for s in stacked]
    inv_sqrt_d = D ** -0.5
    outs = []
    for q in queries:
        logits = [_dot(q, k) * inv_sqrt_d for k in normed]
        w = _softmax(logits)
        out = [0.0] * D
        for wi, si in zip(w, normed):
            for j in range(D):
                out[j] += wi * si[j]
        outs.append(out)
    return outs


def _message_gate(h, m, gate_w, eps):
    cat = _unweighted_rmsnorm(h, eps) + _unweighted_rmsnorm(m, eps)
    g = _matvec(gate_w['down'], cat)
    fg = [math.tanh(v) for v in _matvec(gate_w['forget'], g)]
    mg = [math.tanh(v) for v in _matvec(gate_w['gain'], g)]
    return [(1.0 - fgi) * hi + mgi * mi for hi, mi, fgi, mgi in zip(h, m, fg, mg)]


def _static_sconv_step(x, state, w_ck1, K):
    """w_ck1: [C][K][1], state: [C][K-1] oldest..newest. Updates state in place."""
    C = len(x)
    out = [0.0] * C
    scale = 1.0 / math.sqrt(K + 1)
    for c in range(C):
        buf = state[c] + [x[c]]
        acc = sum(buf[j] * w_ck1[c][j][0] for j in range(K))
        out[c] = (acc + x[c]) * scale
        state[c] = buf[1:]
    return out


def _dynamic_sconv_step(x, dyn_in, state, static_w_kc, w_proj_fk_d, F, B, K):
    """static_w_kc: [K][F*B] (lag 0 = current), w_proj_fk_d: [F*K][D]."""
    C = F * B
    dyn = _matvec(w_proj_fk_d, dyn_in)
    out = [0.0] * C
    scale = 1.0 / math.sqrt(2 * K + 1)
    for h in range(F):
        for d in range(B):
            c = h * B + d
            buf = state[c] + [x[c]]
            acc = 0.0
            for lag in range(K):
                val = buf[K - 1 - lag]
                w = static_w_kc[lag][c] + dyn[h * K + lag]
                acc += val * w
            out[c] = (acc + x[c]) * scale
            state[c] = buf[1:]
    return out


def build_inkling2_fixture(out_dir, layout='A', seed=2026):
    """Build a synthetic Inkling 2 Mini checkpoint + return (cfg, ref_weights)."""
    assert layout in ('A', 'B')
    rng = random.Random(seed)
    D, L = 64, 4
    loop_start, loop_end, loop_passes, gate_rank = 1, 3, 3, 16
    A, F, B = 2, 2, 32
    sliding_window, d_rel, rel_extent = 4, 8, 4
    log_scaling_n_floor, n_layers_per_block, conv_kernel = 2, 1, 4
    top_k, n_experts, inter = 2, 4, 64
    vocab_size, unpadded_vocab = 64, 50
    rms_eps, log_scaling_alpha = 1e-6, 0.25
    qk_l2_clip, rel_l2_clip = 1.2, 0.8  # Low enough to actively trigger clipping!
    route_scale = 2.0
    mlp_gate_softcap, mlp_up_softcap, final_logit_softcap = 4.0, 25.0, 15.0
    sliding_mask = [1, 1, 0, 0]

    cfg = {
        'model_type': 'inkling2_loop',
        'text_config': {
            'model_type': 'inkling2_loop_text',
            'hidden_size': D,
            'num_hidden_layers': L,
            'loop_layer_index_start': loop_start,
            'loop_layer_index_end': loop_end,
            'loop_num_passes': loop_passes,
            'loop_gate_rank': gate_rank,
            'num_attention_heads': A,
            'num_key_value_heads': F,
            'head_dim': B,
            'sliding_window_size': sliding_window,
            'd_rel': d_rel,
            'rel_extent': rel_extent,
            'log_scaling_n_floor': log_scaling_n_floor,
            'log_scaling_alpha': log_scaling_alpha,
            'n_layers_per_attn_res_block': n_layers_per_block,
            'conv_kernel_size': conv_kernel,
            'num_experts_per_tok': top_k,
            'n_routed_experts': n_experts,
            'moe_intermediate_size': inter,
            'vocab_size': vocab_size,
            'unpadded_vocab_size': unpadded_vocab,
            'max_position_embeddings': 64,
            'rms_norm_eps': rms_eps,
            'qk_l2_clip_threshold': qk_l2_clip,
            'rel_l2_clip_threshold': rel_l2_clip,
            'route_scale': route_scale,
            'mlp_gate_softcap': mlp_gate_softcap,
            'mlp_up_softcap': mlp_up_softcap,
            'final_logit_softcapping': final_logit_softcap,
            'eos_token_id': 49,
            'local_layer_ids': [0, 1] if layout == 'A' else None,
            'layer_types': ['hybrid_sliding', 'hybrid_sliding', 'hybrid', 'hybrid'],
        },
    }
    if layout == 'B':
        cfg['text_config'].pop('local_layer_ids')
    (out_dir / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')

    header = {}
    raw = bytearray()
    ref = {'cfg': cfg['text_config'], 'sliding_mask': sliding_mask, 'layers': []}

    def rand_vec(n, scale=0.35):
        return [rng.uniform(-scale, scale) for _ in range(n)]

    def rand_mat(m, n, scale=0.25):
        return [rand_vec(n, scale) for _ in range(m)]

    def put_raw(name, dims, dtype, data):
        header[name] = {'dtype': dtype, 'shape': dims, 'data_offsets': [len(raw), len(raw) + len(data)]}
        raw.extend(data)

    def put_f32(name, dims, vals):
        put_raw(name, dims, 'F32', struct.pack('<' + 'f' * len(vals), *vals))

    def put_vec(name, n, scale=0.35, base=0.0):
        vals = [base + rng.uniform(-scale, scale) for _ in range(n)]
        put_f32(name, [n], vals)
        return vals

    def put_2d(name, m, n, scale=0.25, quant=None):
        mat = rand_mat(m, n, scale)
        if quant == 'q4':
            w, s, b, unp = pack_affine_q4([mat])
            put_raw(name + '.weight', [m, n * 4 // 32], 'U32', w)
            put_raw(name + '.scales', [m, n // 64], 'BF16', s)
            put_raw(name + '.biases', [m, n // 64], 'BF16', b)
            return unp[0]
        flat = [v for row in mat for v in row]
        put_f32(name + '.weight', [m, n], flat)
        return mat

    def put_2d_raw(name, m, n, scale=0.25):
        mat = rand_mat(m, n, scale)
        put_f32(name, [m, n], [v for row in mat for v in row])
        return mat

    def put_conv(name, C, K):
        vals = [[[rng.uniform(-0.3, 0.3)] for _ in range(K)] for _ in range(C)]
        flat = [vals[c][k][0] for c in range(C) for k in range(K)]
        put_f32(name + '.weight', [C, K, 1], flat)
        return vals

    def put_experts(mp, banks, m, n):
        mats = [rand_mat(m, n, 0.25) for _ in range(banks)]
        gs = [0.25 + 0.05 * i for i in range(banks)]
        w, s, unp = pack_nvfp4(mats, gs)
        put_raw(mp + '.weight', [banks, m, n // 8], 'U32', w)
        put_raw(mp + '.scales', [banks, m, n // 16], 'U8', s)
        if layout == 'A':
            put_f32(mp + '.weight_scale_2', [banks], gs)
        else:
            put_f32(mp + '.global_scale', [banks], [g * 2688.0 for g in gs])
        return unp

    # Globals
    prefix = 'model.language_model.' if layout == 'A' else 'model.'
    q_dense = 'q4' if layout == 'A' else None
    ref['embed_tokens'] = put_2d(prefix + 'embed_tokens', vocab_size, D, 0.4, quant=q_dense)
    ref['embed_norm'] = put_vec(prefix + 'embed_norm.weight', D, 0.1, base=1.0)
    ref['final_input_query'] = put_vec(prefix + 'final_input.query', D, 0.3)
    msg_q = [[rand_vec(D, 0.3) for _ in range(4)] for _ in range(loop_end - loop_start)]
    msg_key = (prefix + 'message_queries') if layout == 'A' else (prefix + 'message_input.query')
    put_f32(msg_key, [loop_end - loop_start, 4, D], [v for lq in msg_q for row in lq for v in row])
    ref['message_input_query'] = msg_q
    ref['norm'] = put_vec(prefix + 'norm.weight', D, 0.1, base=1.0)
    ref['lm_head'] = put_2d(prefix + 'lm_head', vocab_size, D, 0.4, quant=q_dense)

    # Also drop a dummy vision_tower tensor to verify it is ignored cleanly!
    put_f32('vision_tower.dummy.weight', [4, 4], [0.0] * 16)

    for i in range(L):
        is_sliding = sliding_mask[i] == 1
        is_loop = loop_start <= i < loop_end
        p = f'{prefix}layers.{i}.'
        ld = {'is_sliding': is_sliding, 'is_loop': is_loop}

        if is_sliding:
            ld['input_layernorm'] = put_vec(p + 'input_layernorm.weight', D, 0.1, base=1.0)
        else:
            ld['q_input_layernorm'] = put_vec(p + 'q_input_layernorm.weight', D, 0.1, base=1.0)
            ld['k_input_layernorm'] = put_vec(p + 'k_input_layernorm.weight', D, 0.1, base=1.0)
            ld['v_input_layernorm'] = put_vec(p + 'v_input_layernorm.weight', D, 0.1, base=1.0)
        ld['post_attention_layernorm'] = put_vec(p + 'post_attention_layernorm.weight', D, 0.1, base=1.0)
        if i > 0:
            if is_sliding:
                ld['attention_input_query'] = [put_vec(p + 'attention_input.query', D, 0.3)]
            else:
                ld['attention_input_query'] = put_2d_raw(p + 'attention_input.query', 3, D, 0.3)
        ld['mlp_input_query'] = [put_vec(p + 'mlp_input.query', D, 0.3)]

        if layout == 'A':
            ld['post_attn_conv'] = put_conv(p + 'attn_sconv.conv', D, conv_kernel)
            ld['post_mlp_conv'] = put_conv(p + 'mlp_sconv.conv', D, conv_kernel)
        else:
            ld['post_attn_conv'] = put_conv(p + 'post_attention_convolution.conv1d', D, conv_kernel)
            ld['post_mlp_conv'] = put_conv(p + 'post_mlp_convolution.conv1d', D, conv_kernel)

        if is_loop:
            ld['msg_gates'] = {}
            for key, a_name, b_name in (
                ('q', 'controllers.attn.', 'q_message_gate.'),
                ('k', 'controllers.k.', 'k_message_gate.'),
                ('v', 'controllers.v.', 'v_message_gate.'),
                ('mlp', 'controllers.mlp.', 'mlp_message_gate.'),
            ):
                gp = p + (a_name if layout == 'A' else b_name)
                if layout == 'A':
                    down = put_2d_raw(gp + 'down_weight', gate_rank, 2 * D, 0.15)
                    forget = put_2d_raw(gp + 'forget_weight', D, gate_rank, 0.15)
                    gain = put_2d_raw(gp + 'gain_weight', D, gate_rank, 0.15)
                else:
                    down = put_2d(gp + 'down_proj', gate_rank, 2 * D, 0.15)
                    forget = put_2d(gp + 'forget_gate_proj', D, gate_rank, 0.15)
                    gain = put_2d(gp + 'message_gate_proj', D, gate_rank, 0.15)
                ld['msg_gates'][key] = {'down': down, 'forget': forget, 'gain': gain}

        ap = p + 'self_attn.'
        ld['q_proj'] = put_2d(ap + 'q_proj', A * B, D, 0.3, quant=q_dense)
        ld['q_scale'] = put_2d_raw(ap + ('q_l2_clip.scale' if layout == 'A' else 'q_scale'), A, B, 0.5)
        ld['k_proj'] = put_2d(ap + 'k_proj', F * B, D, 0.3, quant=q_dense)
        ld['v_proj'] = put_2d(ap + 'v_proj', F * B, D, 0.3, quant=q_dense)
        if is_sliding:
            sconv_suf = '.conv' if layout == 'A' else '.conv1d'
            ld['k_sconv'] = put_conv(ap + 'k_sconv' + sconv_suf, F * B, conv_kernel)
            ld['v_sconv'] = put_conv(ap + 'v_sconv' + sconv_suf, F * B, conv_kernel)
        else:
            ld['k_sconv_static'] = put_2d_raw(ap + 'k_sconv.static_weight', conv_kernel, F * B, 0.25)
            ld['k_sconv_wproj'] = put_2d(ap + 'k_sconv.weight_proj', F * conv_kernel, D, 0.15, quant=q_dense)
            ld['v_sconv_static'] = put_2d_raw(ap + 'v_sconv.static_weight', conv_kernel, F * B, 0.25)
            ld['v_sconv_wproj'] = put_2d(ap + 'v_sconv.weight_proj', F * conv_kernel, D, 0.15, quant=q_dense)
        ld['r_proj'] = put_2d(ap + 'r_proj', A * d_rel, D, 0.3, quant=q_dense)
        ld['rel_scale'] = put_2d_raw(ap + ('rel_l2_clip.scale' if layout == 'A' else 'rel_scale'), A, d_rel, 0.5)
        ext = sliding_window if is_sliding else rel_extent
        ld['rel_proj'] = put_2d_raw(ap + ('rel_logits_proj.proj' if layout == 'A' else 'rel_proj'), d_rel, ext, 0.3)
        ld['sink_proj'] = put_2d(ap + 'sink_proj', A, D, 0.3)
        ld['gate_proj'] = put_2d(ap + 'gate_proj', A * B, D, 0.25, quant=q_dense)
        ld['o_proj'] = put_2d(ap + 'o_proj', D, A * B, 0.25, quant=q_dense)

        mp = p + 'mlp.'
        if layout == 'A':
            ld['router_w'] = put_2d_raw(mp + 'gate_weight', n_experts, D, 0.3)
            ld['router_bias'] = put_vec(mp + 'e_score_correction_bias', n_experts, 0.2)
            ld['exp_gate'] = put_experts(mp + 'switch_mlp.gate_proj', n_experts, inter, D)
            ld['exp_up'] = put_experts(mp + 'switch_mlp.up_proj', n_experts, inter, D)
            ld['exp_down'] = put_experts(mp + 'switch_mlp.down_proj', n_experts, D, inter)
        else:
            ld['router_w'] = put_2d(mp + 'gate', n_experts, D, 0.3)
            ld['router_bias'] = put_vec(mp + 'gate.e_score_correction_bias', n_experts, 0.2)
            gu = put_experts(mp + 'experts.gate_up_proj', n_experts, 2 * inter, D)
            ld['exp_gate'] = [e[:inter] for e in gu]
            ld['exp_up'] = [e[inter:] for e in gu]
            ld['exp_down'] = put_experts(mp + 'experts.down_proj', n_experts, D, inter)

        ref['layers'].append(ld)

    hdr = json.dumps(header).encode('utf-8')
    (out_dir / 'tiny.safetensors').write_bytes(struct.pack('<Q', len(hdr)) + hdr + raw)
    return cfg, ref


class Inkling2RefState:
    def __init__(self, ref):
        self.ref = ref
        c = ref['cfg']
        D = c['hidden_size']
        L = c['num_hidden_layers']
        loop_start, loop_end = c['loop_layer_index_start'], c['loop_layer_index_end']
        loop_passes = c['loop_num_passes']
        F, B, K = c['num_key_value_heads'], c['head_dim'], c['conv_kernel_size']
        n_slots = L + (loop_passes - 1) * (loop_end - loop_start)
        self.pos = 0
        self.k_cache = [[] for _ in range(n_slots)]
        self.v_cache = [[] for _ in range(n_slots)]
        self.k_conv = [[[0.0] * (K - 1) for _ in range(F * B)] for _ in range(n_slots)]
        self.v_conv = [[[0.0] * (K - 1) for _ in range(F * B)] for _ in range(n_slots)]
        self.pa_conv = [[[0.0] * (K - 1) for _ in range(D)] for _ in range(n_slots)]
        self.pm_conv = [[[0.0] * (K - 1) for _ in range(D)] for _ in range(n_slots)]

    def _run_layer(self, i, slot, h, block_states, messages):
        c = self.ref['cfg']
        ld = self.ref['layers'][i]
        D, A, F, B = c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        K, d_rel = c['conv_kernel_size'], c['d_rel']
        eps = c['rms_norm_eps']
        is_sliding = ld['is_sliding']
        is_boundary = (i % c['n_layers_per_attn_res_block'] == 0)
        block_residual = list(h)

        if i == 0:
            qh = kh = vh = list(h)
        elif is_sliding:
            qh = kh = vh = _block_attn_res(ld['attention_input_query'], block_states, h, D)[0]
        else:
            qh, kh, vh = _block_attn_res(ld['attention_input_query'], block_states, h, D)

        if messages is not None:
            qh = _message_gate(qh, messages[0], ld['msg_gates']['q'], eps)
            kh = _message_gate(kh, messages[1], ld['msg_gates']['k'], eps)
            vh = _message_gate(vh, messages[2], ld['msg_gates']['v'], eps)

        if is_sliding:
            q_in = _rmsnorm(qh, ld['input_layernorm'], eps)
            k_in = _rmsnorm(kh, ld['input_layernorm'], eps)
            v_in = _rmsnorm(vh, ld['input_layernorm'], eps)
        else:
            q_in = _rmsnorm(qh, ld['q_input_layernorm'], eps)
            k_in = _rmsnorm(kh, ld['k_input_layernorm'], eps)
            v_in = _rmsnorm(vh, ld['v_input_layernorm'], eps)

        # Q projection + scaled L2 clip (+ log_scale for full)
        q_raw = _matvec(ld['q_proj'], q_in)
        q_heads = []
        for head in range(A):
            qv = [q_raw[head * B + d] * ld['q_scale'][head][d] for d in range(B)]
            qv = _l2_clip(qv, c['qk_l2_clip_threshold'])
            if not is_sliding:
                qv = _log_scale(qv, self.pos, c['log_scaling_n_floor'], c['log_scaling_alpha'])
            q_heads.append(qv)

        # K/V projection + sconv + norm
        k_raw = _matvec(ld['k_proj'], k_in)
        v_raw = _matvec(ld['v_proj'], v_in)
        if is_sliding:
            k_raw = _static_sconv_step(k_raw, self.k_conv[slot], ld['k_sconv'], K)
            v_raw = _static_sconv_step(v_raw, self.v_conv[slot], ld['v_sconv'], K)
        else:
            k_raw = _dynamic_sconv_step(k_raw, k_in, self.k_conv[slot], ld['k_sconv_static'], ld['k_sconv_wproj'], F, B, K)
            v_raw = _dynamic_sconv_step(v_raw, v_in, self.v_conv[slot], ld['v_sconv_static'], ld['v_sconv_wproj'], F, B, K)
        k_heads = [_l2_clip(k_raw[h_i * B:(h_i + 1) * B], c['qk_l2_clip_threshold']) for h_i in range(F)]
        v_heads = [_unweighted_rmsnorm(v_raw[h_i * B:(h_i + 1) * B], eps) for h_i in range(F)]
        self.k_cache[slot].append(k_heads)
        self.v_cache[slot].append(v_heads)

        # Relative position bias
        r_raw = _matvec(ld['r_proj'], q_in)
        ext = c['sliding_window_size'] if is_sliding else c['rel_extent']
        rel_bias = []
        for head in range(A):
            rv = [r_raw[head * d_rel + d] * ld['rel_scale'][head][d] for d in range(d_rel)]
            rv = _l2_clip(rv, c['rel_l2_clip_threshold'])
            if not is_sliding:
                rv = _log_scale(rv, self.pos, c['log_scaling_n_floor'], c['log_scaling_alpha'])
            rb = [sum(rv[d] * ld['rel_proj'][d][dist] for d in range(d_rel)) for dist in range(ext)]
            rel_bias.append(rb)

        sinks = _matvec(ld['sink_proj'], q_in)
        start_t = max(0, self.pos + 1 - c['sliding_window_size']) if is_sliding else 0
        scaling = B ** -0.5
        kv_groups = A // F
        attn_out = []
        for head in range(A):
            kvh = head // kv_groups
            logits = []
            for t in range(start_t, self.pos + 1):
                dist = self.pos - t
                sc = _dot(q_heads[head], self.k_cache[slot][t][kvh]) * scaling
                if 0 <= dist < ext:
                    sc += rel_bias[head][dist]
                logits.append(sc)
            logits.append(sinks[head])
            probs = _softmax(logits)[:-1]
            oh = [0.0] * B
            for p_idx, t in enumerate(range(start_t, self.pos + 1)):
                wt = probs[p_idx]
                vt = self.v_cache[slot][t][kvh]
                for d in range(B):
                    oh[d] += wt * vt[d]
            attn_out.extend(oh)

        gate = [_sigmoid(v) for v in _matvec(ld['gate_proj'], q_in)]
        gated = [a * g for a, g in zip(attn_out, gate)]
        ao = _matvec(ld['o_proj'], gated)
        ao = _static_sconv_step(ao, self.pa_conv[slot], ld['post_attn_conv'], K)

        if is_boundary:
            residual = ao
            inner_blocks = list(block_states) + [block_residual]
        else:
            residual = [a + b for a, b in zip(block_residual, ao)]
            inner_blocks = block_states

        mlp_h = _block_attn_res(ld['mlp_input_query'], inner_blocks, residual, D)[0]
        if messages is not None:
            mlp_h = _message_gate(mlp_h, messages[3], ld['msg_gates']['mlp'], eps)
        mlp_in = _rmsnorm(mlp_h, ld['post_attention_layernorm'], eps)

        # Router
        r_logits = _matvec(ld['router_w'], mlp_in)
        r_scores = [_sigmoid(v) for v in r_logits]
        biased = [(r_scores[e] + ld['router_bias'][e], e) for e in range(c['n_routed_experts'])]
        biased.sort(key=lambda pair: (-pair[0], pair[1]))
        top_idx = [e for _, e in biased[:c['num_experts_per_tok']]]
        top_w = [r_scores[e] for e in top_idx]
        w_sum = sum(top_w) + 1e-20
        top_w = [(w / w_sum) * c['route_scale'] for w in top_w]

        # Experts (SiTU-GLU)
        moe_out = [0.0] * D
        for e, wt in zip(top_idx, top_w):
            g_vec = _matvec(ld['exp_gate'][e], mlp_in)
            u_vec = _matvec(ld['exp_up'][e], mlp_in)
            act = [_situ(gv, c['mlp_gate_softcap']) * _softcap(uv, c['mlp_up_softcap']) for gv, uv in zip(g_vec, u_vec)]
            down = _matvec(ld['exp_down'][e], act)
            for j in range(D):
                moe_out[j] += wt * down[j]

        moe_out = _static_sconv_step(moe_out, self.pm_conv[slot], ld['post_mlp_conv'], K)
        return [r + m for r, m in zip(residual, moe_out)]

    def step(self, token):
        c = self.ref['cfg']
        D, L = c['hidden_size'], c['num_hidden_layers']
        loop_start, loop_end, loop_passes = c['loop_layer_index_start'], c['loop_layer_index_end'], c['loop_num_passes']
        n_loop = loop_end - loop_start
        eps = c['rms_norm_eps']

        h = _rmsnorm(self.ref['embed_tokens'][token], self.ref['embed_norm'], eps)
        block_states = []

        # Prelude
        for i in range(loop_start):
            nh = self._run_layer(i, i, h, block_states, None)
            if i % c['n_layers_per_attn_res_block'] == 0:
                block_states = block_states + [h]
            h = nh

        pre_h, pre_blocks = h, block_states
        num_pre = len(pre_blocks)

        # Loop pass 0
        for i in range(loop_start, loop_end):
            nh = self._run_layer(i, i, h, block_states, None)
            if i % c['n_layers_per_attn_res_block'] == 0:
                block_states = block_states + [h]
            h = nh

        # Loop passes 1..loop_passes-1
        for lp in range(1, loop_passes):
            prev_blocks = block_states[num_pre + 1:]
            prev_h = h
            h, block_states = pre_h, pre_blocks
            for li, i in enumerate(range(loop_start, loop_end)):
                slot = L + (lp - 1) * n_loop + li
                msgs = _block_attn_res(self.ref['message_input_query'][li], prev_blocks, prev_h, D)
                nh = self._run_layer(i, slot, h, block_states, msgs)
                if i % c['n_layers_per_attn_res_block'] == 0:
                    block_states = block_states + [h]
                h = nh

        # Coda
        for i in range(loop_end, L):
            nh = self._run_layer(i, i, h, block_states, None)
            if i % c['n_layers_per_attn_res_block'] == 0:
                block_states = block_states + [h]
            h = nh

        h = _block_attn_res([self.ref['final_input_query']], block_states, h, D)[0]
        h = _rmsnorm(h, self.ref['norm'], eps)
        unpadded = c['unpadded_vocab_size']
        logits = [_softcap(_dot(self.ref['lm_head'][v], h), c['final_logit_softcapping']) for v in range(unpadded)]
        self.pos += 1
        return max(range(unpadded), key=lambda v: logits[v])


class Inkling2Tests(unittest.TestCase):
    def test_canonical_all_layouts(self):
        cases = [
            ('model.language_model.message_queries', 'message_input.query'),
            ('model.layers.0.attn_sconv.conv.weight', 'layers.0.post_attention_convolution.conv1d.weight'),
            ('language_model.model.layers.0.mlp_sconv.conv.weight', 'layers.0.post_mlp_convolution.conv1d.weight'),
            ('model.layers.0.self_attn.k_sconv.conv.weight', 'layers.0.self_attn.k_sconv.conv1d.weight'),
            ('model.layers.0.self_attn.v_sconv.conv.weight', 'layers.0.self_attn.v_sconv.conv1d.weight'),
            ('model.layers.6.controllers.attn.down_weight', 'layers.6.q_message_gate.down_proj.weight'),
            ('model.layers.6.controllers.k.forget_weight', 'layers.6.k_message_gate.forget_gate_proj.weight'),
            ('model.layers.6.controllers.v.gain_weight', 'layers.6.v_message_gate.message_gate_proj.weight'),
            ('model.layers.6.controllers.mlp.down_weight', 'layers.6.mlp_message_gate.down_proj.weight'),
            ('model.layers.0.mlp.gate_weight', 'layers.0.mlp.gate.weight'),
            ('model.layers.0.mlp.e_score_correction_bias', 'layers.0.mlp.gate.e_score_correction_bias'),
            ('model.layers.0.self_attn.q_l2_clip.scale', 'layers.0.self_attn.q_scale'),
            ('model.layers.0.self_attn.rel_l2_clip.scale', 'layers.0.self_attn.rel_scale'),
            ('model.layers.0.self_attn.rel_logits_proj.proj', 'layers.0.self_attn.rel_proj'),
            ('model.layers.0.mlp.experts.gate_up_proj.weight', 'layers.0.mlp.switch_mlp.gate_up_proj.weight'),
            ('model.layers.0.mlp.experts.gate_up_proj.global_scale', 'layers.0.mlp.switch_mlp.gate_up_proj.global_scale'),
            ('model.layers.0.mlp.switch_mlp.gate_proj.weight_scale_2', 'layers.0.mlp.switch_mlp.gate_proj.weight_scale_2'),
        ]
        for raw, expected in cases:
            self.assertEqual(canonical(raw), expected, raw)

    def test_parse_model_spec_variants(self):
        for mt in ('inkling2_loop', 'inkling2', 'inkling2_loop_text'):
            cfg = {
                'model_type': mt,
                'hidden_size': 2304,
                'num_hidden_layers': 24,
                'num_attention_heads': 24,
                'num_key_value_heads': 8,
                'head_dim': 128,
                'vocab_size': 201024,
                'unpadded_vocab_size': 200058,
            }
            spec = parse_model_spec(cfg)
            self.assertEqual(spec['family'], 'inkling2')
            self.assertEqual(len(spec['ints']), 19)
            self.assertEqual(len(spec['floats']), 8)
            self.assertEqual(len(spec['sliding_mask']), 24)
            self.assertEqual(spec['eos'], 200006)
            self.assertEqual(spec['sliding_mask'][5], 0)
            self.assertEqual(spec['sliding_mask'][0], 1)
        cfg_local = {
            'model_type': 'inkling2',
            'hidden_size': 64,
            'num_hidden_layers': 4,
            'num_attention_heads': 2,
            'num_key_value_heads': 2,
            'head_dim': 32,
            'vocab_size': 64,
            'local_layer_ids': [0, 2],
        }
        self.assertEqual(parse_model_spec(cfg_local)['sliding_mask'], [1, 0, 1, 0])

    def test_weights_nvfp4_and_affine_q4(self):
        for layout in ('A', 'B'):
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                build_inkling2_fixture(d, layout=layout)
                w = Weights(d)
                by_name = {name: mat for name, mat, ple in w.matrices()}
                self.assertEqual((by_name['message_input.query'].banks, by_name['message_input.query'].rows, by_name['message_input.query'].cols), (2, 4, 64))
                self.assertEqual((by_name['layers.2.attention_input.query'].banks, by_name['layers.2.attention_input.query'].rows, by_name['layers.2.attention_input.query'].cols), (1, 3, 64))
                self.assertEqual((by_name['layers.2.self_attn.k_sconv.static_weight'].rows, by_name['layers.2.self_attn.k_sconv.static_weight'].cols), (4, 64))
                self.assertEqual((by_name['layers.0.post_attention_convolution.conv1d'].banks, by_name['layers.0.post_attention_convolution.conv1d'].rows, by_name['layers.0.post_attention_convolution.conv1d'].cols), (64, 4, 1))
                self.assertFalse(any(k.startswith('vision_tower.') for k in by_name))
                if layout == 'A':
                    self.assertEqual(by_name['layers.0.self_attn.q_proj'].bits, 4)
                    self.assertLessEqual(by_name['layers.0.self_attn.q_proj'].scale.type, 2)
                    exp = by_name['layers.0.mlp.switch_mlp.gate_proj']
                    self.assertEqual((exp.bits, exp.scale.type, exp.bias.type, exp.bias.count), (4, 4, 2, 4))
                else:
                    exp = by_name['layers.0.mlp.switch_mlp.gate_up_proj']
                    self.assertEqual((exp.bits, exp.scale.type, exp.bias.type, exp.bias.count, exp.rows), (4, 4, 2, 4, 128))
                for mm in w.maps:
                    mm.close()

    def test_parity_both_layouts_and_engine_apis(self):
        for layout in ('A', 'B'):
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                _, ref = build_inkling2_fixture(d, layout=layout, seed=2026 if layout == 'A' else 4099)
                tokens_in = [3, 7, 1, 15, 22, 4, 11, 29]

                # 1. Exact FP32 reference parity (required on ARM64 where default enables int8 SDOT).
                ref_state = Inkling2RefState(ref)
                ref_out = [ref_state.step(t) for t in tokens_in]
                with patch.dict(os.environ, {'DEARQWEN_EXACT_CPU': '1'}):
                    exact_eng = Engine(d, 32, 'cpu', 2, tiny=True)
                    try:
                        self.assertEqual(exact_eng.family, 'inkling2')
                        self.assertFalse(exact_eng.has_ple)
                        eng_out = [exact_eng.step(t) for t in tokens_in]
                        self.assertEqual(eng_out, ref_out, f'Layout {layout} exact token mismatch: {eng_out} != {ref_out}')
                        for slen in (1, 2, 3, 5, 8):
                            exact_eng.reset()
                            pred = exact_eng.prefill(tokens_in[:slen], True)
                            self.assertEqual(pred, ref_out[slen - 1], f'Layout {layout} exact prefill mismatch at len={slen}')
                        exact_eng.reset()
                        exact_eng.prefill(tokens_in[:5], True)
                        self.assertEqual(exact_eng.snapshot(), 5)
                        ex_a = [exact_eng.step(t) for t in (6, 8, 12)]
                        self.assertEqual(exact_eng.restore(), 5)
                        ex_b = [exact_eng.step(t) for t in (13, 2, 9)]
                        self.assertEqual(exact_eng.restore(), 5)
                        self.assertEqual([exact_eng.step(t) for t in (6, 8, 12)], ex_a)
                        exact_eng.reset()
                        exact_eng.prefill(tokens_in[:5], True)
                        self.assertEqual([exact_eng.step(t) for t in (13, 2, 9)], ex_b)
                    finally:
                        exact_eng.close()

                # 2. Default runtime mode (fast SDOT on ARM64): determinism, prefill, snapshot/restore, stats, memory.
                with patch.dict(os.environ, {'DEARQWEN_EXACT_CPU': '0'}):
                    eng = Engine(d, 32, 'cpu', 2, tiny=True)
                    try:
                        self.assertEqual(eng.family, 'inkling2')
                        self.assertFalse(eng.has_ple)
                        default_out = [eng.step(t) for t in tokens_in]
                        eng.reset()
                        self.assertEqual([eng.step(t) for t in tokens_in], default_out)

                        # Prefill parity vs step
                        for slen in (1, 2, 3, 5, 8):
                            eng.reset()
                            pred = eng.prefill(tokens_in[:slen], True)
                            self.assertEqual(pred, default_out[slen - 1], f'Layout {layout} prefill mismatch at len={slen}')

                        # Snapshot / restore parity (including past sliding window=4!)
                        eng.reset()
                        eng.prefill(tokens_in[:5], True)
                        self.assertEqual(eng.snapshot(), 5)
                        branch_a = [eng.step(t) for t in (6, 8, 12)]
                        self.assertEqual(eng.restore(), 5)
                        branch_b = [eng.step(t) for t in (13, 2, 9)]
                        self.assertEqual(eng.restore(), 5)
                        self.assertEqual([eng.step(t) for t in (6, 8, 12)], branch_a)
                        eng.reset()
                        eng.prefill(tokens_in[:5], True)
                        self.assertEqual([eng.step(t) for t in (13, 2, 9)], branch_b)

                        # relieve_memory() and stats()
                        st = eng.stats()
                        self.assertIn('backend', st)
                        self.assertIn('kv_cache_mb', st)
                        self.assertIn('snapshot_pos', st)
                        self.assertGreaterEqual(eng.relieve_memory(), 0)
                    finally:
                        eng.close()

    def test_inkling2_tokenizer_prompt_and_calls(self):
        added = [
            {'id': 256, 'content': '<|message_system|>'},
            {'id': 257, 'content': '<|message_user|>'},
            {'id': 258, 'content': '<|message_model|>'},
            {'id': 259, 'content': '<|message_tool|>'},
            {'id': 260, 'content': '<|content_text|>'},
            {'id': 261, 'content': '<|content_thinking|>'},
            {'id': 262, 'content': '<|content_xml|>'},
            {'id': 263, 'content': '<|content_invoke_tool_json|>'},
            {'id': 264, 'content': '<|end_message|>'},
            {'id': 265, 'content': '<|content_model_end_sampling|>'},
            {'id': 266, 'content': '<|endoftext|>'},
        ]
        cfg = {
            'normalizer': None,
            'model': {'type': 'BPE', 'vocab': {ch: i for i, ch in byte_alphabet().items()}, 'merges': []},
            'added_tokens': added,
            'pre_tokenizer': {'pretokenizers': [{'type': 'Split', 'pattern': {'Regex': r'\S+|\s+'}}]},
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules', regex=re):
            f = Path(tmp) / 'tokenizer.json'
            f.write_text(json.dumps(cfg), encoding='utf-8')
            tok = Tokenizer(f)
            self.assertEqual(tok.family, 'inkling2')
            self.assertEqual(tok.stop, {265, 266})
            # Verify normalizer=None preserves NFD (does NOT fold e + combining acute into é).
            nfd = 'e\u0301'
            ids = tok.encode(nfd)
            self.assertEqual(b''.join(tok.raw[i] for i in ids).decode('utf-8'), nfd)

            tools = [{'type': 'function', 'function': {'name': 'calc', 'parameters': {'properties': {'x': {'type': 'integer'}}}}}]
            p = prompt([
                {'role': 'user', 'content': 'compute 1+1'},
                {'role': 'assistant', 'content': 'Calling', 'tool_calls': [
                    {'id': 'c1', 'type': 'function', 'function': {'name': 'calc', 'arguments': {'x': 2}}}
                ]},
                {'role': 'tool', 'name': 'calc', 'content': '4'},
            ], tools, family='inkling2')
            self.assertIn('<|message_system|>tool_declare<|content_xml|>[', p)
            self.assertIn('Thinking effort level: 0', p)
            self.assertIn('<|message_tool|>calc<|content_text|>4<|end_message|>', p)
            self.assertIn('<|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":{"x":2}}<|end_message|>', p)
            self.assertTrue(p.endswith('<|message_model|>'))

            raw_out = (
                '<|content_thinking|>secret plan<|end_message|>'
                '<|content_text|>Result is 4.<|end_message|>'
                '<|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":{"x":2}}<|end_message|>'
                '<|content_model_end_sampling|>'
            )
            txt, calls = parse_calls(raw_out, tools, family='inkling2')
            self.assertEqual(txt, 'Result is 4.')
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['function']['name'], 'calc')
            self.assertEqual(json.loads(calls[0]['function']['arguments']), {'x': 2})

            # Streaming filter with split tags
            sf = InklingStreamFilter()
            chunks = [
                '<|content_think', 'ing|>hidden', '<|end_', 'message|>',
                '<|content_te', 'xt|>Hel', 'lo ', 'world', '<|end_message|>',
                '<|message_model|>calc', '<|content_invoke_tool_json|>{"name":"calc","args":{}}<|end_message|>',
            ]
            streamed = ''.join(sf.feed(ch) for ch in chunks) + sf.flush()
            self.assertEqual(streamed, 'Hello world')

    def test_http_inkling2_streaming_and_provider(self):
        class InkMock:
            family = 'inkling2'
            ctx = 64
            stop = {9}
            raw = {
                1: b'<|content_thinking|>',
                2: b'hmm',
                3: b'<|end_message|>',
                4: b'<|content_text|>',
                5: b'Hi ',
                6: b'there',
                7: b'<|end_message|>',
            }
            seq = [1, 2, 3, 4, 5, 6, 7, 9]

            def __init__(self):
                self.i = 0

            def reset(self):
                self.i = 0

            def encode(self, text):
                return [10, 11]

            def step(self, token, predict=True, **kw):
                val = self.seq[min(self.i, len(self.seq) - 1)]
                self.i += 1
                return val

        cfg = provider('127.0.0.1', 8080, 4096, model=INKLING_MODEL)
        self.assertEqual(cfg['model'], 'dearqwen/' + INKLING_MODEL)
        self.assertIn(INKLING_MODEL, cfg['providers']['dearqwen']['models'])

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            server.key = 'test'
            mock = InkMock()
            server.engine = server.tokenizer = mock
            server.model = INKLING_MODEL
            server.session = Session(mock)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                c = http.client.HTTPConnection(*server.server_address, timeout=4)
                c.request('GET', '/v1/models', headers={'Authorization': 'Bearer test'})
                r = c.getresponse()
                self.assertEqual(r.status, 200)
                self.assertEqual(json.loads(r.read())['data'][0]['id'], INKLING_MODEL)

                body = json.dumps({
                    'model': 'dearqwen/' + INKLING_MODEL,
                    'messages': [{'role': 'user', 'content': 'Hi'}],
                    'stream': True,
                })
                c = http.client.HTTPConnection(*server.server_address, timeout=4)
                c.request('POST', '/v1/chat/completions', body, {'Authorization': 'Bearer test'})
                r = c.getresponse()
                self.assertEqual(r.status, 200)
                sse = r.read().decode('utf-8')
                self.assertIn('"content":"Hi "', sse)
                self.assertIn('"content":"there"', sse)
                self.assertNotIn('hmm', sse)
                self.assertNotIn('content_thinking', sse)
                self.assertTrue(sse.endswith('data: [DONE]\n\n'))

                # Qwen4 model name rejected when Inkling 2 is loaded
                bad = json.dumps({'model': MODEL, 'messages': [{'role': 'user', 'content': 'Hi'}]})
                c = http.client.HTTPConnection(*server.server_address, timeout=4)
                c.request('POST', '/v1/chat/completions', bad, {'Authorization': 'Bearer test'})
                self.assertEqual(c.getresponse().status, 404)
            finally:
                server.shutdown()
                t.join()

    def test_download_targets_isolated(self):
        self.assertEqual(DOWNLOAD_MODELS['qwen4']['dir'], DEFAULT_QWEN_DIR)
        self.assertEqual(DOWNLOAD_MODELS['inkling2']['dir'], Path.home() / '.dearqwen' / 'inkling2-mini')
        self.assertNotEqual(DOWNLOAD_MODELS['qwen4']['dir'], DOWNLOAD_MODELS['inkling2']['dir'])


if __name__ == '__main__':
    unittest.main()
