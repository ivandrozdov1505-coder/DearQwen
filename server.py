import argparse
import codecs
import hmac
import ipaddress
import json
import math
import os
import secrets
import statistics
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from chat import Tokenizer, compact, parse_calls, prompt
from engine import Engine, parse_model_spec
from gguf_loader import find_gguf_file, parse_gguf_inkling_spec, read_gguf_header

MODEL = 'dearqwen-qwen4'
INKLING_MODEL = 'dearqwen-inkling2-mini'
ACCEPTED_MODELS = {MODEL, 'dearqwen/' + MODEL}
HOME = Path.home() / '.dearqwen'
LOCK = threading.Lock()


def model_id(engine=None):
    return INKLING_MODEL if getattr(engine, 'family', 'qwen4') == 'inkling2' else MODEL


def accepted_models(active_model):
    return {active_model, 'dearqwen/' + active_model}


class InklingStreamFilter:
    """Incremental tag filter for Inkling 2 streaming responses.

    Holds back partial `<|...|>` structural tags, skips `<|content_thinking|>` and
    `<|content_invoke_tool_json|>` blocks, and streams `<|content_text|>` live.
    """

    _TAGS = {
        '<|content_text|>',
        '<|content_thinking|>',
        '<|content_invoke_tool_json|>',
        '<|end_message|>',
        '<|message_model|>',
        '<|content_model_end_sampling|>',
    }

    def __init__(self):
        self.mode = 'idle'
        self.buf = ''
        self.saw_tag = False

    def feed(self, piece):
        if not piece:
            return ''
        self.buf += piece
        out = []
        while self.buf:
            idx = self.buf.find('<|')
            if idx == -1:
                if self.mode == 'text':
                    if self.buf.endswith('<'):
                        if len(self.buf) > 1:
                            out.append(self.buf[:-1])
                            self.buf = '<'
                        break
                    out.append(self.buf)
                    self.buf = ''
                elif self.mode == 'skip':
                    self.buf = '<' if self.buf.endswith('<') else ''
                else:
                    # Wait in idle in case this is a tool NAME preceding <|content_invoke_tool_json|>.
                    break
                break
            if idx > 0:
                if self.mode == 'text':
                    out.append(self.buf[:idx])
                self.buf = self.buf[idx:]
            end = self.buf.find('|>')
            if end == -1:
                # Incomplete tag — hold back until closing |> arrives (cap runaway buffers).
                if len(self.buf) > 64:
                    if self.mode == 'text':
                        out.append(self.buf)
                    self.buf = ''
                break
            tag = self.buf[:end + 2]
            if tag in self._TAGS:
                self.saw_tag = True
                self.buf = self.buf[end + 2:]
                if tag == '<|content_text|>':
                    self.mode = 'text'
                elif tag in ('<|content_thinking|>', '<|content_invoke_tool_json|>'):
                    self.mode = 'skip'
                else:
                    self.mode = 'idle'
            else:
                if self.mode == 'text':
                    out.append(tag)
                self.buf = self.buf[end + 2:]
        return ''.join(out)

    def flush(self):
        rem = self.buf
        self.buf = ''
        if self.mode == 'text':
            return rem
        if self.mode == 'idle' and not self.saw_tag and '<|' not in rem:
            return rem
        return ''


def api_key():
    HOME.mkdir(mode=0o700, exist_ok=True)
    file = HOME / 'key'
    if not file.exists():
        with file.open('x') as out:
            if hasattr(os, 'fchmod'):
                os.fchmod(out.fileno(), 0o600)
            out.write(secrets.token_hex(32) + '\n')
    key = file.read_text().strip()
    if len(key) < 32 or not key.isascii():
        raise ValueError('invalid ~/.dearqwen/key')
    return key


def address(host):
    ip = ipaddress.IPv4Address(host)
    if ip.is_loopback or any(ip in ipaddress.ip_network(n) for n in ('10.0.0.0/8', '192.168.0.0/16', '172.16.0.0/12')):
        return str(ip)
    raise ValueError('use loopback or a specific private LAN IPv4')


def provider(host, port, ctx, model=MODEL):
    display = 'Inkling 2 Mini' if model == INKLING_MODEL else 'Qwen4 35B A3B'
    return {
        '$schema': 'https://opencode.ai/config.json',
        'model': 'dearqwen/' + model,
        'providers': {
            'dearqwen': {
                'name': 'DearQwen',
                'env': ['DEARQWEN_KEY'],
                'package': '@opencode/ai/providers/openai-compatible',
                'settings': {'baseURL': f'http://{address(host)}:{port}/v1', 'headerTimeout': 900000},
                'models': {
                    model: {
                        'name': display,
                        'limit': {'context': ctx, 'output': min(ctx // 4, 2048)},
                        'capabilities': {'tools': True, 'input': ['text'], 'output': ['text']},
                    }
                },
            }
        },
    }


class Session:
    """One exact-prefix cache with automatic prefix checkpointing and atomic rollback."""

    def __init__(self, engine):
        self.engine = engine
        self.ids = []
        self.prediction = None
        self.snapshot_ids = []
        self.snapshot_prediction = None
        self.dirty = False

    def _clear_all(self):
        self.ids.clear()
        self.prediction = None
        self.snapshot_ids.clear()
        self.snapshot_prediction = None
        self.dirty = False

    def begin(self, ids):
        n = len(self.ids)
        if not self.dirty and n <= len(ids) and ids[:n] == self.ids and self.prediction is not None:
            return n
        sn = len(self.snapshot_ids)
        if (sn > 0 and sn <= len(ids) and ids[:sn] == self.snapshot_ids
                and self.snapshot_prediction is not None and hasattr(self.engine, 'restore')):
            try:
                restored = self.engine.restore()
            except Exception:
                restored = -1
            if restored == sn:
                self.ids = list(self.snapshot_ids)
                self.prediction = self.snapshot_prediction
                self.dirty = False
                return sn
        self._clear_all()
        self.engine.reset()
        return 0

    def snapshot(self, prediction=None):
        if self.dirty or not self.ids or not hasattr(self.engine, 'snapshot'):
            return False
        pred = self.prediction if prediction is None else prediction
        if pred is None:
            return False
        if hasattr(self.engine, 'pos') and self.engine.pos != len(self.ids):
            return False
        try:
            pos = self.engine.snapshot()
        except Exception:
            return False
        if pos == len(self.ids):
            self.snapshot_ids = list(self.ids)
            self.snapshot_prediction = pred
            return True
        return False

    def rollback_or_reset(self):
        sn = len(self.snapshot_ids)
        if sn > 0 and self.snapshot_prediction is not None and hasattr(self.engine, 'restore'):
            try:
                pos = self.engine.restore()
            except Exception:
                pos = -1
            if pos == sn:
                self.ids = list(self.snapshot_ids)
                self.prediction = self.snapshot_prediction
                self.dirty = False
                return sn
        self._clear_all()
        try:
            self.engine.reset()
        except Exception:
            self.dirty = True
        return 0

    def push(self, token, predict=True, **sample_kwargs):
        self.prediction = None
        try:
            if sample_kwargs and any(v for k, v in sample_kwargs.items() if k in ('temperature', 'seed')):
                value = self.engine.step(token, predict, **sample_kwargs)
            else:
                value = self.engine.step(token, predict)
        except BaseException:
            self.rollback_or_reset()
            raise
        self.ids.append(token)
        if predict:
            self.prediction = value
        return value

    def push_many(self, tokens, predict_last=True, **sample_kwargs):
        if not tokens:
            return self.prediction
        if len(tokens) == 1:
            return self.push(tokens[0], predict_last, **sample_kwargs)
        self.prediction = None
        if hasattr(self.engine, 'prefill'):
            try:
                value = self.engine.prefill(tokens, predict_last, **sample_kwargs)
            except BaseException:
                self.rollback_or_reset()
                raise
            self.ids.extend(tokens)
            if predict_last:
                self.prediction = value
            return value
        value = None
        for i, tok in enumerate(tokens):
            value = self.push(tok, predict_last and i == len(tokens) - 1, **sample_kwargs)
        return value


class LocalServer(ThreadingHTTPServer):
    daemon_threads = False  # Join request threads before unmapping weights.


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(45)

    def _active_model(self):
        return getattr(self.server, 'model', model_id(getattr(self.server, 'engine', None)))

    def response(self, status, obj):
        body = compact(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, code, why):
        self.response(code, {'error': {'message': why, 'type': 'dearqwen_error', 'code': code}})

    def authorized(self):
        provided = self.headers.get('Authorization', '').encode()
        if not hmac.compare_digest(provided, b'Bearer ' + self.server.key.encode()):
            self.error(401, 'API key required')
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == '/v1/models':
            active = self._active_model()
            self.response(200, {'object': 'list', 'data': [{'id': active, 'object': 'model', 'owned_by': 'local'}]})
        elif self.path == '/health':
            info = {'status': 'busy' if LOCK.locked() else 'ok'}
            if hasattr(self.server.engine, 'stats'):
                try:
                    info.update(self.server.engine.stats())
                except Exception:
                    pass
            self.response(200, info)
        else:
            self.error(404, 'unknown endpoint')

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != '/v1/chat/completions':
            return self.error(404, 'unknown endpoint')
        if not LOCK.acquire(blocking=False):
            return self.error(429, 'one generation at a time')
        self.streaming = False
        self._session_touched = False
        try:
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n <= 2 * 1024 * 1024:
                return self.error(413, 'expected a JSON body up to 2 MiB')
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                return self.error(400, 'JSON object required')
            if data.get('model') not in accepted_models(self._active_model()):
                return self.error(404, 'unknown model')
            self.chat(data)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            if self._session_touched:
                self.server.session.rollback_or_reset()
            return
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as e:
            if self._session_touched:
                self.server.session.rollback_or_reset()
            if self.streaming:
                try:
                    self.event({'error': {'message': str(e)}})
                    self.event(None)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
            else:
                self.error(500 if isinstance(e, RuntimeError) else 400, str(e))
        finally:
            LOCK.release()

    def event(self, data):
        self.wfile.write(('data: ' + ('[DONE]' if data is None else compact(data)) + '\n\n').encode())
        self.wfile.flush()

    @staticmethod
    def _validate_float(raw, default, name, *, low=None, high=None, exclusive_low=False):
        if raw is None:
            return default
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f'{name} must be a number')
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f'{name} must be finite')
        if low is not None and (val <= low if exclusive_low else val < low):
            op = '>' if exclusive_low else '>='
            raise ValueError(f'{name} must be {op} {low}')
        if high is not None and val > high:
            raise ValueError(f'{name} must be <= {high}')
        return val

    @staticmethod
    def _validate_int(raw, default, name, *, minimum=None):
        if raw is None:
            return default
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f'{name} must be an integer')
        if minimum is not None and raw < minimum:
            raise ValueError(f'{name} must be >= {minimum}')
        return raw

    def chat(self, data):
        tok, engine = self.server.tokenizer, self.server.engine
        family = getattr(tok, 'family', getattr(engine, 'family', 'qwen4'))
        active_model = self._active_model()
        messages = data.get('messages')
        if not isinstance(messages, list) or not messages:
            raise ValueError('messages must be a non-empty list')
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get('role'), str):
                raise ValueError('each message must be an object with a string role')
        tools = data.get('tools')
        if tools is None:
            tools = []
        elif not isinstance(tools, list):
            raise ValueError('tools must be a list')
        if data.get('tool_choice') == 'none':
            tools = []
        temperature = self._validate_float(data.get('temperature'), 0.0, 'temperature', low=0.0)
        top_p = self._validate_float(data.get('top_p'), 1.0, 'top_p', low=0.0, high=1.0, exclusive_low=True)
        top_k = self._validate_int(data.get('top_k'), 0, 'top_k', minimum=0)
        seed = self._validate_int(data.get('seed'), 0, 'seed')
        stop_seqs = data.get('stop') or []
        if isinstance(stop_seqs, str):
            stop_seqs = [stop_seqs]
        elif not isinstance(stop_seqs, list) or any(not isinstance(s, str) for s in stop_seqs):
            raise ValueError('stop must be a string or list of strings')
        include_usage = bool((data.get('stream_options') or {}).get('include_usage'))
        sample_kw = {'temperature': temperature, 'top_p': top_p, 'top_k': top_k, 'seed': seed}

        raw_max = data['max_completion_tokens'] if data.get('max_completion_tokens') is not None else data.get('max_tokens', 512)
        max_tokens = self._validate_int(raw_max, 512, 'max_tokens', minimum=1)

        ids = tok.encode(prompt(messages, tools, family=family))
        if not ids or len(ids) >= engine.ctx:
            raise ValueError(f'prompt {len(ids)} tokens exceeds context {engine.ctx}')
        budget = min(max_tokens, engine.ctx - len(ids))
        meta = {'id': 'chatcmpl-' + secrets.token_hex(10), 'model': active_model, 'created': int(time.time())}

        def chunk(delta, finish=None, usage=None):
            obj = dict(meta, object='chat.completion.chunk',
                       choices=[{'index': 0, 'delta': delta, 'finish_reason': finish}])
            if usage is not None:
                obj['usage'] = usage
            self.event(obj)

        session = self.server.session
        self._session_touched = True
        start = session.begin(ids)
        if data.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.streaming = True
            chunk({'role': 'assistant'})

        nxt = session.prediction
        suffix = ids[start:]
        if suffix:
            if self.streaming and len(suffix) > 8:
                self.wfile.write(b': prefill\n\n')
                self.wfile.flush()
            # Checkpoint stable system/tools prefix when tools are present; otherwise checkpoint prompt end.
            checkpointed_sys = False
            if tools and start == 0 and len(ids) >= 2:
                try:
                    delim = '<|end_message|>' if family == 'inkling2' else '<|im_end|>\n'
                    pre_text = prompt(messages[:1], tools, family=family).split(delim, 1)[0] + delim
                    sys_ids = tok.encode(pre_text)
                except Exception:
                    sys_ids = []
                if 2 <= len(sys_ids) < len(ids) and ids[:len(sys_ids)] == sys_ids:
                    session.push_many(sys_ids, True, **sample_kw)
                    session.snapshot()
                    checkpointed_sys = True
                    nxt = session.push_many(ids[len(sys_ids):], True, **sample_kw)
            if not checkpointed_sys:
                nxt = session.push_many(suffix, True, **sample_kw)
                if len(ids) >= 2 and (not tools or len(session.snapshot_ids) < 2):
                    session.snapshot()
        elif len(ids) >= 2 and not session.snapshot_ids:
            session.snapshot()

        decoder = codecs.getincrementaldecoder('utf8')('replace')
        text, reason = '', 'length'
        completion_tokens = 0
        holdback = ''
        buffering_tool = False
        TOOL_TAG = '<tool_call'
        ink_filter = InklingStreamFilter() if family == 'inkling2' else None

        for i in range(budget):
            if nxt in tok.stop:
                reason = 'stop'
                break
            completion_tokens = i + 1
            piece = decoder.decode(tok.raw[nxt])
            text += piece
            if stop_seqs:
                hit = False
                for sq in stop_seqs:
                    idx = text.find(sq)
                    if idx != -1:
                        text = text[:idx]
                        reason = 'stop'
                        hit = True
                        break
                if hit:
                    break
            if self.streaming and piece:
                if ink_filter is not None:
                    emitted = ink_filter.feed(piece)
                    if emitted:
                        chunk({'content': emitted})
                elif not tools:
                    chunk({'content': piece})
                elif not buffering_tool:
                    holdback += piece
                    tag_pos = holdback.find(TOOL_TAG)
                    if tag_pos != -1:
                        if tag_pos > 0:
                            chunk({'content': holdback[:tag_pos]})
                        holdback = holdback[tag_pos:]
                        buffering_tool = True
                    elif len(holdback) > len(TOOL_TAG):
                        emit_n = len(holdback) - len(TOOL_TAG)
                        chunk({'content': holdback[:emit_n]})
                        holdback = holdback[emit_n:]
            if i + 1 < budget:
                nxt = session.push(nxt, **sample_kw)

        tail = decoder.decode(b'', final=True)
        text += tail
        calls = []
        if family == 'inkling2':
            text, calls = parse_calls(text, tools, family='inkling2')
            if calls:
                reason = 'tool_calls'
        elif tools:
            if buffering_tool:
                _, calls = parse_calls(holdback + tail, tools)
                if calls:
                    reason = 'tool_calls'
                text, _ = parse_calls(text, tools)
            else:
                text, calls = parse_calls(text, tools)
                if calls:
                    reason = 'tool_calls'
        msg = {'role': 'assistant', 'content': text}
        if calls:
            msg['tool_calls'] = calls
        usage = {'prompt_tokens': len(ids), 'completion_tokens': completion_tokens,
                 'total_tokens': len(ids) + completion_tokens}
        if self.streaming:
            if ink_filter is not None:
                rem = ink_filter.feed(tail) + ink_filter.flush()
                if rem:
                    chunk({'content': rem})
            elif tools and not buffering_tool and (holdback or tail):
                rem = holdback + tail
                if rem:
                    chunk({'content': rem})
            elif not tools and tail:
                chunk({'content': tail})
            for j, call in enumerate(calls):
                chunk({'tool_calls': [dict(call, index=j)]})
            chunk({}, reason)
            if include_usage:
                self.event(dict(meta, object='chat.completion.chunk', choices=[], usage=usage))
            self.event(None)
        else:
            self.response(200, dict(meta, object='chat.completion', usage=usage,
                                    choices=[{'index': 0, 'message': msg, 'finish_reason': reason}]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['serve', 'config', 'check', 'key', 'bench'])
    parser.add_argument('--dir', type=Path, default=HOME / 'model')
    parser.add_argument('--host', type=address, default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--ctx', type=int, default=4096)
    parser.add_argument('--backend', choices=['auto', 'cpu', 'gpu', 'npu', 'hybrid'], default='auto')
    parser.add_argument('--threads', type=int, default=0)
    parser.add_argument('--vram-mb', type=int, default=0)
    parser.add_argument('--retune', action='store_true')
    parser.add_argument('--prompt-tokens', type=int, default=0)
    parser.add_argument('--prompt', default='2 + 2 = ?')
    parser.add_argument('--decode-tokens', type=int, default=16)
    args = parser.parse_args()
    if args.decode_tokens < 1:
        parser.error('--decode-tokens must be >= 1')
    if args.command == 'config':
        active = MODEL
        cfg_path = args.dir / 'config.json' if args.dir.is_dir() else None
        if cfg_path is not None and cfg_path.exists():
            try:
                spec = parse_model_spec(json.loads(cfg_path.read_text(encoding='utf-8')))
                active = INKLING_MODEL if spec.get('family') == 'inkling2' else MODEL
            except Exception:
                pass
        else:
            gp = find_gguf_file(args.dir)
            if gp is not None:
                try:
                    _, gmeta, _, _ = read_gguf_header(gp, include_tokenizer=False, read_tensors=False)
                    spec = parse_gguf_inkling_spec(gmeta)
                    active = INKLING_MODEL if spec.get('family') == 'inkling2' else MODEL
                except Exception:
                    pass
        print(json.dumps(provider(args.host, args.port, args.ctx, model=active), indent=2))
        return
    if args.command == 'key':
        print(api_key())
        return
    tok_json = (args.dir / 'tokenizer.json') if args.dir.is_dir() else (args.dir.parent / 'tokenizer.json')
    if tok_json.exists():
        tokenizer = Tokenizer(tok_json)
    else:
        gp = find_gguf_file(args.dir)
        if gp is None:
            raise FileNotFoundError(f'missing tokenizer.json and no GGUF found in {args.dir}')
        tokenizer = Tokenizer.from_gguf(gp)
    engine = Engine(args.dir, args.ctx, args.backend, args.threads,
                    vram_mb=args.vram_mb, retune=args.retune)
    try:
        # Force every layer and lm_head to run before advertising readiness.
        t = time.monotonic()
        warmup = tokenizer.extra.get('<|im_start|>')
        if warmup is None:
            warmup = tokenizer.extra.get('<|message_user|>', 0)
        token = engine.step(warmup)
        print(f'First step: {time.monotonic() - t:.2f}s, predicted token {token}', file=sys.stderr)
        engine.reset()
        if args.command == 'bench':
            ids = tokenizer.encode(prompt([{'role': 'user', 'content': args.prompt}], [], family=tokenizer.family))
            if args.prompt_tokens > len(ids):
                ids = (ids * ((args.prompt_tokens // len(ids)) + 1))[:args.prompt_tokens]
            start = time.monotonic()
            token = engine.prefill(ids, True)
            elapsed = time.monotonic() - start
            print(f'Prefill {len(ids)} tokens in {elapsed:.2f}s ({len(ids) / max(elapsed, 1e-6):.2f} tok/s)')
            start = time.monotonic()
            answer = []
            step_times = []
            max_decode = min(args.decode_tokens, max(0, args.ctx - len(ids)))
            for _ in range(max_decode):
                if token in tokenizer.stop:
                    break
                answer.append(tokenizer.raw[token])
                ts = time.monotonic()
                token = engine.step(token)
                dt = time.monotonic() - ts
                if token not in tokenizer.stop and dt > 0.0:
                    step_times.append(dt)
            elapsed = time.monotonic() - start
            print(f'Decode {len(answer)} tokens in {elapsed:.2f}s ({len(answer) / max(elapsed, 1e-6):.2f} tok/s)')
            if step_times:
                tps_samples = [1.0 / dt for dt in step_times]
                avg_tps = len(step_times) / sum(step_times)
                med_tps = statistics.median(tps_samples)
                min_tps = min(tps_samples)
                print(f'Decode tok/s: avg={avg_tps:.2f}, median={med_tps:.2f}, min={min_tps:.2f} (n={len(step_times)})')
            else:
                print('Decode tok/s: avg=0.00, median=0.00, min=0.00 (n=0)')
            print('Answer:', repr(b''.join(answer).decode('utf8', 'replace')))
            print('Stats:', json.dumps(engine.stats(), indent=2))
        if args.command == 'serve':
            with LocalServer((args.host, args.port), Handler) as http:
                http.key, http.engine, http.tokenizer = api_key(), engine, tokenizer
                http.model = model_id(engine)
                http.session = Session(engine)
                print(f'http://{args.host}:{args.port}/v1', flush=True)
                http.serve_forever()
    finally:
        engine.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
