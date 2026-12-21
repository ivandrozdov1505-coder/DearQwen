import argparse
import codecs
import hmac
import ipaddress
import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from chat import Tokenizer, compact, parse_calls, prompt
from engine import Engine

MODEL = 'dearqwen-qwen4'
ACCEPTED_MODELS = {MODEL, 'dearqwen/' + MODEL}
HOME = Path.home() / '.dearqwen'
LOCK = threading.Lock()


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


def provider(host, port, ctx):
    return {
        '$schema': 'https://opencode.ai/config.json',
        'model': 'dearqwen/' + MODEL,
        'providers': {
            'dearqwen': {
                'name': 'DearQwen',
                'env': ['DEARQWEN_KEY'],
                'package': '@opencode/ai/providers/openai-compatible',
                'settings': {'baseURL': f'http://{address(host)}:{port}/v1', 'headerTimeout': 900000},
                'models': {
                    MODEL: {
                        'name': 'Qwen4 35B A3B',
                        'limit': {'context': ctx, 'output': min(ctx // 4, 2048)},
                        'capabilities': {'tools': True, 'input': ['text'], 'output': ['text']},
                    }
                },
            }
        },
    }


class Session:
    """One exact-prefix cache backed by batched prefill. Never expose or persist prompts."""

    def __init__(self, engine):
        self.engine = engine
        self.ids = []
        self.prediction = None

    def begin(self, ids):
        n = len(self.ids)
        if n > len(ids) or ids[:n] != self.ids or self.prediction is None:
            self.ids.clear()
            self.engine.reset()
            return 0
        return n

    def push(self, token, predict=True, **sample_kwargs):
        self.prediction = None
        if sample_kwargs and any(v for k, v in sample_kwargs.items() if k in ('temperature', 'seed')):
            value = self.engine.step(token, predict, **sample_kwargs)
        else:
            value = self.engine.step(token, predict)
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
            value = self.engine.prefill(tokens, predict_last, **sample_kwargs)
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
            self.response(200, {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'owned_by': 'local'}]})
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
        try:
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n <= 2 * 1024 * 1024:
                return self.error(413, 'expected a JSON body up to 2 MiB')
            data = json.loads(self.rfile.read(n))
            if data.get('model') not in ACCEPTED_MODELS:
                return self.error(404, 'unknown model')
            self.chat(data)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as e:
            if self.streaming:
                self.event({'error': {'message': str(e)}})
                self.event(None)
            else:
                self.error(500 if isinstance(e, RuntimeError) else 400, str(e))
        finally:
            LOCK.release()

    def event(self, data):
        self.wfile.write(('data: ' + ('[DONE]' if data is None else compact(data)) + '\n\n').encode())
        self.wfile.flush()

    def chat(self, data):
        tok, engine = self.server.tokenizer, self.server.engine
        tools = data.get('tools') or []
        if data.get('tool_choice') == 'none':
            tools = []
        temperature = float(data.get('temperature') or 0.0)
        top_p = float(data.get('top_p', 1.0))
        top_k = int(data.get('top_k') or 0)
        seed = int(data.get('seed') or 0)
        stop_seqs = data.get('stop') or []
        if isinstance(stop_seqs, str):
            stop_seqs = [stop_seqs]
        include_usage = bool((data.get('stream_options') or {}).get('include_usage'))
        sample_kw = {'temperature': temperature, 'top_p': top_p, 'top_k': top_k, 'seed': seed}

        ids = tok.encode(prompt(data['messages'], tools))
        if not ids or len(ids) >= engine.ctx:
            raise ValueError(f'prompt {len(ids)} tokens, context {engine.ctx}')
        budget = min(int(data.get('max_completion_tokens') or data.get('max_tokens', 512)), engine.ctx - len(ids))
        if budget < 1:
            raise ValueError('invalid max_tokens')
        meta = {'id': 'chatcmpl-' + secrets.token_hex(10), 'model': MODEL, 'created': int(time.time())}

        def chunk(delta, finish=None, usage=None):
            obj = dict(meta, object='chat.completion.chunk',
                       choices=[{'index': 0, 'delta': delta, 'finish_reason': finish}])
            if usage is not None:
                obj['usage'] = usage
            self.event(obj)

        session = self.server.session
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
            nxt = session.push_many(suffix, True, **sample_kw)

        decoder = codecs.getincrementaldecoder('utf8')('replace')
        text, reason = '', 'length'
        completion_tokens = 0
        holdback = ''
        buffering_tool = False
        TOOL_TAG = '<tool_call'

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
                if not tools:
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
        if tools:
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
            if tools and not buffering_tool and (holdback or tail):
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
    args = parser.parse_args()
    if args.command == 'config':
        print(json.dumps(provider(args.host, args.port, args.ctx), indent=2))
        return
    if args.command == 'key':
        print(api_key())
        return
    tokenizer = Tokenizer(args.dir / 'tokenizer.json')
    engine = Engine(args.dir, args.ctx, args.backend, args.threads,
                    vram_mb=args.vram_mb, retune=args.retune)
    try:
        # Force every layer and lm_head to run before advertising readiness.
        t = time.monotonic()
        token = engine.step(tokenizer.extra['<|im_start|>'])
        print(f'First step: {time.monotonic() - t:.2f}s, predicted token {token}', file=sys.stderr)
        engine.reset()
        if args.command == 'bench':
            ids = tokenizer.encode(prompt([{'role': 'user', 'content': '2 + 2 = ?'}], []))
            if args.prompt_tokens > len(ids):
                ids = (ids * ((args.prompt_tokens // len(ids)) + 1))[:args.prompt_tokens]
            start = time.monotonic()
            token = engine.prefill(ids, True)
            elapsed = time.monotonic() - start
            print(f'Prefill {len(ids)} tokens in {elapsed:.2f}s ({len(ids) / elapsed:.2f} tok/s)')
            start = time.monotonic()
            answer = []
            for _ in range(16):
                if token in tokenizer.stop:
                    break
                answer.append(tokenizer.raw[token])
                token = engine.step(token)
            elapsed = time.monotonic() - start
            print(f'Decode {len(answer)} tokens in {elapsed:.2f}s ({len(answer) / max(elapsed, 1e-6):.2f} tok/s)')
            print('Answer:', repr(b''.join(answer).decode('utf8', 'replace')))
            print('Stats:', json.dumps(engine.stats(), indent=2))
        if args.command == 'serve':
            with LocalServer((args.host, args.port), Handler) as http:
                http.key, http.engine, http.tokenizer = api_key(), engine, tokenizer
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
