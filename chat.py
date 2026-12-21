"""Text-only Qwen4 and Inkling 2 compatibility tokenizer and OpenAI chat translation."""
import json
import re
import secrets
import unicodedata
from functools import lru_cache


def byte_alphabet():
    raw = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [i for i in range(256) if i not in raw]
    return {i: chr(i) for i in raw} | {i: chr(256 + k) for k, i in enumerate(other)}


class Tokenizer:
    def __init__(self, path):
        import regex
        cfg = json.loads(path.read_text(encoding='utf-8'))
        model = cfg['model']
        if model['type'] != 'BPE':
            raise ValueError('expected tokenizer-compat BPE')
        self.vocab = model['vocab']
        self.ranks = {tuple(m.split(' ') if isinstance(m, str) else m): i for i, m in enumerate(model['merges'])}
        self.alphabet = byte_alphabet()
        reverse = {v: k for k, v in self.alphabet.items()}
        self.raw = {i: bytes(reverse[ch] for ch in token) for token, i in self.vocab.items()}
        self.extra = {x['content']: x['id'] for x in cfg.get('added_tokens', [])}
        self.raw.update({v: k.encode() for k, v in self.extra.items()})
        if '<|message_user|>' in self.extra and '<|content_model_end_sampling|>' in self.extra:
            self.family = 'inkling2'
            self.stop = {self.extra[t] for t in ('<|content_model_end_sampling|>', '<|endoftext|>') if t in self.extra}
        else:
            self.family = 'qwen4'
            self.stop = {self.extra[t] for t in ('<|im_end|>', '<|endoftext|>') if t in self.extra}
            if '<|im_end|>' not in self.extra:
                raise ValueError('missing Qwen tokens')
        norm = cfg.get('normalizer')
        self._use_nfc = (self.family == 'qwen4' and norm is None) or (
            isinstance(norm, dict) and norm.get('type') == 'NFC'
        )
        self.special = (
            re.compile('(' + '|'.join(map(re.escape, sorted(self.extra, key=len, reverse=True))) + ')')
            if self.extra else None
        )
        pre = cfg.get('pre_tokenizer') or {}
        if pre.get('type') == 'Split':
            split = pre
        else:
            split = next((t for t in pre.get('pretokenizers', []) if t.get('type') == 'Split'), None)
        self.split = regex.compile(split['pattern']['Regex']) if split else None

    @classmethod
    def from_gguf(cls, path):
        """Construct a Tokenizer directly from GGUF tokenizer.ggml metadata."""
        import regex
        from gguf_loader import read_gguf_header
        _, meta, _, _ = read_gguf_header(path, include_tokenizer=True, read_tensors=False)
        tokens = meta.get('tokenizer.ggml.tokens')
        if not tokens:
            raise ValueError(f'GGUF lacks tokenizer.ggml.tokens: {path}')
        merges = meta.get('tokenizer.ggml.merges') or []
        token_types = meta.get('tokenizer.ggml.token_type') or [1] * len(tokens)
        self = cls.__new__(cls)
        self.vocab = {tok: i for i, tok in enumerate(tokens)}
        self.ranks = {
            tuple(m.split(' ', 1) if isinstance(m, str) else m): i
            for i, m in enumerate(merges)
        }
        self.alphabet = byte_alphabet()
        reverse = {v: k for k, v in self.alphabet.items()}
        self.extra = {}
        self.raw = {}
        for i, tok in enumerate(tokens):
            tt = token_types[i] if i < len(token_types) else 1
            if tt in (3, 4):  # control / user-defined special tokens
                self.extra[tok] = i
                self.raw[i] = tok.encode('utf-8')
            else:
                try:
                    self.raw[i] = bytes(reverse[ch] for ch in tok)
                except KeyError:
                    self.raw[i] = tok.encode('utf-8')
        pre = str(meta.get('tokenizer.ggml.pre', '')).lower()
        if '<|message_user|>' in self.extra or 'inkling2' in pre:
            self.family = 'inkling2'
            self.stop = {
                self.extra[t] for t in ('<|content_model_end_sampling|>', '<|endoftext|>') if t in self.extra
            }
            eos_id = meta.get('tokenizer.ggml.eos_token_id')
            if isinstance(eos_id, int):
                self.stop.add(eos_id)
        else:
            self.family = 'qwen4'
            self.stop = {self.extra[t] for t in ('<|im_end|>', '<|endoftext|>') if t in self.extra}
        self._use_nfc = (self.family == 'qwen4')
        self.special = (
            re.compile('(' + '|'.join(map(re.escape, sorted(self.extra, key=len, reverse=True))) + ')')
            if self.extra else None
        )
        # Standard GPT-2 / Inkling-2 byte-BPE pre-tokenizer regex.
        self.split = regex.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
        )
        return self

    @lru_cache(maxsize=16384)
    def bpe(self, piece):
        if not piece:
            return ()
        parts = [self.alphabet[b] for b in piece.encode()]
        while len(parts) > 1:
            rank, index = min((self.ranks.get((a, b), 10**9), j)
                              for j, (a, b) in enumerate(zip(parts, parts[1:])))
            if rank == 10**9:
                break
            parts[index:index + 2] = [parts[index] + parts[index + 1]]
        return tuple(self.vocab[p] for p in parts)

    def encode(self, text):
        if self._use_nfc:
            text = unicodedata.normalize('NFC', text)
        parts = self.special.split(text) if self.special else [text]
        result = []
        for part in parts:
            if not part:
                continue
            if part in self.extra:
                result.append(self.extra[part])
            elif self.split is None:
                result.extend(self.bpe(part))
            else:
                last = 0
                for m in self.split.finditer(part):
                    if m.start() > last:
                        result.extend(self.bpe(part[last:m.start()]))
                    result.extend(self.bpe(m.group()))
                    last = m.end()
                if last < len(part):
                    result.extend(self.bpe(part[last:]))
        return result


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def _compact_sorted(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def _extract_message(message):
    if not isinstance(message, dict):
        raise ValueError('message must be an object')
    role = message.get('role')
    if not isinstance(role, str):
        raise ValueError('role required')
    if role == 'developer':
        role = 'system'
    if role not in ('user', 'system', 'assistant', 'tool'):
        raise ValueError('unsupported role')
    body = message.get('content') or ''
    if isinstance(body, list):
        if any(not isinstance(part, dict) or part.get('type') != 'text' or not isinstance(part.get('text'), str) for part in body):
            raise ValueError('text only')
        body = ''.join(part['text'] for part in body)
    if not isinstance(body, str):
        raise ValueError('text required')
    return role, body


def prompt_inkling2(messages, tools=None, reasoning_effort=0.0):
    """Format messages and tools following the official Inkling 2 chat template."""
    if not isinstance(messages, list) or not messages:
        raise ValueError('messages required')
    out = []
    if tools:
        out.append(f'<|message_system|>tool_declare<|content_xml|>{_compact_sorted(tools)}<|end_message|>')
    effort = int(reasoning_effort) if float(reasoning_effort).is_integer() else reasoning_effort
    out.append(f'<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>')
    call_names = {}
    for message in messages:
        role, body = _extract_message(message)
        if role == 'system':
            out.append(f'<|message_system|><|content_text|>{body}<|end_message|>')
        elif role == 'user':
            out.append(f'<|message_user|><|content_text|>{body}<|end_message|>')
        elif role == 'tool':
            name = message.get('name') or call_names.get(message.get('tool_call_id'), '')
            out.append(f'<|message_tool|>{name}<|content_text|>{body}<|end_message|>')
        elif role == 'assistant':
            if body:
                out.append(f'<|message_model|><|content_text|>{body}<|end_message|>')
            for call in message.get('tool_calls') or []:
                fn = call['function']
                fn_name = fn['name']
                if call.get('id'):
                    call_names[call['id']] = fn_name
                args = fn.get('arguments', {})
                if isinstance(args, str):
                    args = json.loads(args)
                payload = compact({'name': fn_name, 'args': args})
                out.append(f'<|message_model|>{fn_name}<|content_invoke_tool_json|>{payload}<|end_message|>')
            out.append('<|content_model_end_sampling|>')
    out.append('<|message_model|>')
    return ''.join(out)


def parse_inkling2_calls(text, tools):
    """Extract clean assistant text and OpenAI tool_calls from Inkling 2 model output."""
    allowed = {t['function']['name']: t['function'] for t in (tools or [])}
    cleaned = text.replace('<|content_model_end_sampling|>', '')
    calls = []

    def convert_call(m):
        tag_name, raw_json = m.groups()
        try:
            payload = json.loads(raw_json.strip())
        except ValueError:
            return m[0]
        if not isinstance(payload, dict):
            return m[0]
        name = payload.get('name') or tag_name.strip()
        if name not in allowed:
            return m[0]
        args = payload.get('args', payload.get('arguments', {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return m[0]
        if not isinstance(args, dict):
            args = {'value': args}
        calls.append({
            'id': 'call_' + secrets.token_hex(8),
            'type': 'function',
            'function': {'name': name, 'arguments': compact(args)},
        })
        return ''

    if allowed:
        cleaned = re.sub(
            r'<\|message_model\|>([^<]*)<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>',
            convert_call,
            cleaned,
            flags=re.S,
        )

    if '<|content_' not in cleaned and '<|end_message|>' not in cleaned and '<|message_model|>' not in cleaned:
        return cleaned, calls

    # Extract only <|content_text|> segments; ignore <|content_thinking|> and consumed tool JSON.
    text_parts = []
    pos = 0
    tag_re = re.compile(r'<\|(content_text|content_thinking|content_invoke_tool_json|end_message|message_model)\|>')
    mode = 'idle'
    while pos < len(cleaned):
        m = tag_re.search(cleaned, pos)
        if not m:
            if mode == 'text':
                text_parts.append(cleaned[pos:])
            break
        chunk = cleaned[pos:m.start()]
        if mode == 'text':
            text_parts.append(chunk)
        tag = m.group(1)
        if tag == 'content_text':
            mode = 'text'
        elif tag in ('content_thinking', 'content_invoke_tool_json'):
            mode = 'skip'
        else:
            mode = 'idle'
        pos = m.end()
    return ''.join(text_parts), calls


def prompt(messages, tools, family='qwen4', reasoning_effort=0.0):
    if family == 'inkling2':
        return prompt_inkling2(messages, tools, reasoning_effort=reasoning_effort)
    if not isinstance(messages, list) or not messages:
        raise ValueError('messages required')
    pre = 'Reasoning effort is set to off.'
    if tools:
        pre += '\n\n# Tools\n\nAvailable function signatures:\n<tools>\n'
        pre += '\n'.join(map(compact, tools)) + '\n</tools>\n\nCall functions using this exact format:\n'
        pre += '<tool_call>\n<function={name}>\n<parameter={name}>\n{value}\n</parameter>\n</function>\n</tool_call>'
    out = [f'<|im_start|>system\n{pre}<|im_end|>\n']
    for message in messages:
        role, body = _extract_message(message)
        body = body.replace('<|im_start|>', '<|im_start |>').replace('<|im_end|>', '<|im_end |>')
        if role == 'assistant':
            body = '<think></think>' + body
            for call in message.get('tool_calls') or []:
                fn = call['function']
                args = fn.get('arguments', {})
                if isinstance(args, str):
                    args = json.loads(args)
                body += '<tool_call>\n<function=' + fn['name'] + '>\n'
                for k, v in args.items():
                    body += f'<parameter={k}>\n' + (v if isinstance(v, str) else compact(v)) + '\n</parameter>\n'
                body += '</function>\n</tool_call>'
        if role == 'tool':
            body += '\n'
        out.append(f'<|im_start|>{role}\n{body}<|im_end|>\n')
    return ''.join(out) + '<|im_start|>assistant\n<think></think>'


def parse_calls(text, tools, family='qwen4'):
    if family == 'inkling2':
        return parse_inkling2_calls(text, tools)
    allowed = {t['function']['name']: t['function'] for t in tools}
    calls = []

    def convert(m):
        name, body = m.groups()
        if name not in allowed:
            return m[0]
        schema = allowed[name].get('parameters', {}).get('properties', {})
        args = {}
        for key, value in re.findall(r'<parameter=([^>]+)>\n?(.*?)\n?</parameter>', body, re.S):
            kind = schema.get(key, {}).get('type')
            if kind in ('integer', 'boolean', 'number', 'array', 'object', 'null'):
                try:
                    value = json.loads(value)
                except ValueError:
                    return m[0]
            args[key] = value
        if re.sub(r'<parameter=[^>]+>.*?</parameter>', '', body, flags=re.S).strip():
            return m[0]
        calls.append({'id': 'call_' + secrets.token_hex(8), 'type': 'function',
                      'function': {'name': name, 'arguments': compact(args)}})
        return ''

    rest = re.sub(r'<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>', convert, text, flags=re.S)
    return rest, calls
