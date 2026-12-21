"""Download data only. Resolve one revision per repository, resume and verify LFS."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request

REPO = 'AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-2bit'
TOKENIZER = 'Qwen/Qwen4-35B-A3B'
DIR = Path.home() / '.dearqwen' / 'model'

MODELS = {
    'qwen4': {
        'repo': REPO,
        'tokenizer': TOKENIZER,
        'tokenizer_file': 'tokenizer-compat/tokenizer.json',
        'dir': DIR,
    },
    'inkling2': {
        'repo': 'lmstudio-community/Inkling-2-Mini-MLX-4bit',
        'tokenizer': 'lmstudio-community/Inkling-2-Mini-MLX-4bit',
        'tokenizer_file': 'tokenizer.json',
        'dir': Path.home() / '.dearqwen' / 'inkling2-mini',
    },
}


def plan(repo, *, out_dir=None, tokenizer_repo=TOKENIZER, tokenizer_file='tokenizer-compat/tokenizer.json'):
    target_dir = DIR if out_dir is None else Path(out_dir)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}?blobs=true', timeout=60) as response:
        meta = json.load(response)
    rev = meta['sha']
    if not re.fullmatch('[a-f0-9]{40}', rev):
        raise ValueError('bad revision')
    is_tok_only = (repo == tokenizer_repo and tokenizer_file != 'tokenizer.json')
    for item in meta['siblings']:
        name = item['rfilename']
        if is_tok_only:
            if name != tokenizer_file:
                continue
        elif repo == tokenizer_repo and name == tokenizer_file:
            pass
        elif not re.fullmatch(r'(?:[\w.-]+\.safetensors|config\.json|model\.safetensors\.index\.json)', name):
            continue
        digest = item.get('lfs', {}).get('sha256', '')
        if name.endswith('.safetensors') and not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError(f'no SHA256: {name}')
        yield (f'https://huggingface.co/{repo}/resolve/{rev}/{name}', target_dir / Path(name).name, item['size'], digest)


def verified(path, size, digest):
    if not path.exists() or path.stat().st_size != size:
        return False
    if digest:
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'SHA256 mismatch, move or remove {path} before retry')
    return True


def main():
    parser = argparse.ArgumentParser(description='Download model weights with LFS SHA-256 verification and resume.')
    parser.add_argument('--model', choices=tuple(MODELS), default='qwen4')
    args = parser.parse_args()
    spec = MODELS[args.model]
    target_dir = spec['dir']
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if spec['repo'] == spec['tokenizer']:
        items = list(plan(spec['repo'], out_dir=target_dir, tokenizer_repo=spec['tokenizer'], tokenizer_file=spec['tokenizer_file']))
    else:
        items = [
            *plan(spec['repo'], out_dir=target_dir, tokenizer_repo=spec['tokenizer'], tokenizer_file=spec['tokenizer_file']),
            *plan(spec['tokenizer'], out_dir=target_dir, tokenizer_repo=spec['tokenizer'], tokenizer_file=spec['tokenizer_file']),
        ]
    names = {f.name for _, f, _, _ in items}
    if not {'tokenizer.json', 'config.json'} <= names or not any(n.endswith('.safetensors') for n in names):
        sys.exit('Incomplete Hugging Face manifest')
    if any(f.name not in names for f in target_dir.glob('*.safetensors')):
        sys.exit('Unexpected weights in ' + str(target_dir))
    pending = []
    remaining = 0
    for url, file, size, digest in items:
        if verified(file, size, digest) and digest:
            continue
        tmp = file.with_name(file.name + '.' + url.split('/')[-2] + '.part')
        remaining += max(0, size - (tmp.stat().st_size if tmp.exists() else 0))
        pending.append((url, file, tmp, size, digest))
    print(f'To download ({args.model} -> {target_dir}): {remaining / 1e9:.2f} GB', flush=True)
    if shutil.disk_usage(target_dir).free < remaining + 1024**3:
        sys.exit('Insufficient free space')
    for url, file, tmp, size, digest in pending:
        if not verified(tmp, size, digest):
            subprocess.run(['curl', '-fL', '--proto', '=https', '--proto-redir', '=https', '--retry', '4',
                            '--continue-at', '-', '--output', str(tmp), url], check=True)
        if not verified(tmp, size, digest):
            sys.exit('Size mismatch: ' + str(tmp))
        tmp.replace(file)


if __name__ == '__main__':
    main()
