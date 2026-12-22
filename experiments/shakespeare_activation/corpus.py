"""Restore the exact frozen Shakespeare input when sparse checkout omits it."""
from hashlib import sha256
from pathlib import Path
import time
from urllib.request import urlopen

EXPECTED = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def ensure_corpus(source):
    path = Path(source) / 'data' / 'input.txt'
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != EXPECTED:
            raise ValueError(f'Frozen corpus checksum mismatch at {path}')
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(URL, timeout=45) as response:
                data = response.read(1_115_395)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    if sha256(data).hexdigest() != EXPECTED:
        raise ValueError('Downloaded corpus failed SHA-256 verification')
    tmp = path.with_suffix('.verified.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)
    print('Restored verified corpus', EXPECTED, flush=True)
    return path
