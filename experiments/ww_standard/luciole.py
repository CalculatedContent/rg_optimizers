"""Download only the three pinned data files for each released Luciole snapshot."""
import hashlib
import json
import re
import time

REPO = 'OpenLLM-France/Luciole-1B-Base'
API = 'https://dl.labs.linagora.com/api/'


def download(session, url, file, size, digest):
    import requests
    for attempt in range(3):
        try:
            with session.get(url, timeout=120, stream=True, allow_redirects=False) as res:
                if res.status_code != 200:
                    raise ValueError(f'Publisher HTTP {res.status_code} for {file.name}')
                h = hashlib.sha256()
                with file.open('wb') as stream:
                    for chunk in res.iter_content(1024 * 1024):
                        if stream.tell() + len(chunk) > size:
                            raise ValueError(f'Oversized {file.name}')
                        h.update(chunk)
                        stream.write(chunk)
                if h.hexdigest() != digest:
                    raise ValueError(f'SHA256 mismatch for {file.name}')
                return
        except (requests.RequestException, ValueError):
            file.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(5)


def load(r, base):
    import requests
    from luciole_model import load_model
    tag = r['tag']
    if (r['repo'] != REPO or not re.fullmatch(r'phase(?:[12]|3-annealing)-step[0-9]{7}', tag)
            or r['context'] != '256' or r['bos'] or r['sha'] != r['weights_pin'][:40]):
        raise ValueError('Unexpected Luciole plan entry')
    folder = base/'luciole'
    folder.mkdir()
    source = API + 'raw/models/' + REPO + '/' + tag + '/'
    with requests.Session() as session:
        # LINAGORA documents empty JSON for anonymous public file access.
        resp = session.post(API+'login', json={}, timeout=40, allow_redirects=False)
        token = resp.text.strip()
        if resp.status_code != 200 or not re.fullmatch(r'[A-Za-z0-9._-]+', token):
            raise ValueError('Publisher public archive access unavailable')
        session.headers['X-Auth'] = token
        download(session, source+'config.json', folder/'config.json', 32768, r['config_pin'])
        config = json.loads((folder/'config.json').read_text())
        if (config['training_steps'] != int(r['step']) or config['training_tokens'] != int(r['tokens'])
                or config['rope_theta'] != 10000 or config['max_position_embeddings'] != 4096
                or config['tie_word_embeddings'] is not True):
            raise ValueError('Incorrect Luciole training checkpoint or context')
        download(session, source+'tokenizer.json', folder/'tokenizer.json', 10000000, r['tokenizer_pin'])
        download(session, source+'model.safetensors', folder/'model.safetensors', 2638646576, r['weights_pin'])
    r.update(weights_url=source+'model.safetensors', sha_kind='first 40 hex of full checked weight SHA256')
    return load_model(folder, r)
