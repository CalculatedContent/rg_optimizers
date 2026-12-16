"""Use five unmodified CPU source files from the pinned WeightWatcher revision."""
import hashlib
from pathlib import Path
import sys
import urllib.request

REV = '7c9df9b0df5ea7d81fa24caa51df8704b30a69f1'
FILES = {
    'WW_fit_backends.py': '1046f64102f824cd123f1498a16d88f9ada64bfd',
    'WW_powerlaw.py': 'd44fc97f174d13d2248d5197e5bdcc318b60c0ce',
    'WW_sharp_mp.py': '5f0246da1fb33c9d004fffa6a1e6f47e63443665',
    'WW_silverstein.py': '88c5e0ca9e1c07d21bd6a71ca894cc53c9d511ab',
    'constants.py': 'c00276e1dcce0cddd13590fba546389bd8d6ad41'
}
HERE = Path(__file__).resolve().parent


def prepare(source=None):
    dest = HERE / 'ww'
    dest.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        if source:
            data = (Path(source) / name).read_bytes()
        elif (dest / name).is_file():
            data = (dest / name).read_bytes()
        else:
            url = f'https://raw.githubusercontent.com/CalculatedContent/WeightWatcher/{REV}/weightwatcher/{name}'
            with urllib.request.urlopen(url, timeout=45) as resp:
                data = resp.read()
        if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest() != digest:
            raise ValueError(f'{name} differs from WeightWatcher {REV}')
        if not (dest / name).exists() or source:
            (dest / name).write_bytes(data)


if __name__ == '__main__':
    prepare(*sys.argv[1:])
