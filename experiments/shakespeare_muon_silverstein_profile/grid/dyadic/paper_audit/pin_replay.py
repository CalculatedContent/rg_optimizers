"""Pin frozen paper scripts to the merged WeightWatcher PR 413 without editing the solver."""
from pathlib import Path
import subprocess

PAPER = 'f8de7065693e1555d09daa45341dd3b29bdf6e87'
REPO = Path('experiments/estimator_paper_093')
OLD = '13301de90abbefe97aafc47989fe060d699aea3b'
NEW = '8a82ea0e8c9e46c3f347499b74e16080ef19e474'
PINS = {
    OLD: NEW,
    '106fac28e9a5cf6445df6493b644f66d0cd6c2e3': 'd3f1869095d1113961cf95d34598ab5e036eb5d3',
    'c9e28f489407e7482111f3b3efcdc3bf30463ff43493e882ff095514fa867caa':
    '52f9d24cf4fdd6067cfd0714fb08ff3a65d4241e4cb8251572fc63ff2bbeb44d',
}


def apply():
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == PAPER
    for p in REPO.rglob('*.py'):
        text = before = p.read_text()
        for old, new in PINS.items():
            text = text.replace(old, new)
        if text != before:
            p.write_text(text)


if __name__ == '__main__':
    apply()
