"""Replace both late checkpoint pairs with same-host runs while retaining first-pass exports."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
assert (root/'initial.csv').is_file()
steps=sorted((root/'matched').glob('step*'))
assert len(steps)==4
for p in steps:
    assert p.name.startswith(('step1800','step2265'))
    q=root/'raw'/p.name
    assert (p/'meta.json').read_bytes()==(q/'meta.json').read_bytes()
    assert sorted(s.relative_to(p) for s in p.rglob('*'))==sorted(s.relative_to(q) for s in q.rglob('*'))
    if not (root/'original'/p.name).exists():
        shutil.copytree(q,root/'original'/p.name)
    shutil.copytree(p,q,dirs_exist_ok=True)
