"""Verify installed package before any fit and record the wheel digest."""
from importlib.metadata import version
from pathlib import Path
import weightwatcher, hashlib, sys, json, os
assert weightwatcher.__version__==version('weightwatcher')=='0.9.3'
source=Path(sys.argv[1])
pkg=Path(weightwatcher.__file__).parent
wheel,=Path('wheel').glob('*.whl')
files={}
for name in ['WW_powerlaw','WW_fit_backends','WW_sharp_mp','WW_silverstein','constants']:
    fn=name+'.py'
    b=(pkg/fn).read_bytes()
    assert (source/fn).read_bytes()==b,fn
    files[fn]=hashlib.sha256(b).hexdigest()
report=dict(version=version('weightwatcher'),file=wheel.name,
    sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),modules=files,
    run=os.environ['GITHUB_RUN_ID'],commit=os.environ['GITHUB_SHA'],
    versions={k:version(k) for k in ['numpy','scipy','powerlaw','pandas']})
print(report)
Path(f'part-{sys.argv[2]}.json').write_text(json.dumps(report,indent=2)+'\n')
