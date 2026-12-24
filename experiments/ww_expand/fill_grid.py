from select_runs import *
rows.clear()
for f in sorted(Path('grid').glob('*.json')):
 d=json.loads(f.read_text())
 put(d,'PolyPythias','step',refs(d,r'step(\d+)'),[1000,5000,10000,25000,50000,80000,110000,143000])
assert len(rows)==56
write('gridfinal',rows)
