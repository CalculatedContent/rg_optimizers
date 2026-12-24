"""Generate sequential model jobs, fanning out only over the current model's pinned steps."""
import csv,sys
from collections import Counter
from pathlib import Path
def build(plan):
 c=Counter(r['model'] for r in csv.DictReader(open(plan+'.csv')))
 head=Path('header.txt').read_text().split('jobs:')[0]+'jobs:\n'
 jobs=[]; out=head
 for i,(name,num) in enumerate(c.items()):
    j='series_'+str(i+1)
    dep='    needs: '+jobs[-1]+'\n    if: $'+'{{ !cancelled() }}\n' if i else ''
    jobs.append(j)
    body=Path('header.txt').read_text().split('  pretraining:\n')[1].replace('~WORKERS',str(list(range(num)))).replace('~TAG checkpoint worker',name)
    out+='  '+j+':\n'+dep+body+"""      - name: Measure MODEL
        run: |
          mkdir -p out
          cp environment.txt out/
          python measure.py ~TAG MODEL @{{ matrix.i }}
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: MODEL-@{{ matrix.i }}
          path: experiments/ww_newfamilies/out/
          if-no-files-found: error
          retention-days: 10
""".replace('MODEL',name).replace('@{',chr(36)+'{')
 out+='  collect:\n    needs: ['+', '.join(jobs)+']\n'+"""    if: always()
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/download-artifact@v4
        with:
          path: output
      - uses: actions/upload-artifact@v4
        with:
          name: measured-~TAG
          path: output/
          retention-days: 45
          if-no-files-found: error
      - name: Verify every planned measurement returned
        run: |
          find output -name '*.error.txt'
          test "$(find output -name '*.json.gz' | wc -l)" -eq ~TOTAL
"""
 out=out.replace('~TAG',plan).replace('~TOTAL',str(sum(c.values())))
 Path('work.yml').write_text(out)
if __name__=='__main__':build(sys.argv[1])
