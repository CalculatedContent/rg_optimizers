"""Rebuild the complete benchmark report from archived fits without weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import fitz
import pandas as pd

from comparison import read_batch, aggregate, chart

BASE = Path(__file__).resolve().parent
BATCHES = [BASE / name for name in ('results','scale_results','hybrid_results')]


def make(output):
    output.mkdir(parents=True,exist_ok=True)
    a = pd.concat([read_batch(path) for path in BATCHES],ignore_index=True)
    if a.key.nunique()!=30 or a.duplicated(['key','matrix']).any():
        raise ValueError('Expected 30 distinct complete checkpoints')
    stem = output/'WeightWatcher_30_Checkpoints'
    summary = aggregate(a)
    summary.to_csv(stem.with_suffix('.csv'),index=False)
    chart(a,summary,stem)
    zoom = a.loc[a.key.str.startswith(('q3','q4','kimi'))]
    chart(zoom,aggregate(zoom),output/'Qwen_Kimi',show_new=False)
    with TemporaryDirectory() as d:
        layers = Path(d)/'layers.pdf'
        subprocess.run([sys.executable, str(BASE/'layers.py'),str(BATCHES[0]),str(BATCHES[1]),
                        str(layers),'--hybrid',str(BATCHES[2]),'--page-offset','2'],check=True)
        with fitz.open() as doc:
            toc = []
            for path, title in [(stem.with_suffix('.pdf'),'All 30 checkpoints'),
                                (output/'Qwen_Kimi.pdf','Qwen3, Qwen3.5, Qwen4 and Kimi Linear')]:
                with fitz.open(path) as head:
                    doc.insert_pdf(head)
                    toc.append([1,title,len(doc)])
            with fitz.open(layers) as detail:
                doc.insert_pdf(detail)
                toc.extend([lvl,t,p+2] for lvl,t,p in detail.get_toc())
            assert len(doc)==len(toc)==39
            doc.set_toc(toc)
            doc.set_metadata({'title':'WeightWatcher • 30 checkpoints', 'subject':'Power-law exponents by matrix and attention type'})
            doc.save(output/'Alpha_30_Checkpoints.pdf',garbage=4,deflate=True)
    print('Wrote',output)


if __name__ == '__main__':
    make(Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'figures')
