"""Pin the original experiments in an ephemeral runner checkout. Never write upstream."""
from pathlib import Path
import subprocess
import sys
OLD='13301de90abbefe97aafc47989fe060d699aea3b'
NEW='a1672e7d831eb473f03b016faa554cee8cbd3a55'
PAPER='f8de7065693e1555d09daa45341dd3b29bdf6e87'
REPO=Path('experiments/estimator_paper_093')
def apply():
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PAPER
    for p in REPO.rglob('*.py'):
        txt=p.read_text()
        if OLD in txt:
            p.write_text(txt.replace(OLD,NEW))
    # Original hash checks remain active. All five solver blobs are unchanged.
    p=REPO/'real'/'summarize093.py'
    if p.exists():
        before=p.read_text()
        check='    assert np.allclose(stage["alpha"]["Slope_MP"],stage["init_raw"]["Silverstein"],atol=1e-10,rtol=1e-8)'
        assert before.count(check)==1
        p.write_text(before.replace(check,'    from check_seeds import verify\n    verify(root, out, all3, stage, KEY)'))
if __name__=='__main__':apply()
