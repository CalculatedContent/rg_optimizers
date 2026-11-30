"""Capture the exact input to the original single-layer WeightWatcher fit."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
import io

import numpy as np
import torch
import weightwatcher as ww


class CapturingWeightWatcher(ww.WeightWatcher):
    def fit_powerlaw(self, evals, *args, **kwargs):
        self.eigenvalues_used = np.array(evals, copy=True)
        return super().fit_powerlaw(evals, *args, **kwargs)


def extract_matrix(w):
    assert version('weightwatcher') == '0.7.7'
    assert w.ndim == 2 and w.device.type == 'cpu'
    model = torch.nn.Sequential(torch.nn.Linear(w.shape[1],w.shape[0],bias=False))
    with torch.no_grad():
        model[0].weight.copy_(w)
    with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
        watcher = CapturingWeightWatcher(model)
        table = watcher.analyze()
    fit, = table.to_dict(orient='records')
    assert fit['status'] == 'success'
    ev=watcher.eigenvalues_used
    assert len(ev)==fit['num_evals']==min(w.shape) and np.all(np.diff(ev)>=0)
    assert np.all(np.isfinite(ev)) and np.min(ev)>=0
    return ev,fit
