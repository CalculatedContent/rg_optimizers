# MuonH

MuonH applies FP32 Muon updates to selected projection matrices. It normalizes each update by its Frobenius norm, takes a step proportional to the matrix’s initial Frobenius radius, and rescales the result back to that radius. Adam updates the remaining parameters with betas (0.9, 0.99), epsilon 1e-8, and zero weight decay.

From the repository root, install with `pip install ./optimizers/muonh`. Move the model to one device before creating the optimizer.

```python
from muonh import MuonH

optimizer = MuonH(model, ["block.proj.weight"], lr=1e-3)
optimizer.zero_grad()
loss = loss_fn(model(inputs), targets)
loss.backward()
optimizer.step()
```

Use projection names from `model.named_parameters()`. You can also pass a dictionary of names and fixed reference radii. The Shakespeare run uses 16 block projections and a relative matrix rate of 0.0063 at the peak Adam learning rate of 0.001. The default `relative_lr_multiplier=6.3` preserves this ratio throughout a learning-rate schedule. Save and restore training state with the standard PyTorch optimizer methods `state_dict()` and `load_state_dict()`.

The Muon direction uses Nesterov momentum 0.95 and five Newton–Schulz iterations. The Shakespeare runner keeps its original model initialization, seed, and sampling stream. [Muon](https://github.com/KellerJordan/Muon) · [Hyperball algorithm](https://arxiv.org/abs/2606.16899)
