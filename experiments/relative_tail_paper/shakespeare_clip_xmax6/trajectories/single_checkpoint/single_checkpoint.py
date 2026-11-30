"""Compare raw and strict-six power-law fits within one checkpoint."""
import argparse
from collections.abc import Mapping
from contextlib import redirect_stdout
import csv
from pathlib import Path
import sys

import numpy as np

# Some CPU-only WeightWatcher installations print their SVD backend during import.
with redirect_stdout(sys.stderr):
    from adapter import eigenvalues_from_matrix, fit_spectrum
    from weightwatcher.constants import EVALS_THRESH
    from weightwatcher.WW_powerlaw import WWFit


FIELDS = ('layer', 'aliases', 'triage', 'N', 'raw_alpha', 'raw_D', 'raw_k',
          'raw_k_over_N', 'raw_xmin', 'strict_alpha', 'strict_D', 'strict_k',
          'strict_k_over_N', 'strict_xmin', 'n_removed', 'tail_growth',
          'alpha_full_at_alt_xmin', 'D_full_at_alt_xmin', 'k_full_at_alt_xmin',
          'D_gap', 'min_tail_growth', 'max_D_gap', 'error')


def measure(spectrum, min_tail_growth=3.0, max_d_gap=0.01):
    """Compare a lower-cutoff candidate on the same complete, untrimmed spectrum."""
    values = np.asarray(spectrum)
    if values.ndim != 1 or np.iscomplexobj(values) or not np.issubdtype(values.dtype, np.number):
        raise ValueError('Expected a one-dimensional real eigenvalue array')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Eigenvalues must be finite and nonnegative')
    eligible = np.sort(values[values > EVALS_THRESH].astype(np.float64))
    if len(eligible) < 2 or eligible[0] == eligible[-1]:
        raise ValueError('Fitting requires at least two distinct eligible eigenvalues')
    with redirect_stdout(sys.stderr):
        raw, _, strict = fit_spectrum(values)
        full = WWFit(eligible)
    # Fitting a newly truncated array can change WWFit's small-N convention.
    # Use its actual array of candidates for the original, intact spectrum.
    idx = int(np.searchsorted(full.xmins, strict['xmin'], side='left'))
    if idx >= len(full.xmins) or full.xmins[idx] != strict['xmin']:
        raise ValueError('The strict lower cutoff is absent from the intact candidate grid')
    k_full = len(eligible) - idx
    if k_full != strict['k_retained'] + strict['actual_removed']:
        raise ValueError('Intact support differs from retained plus removed values')
    alpha_full, d_full = float(full.alphas[idx]), float(full.Ds[idx])
    if not np.isfinite([alpha_full, d_full]).all() or alpha_full <= 1:
        raise ValueError('WWFit did not estimate an intact fit at the alternative cutoff')
    n = raw['N']
    growth = strict['k_retained'] / raw['k_retained']
    gap = d_full - raw['D']
    if not strict['actual_removed']:
        label = 'keep_raw'
    elif growth >= min_tail_growth and d_full <= raw['D'] + max_d_gap:
        label = 'compare_both'
    else:
        label = 'sensitive_keep_raw'
    return dict(triage=label, N=n, raw_alpha=raw['alpha'], raw_D=raw['D'],
                raw_k=raw['k_retained'], raw_k_over_N=raw['k_retained']/n,
                raw_xmin=raw['xmin'], strict_alpha=strict['alpha'], strict_D=strict['D'],
                strict_k=strict['k_retained'], strict_k_over_N=strict['k_retained']/n,
                strict_xmin=strict['xmin'], n_removed=strict['actual_removed'],
                tail_growth=growth, alpha_full_at_alt_xmin=alpha_full,
                D_full_at_alt_xmin=d_full, k_full_at_alt_xmin=k_full, D_gap=gap,
                min_tail_growth=min_tail_growth, max_D_gap=max_d_gap, error='')


def torch_layers(path):
    import torch
    obj = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(obj, Mapping):
        raise ValueError('Expected a named tensor state dict')
    for key in ('state_dict', 'model_state_dict', 'model'):
        if isinstance(obj.get(key), Mapping):
            obj = obj[key]
            break
    matrices = {k: v for k, v in obj.items() if isinstance(k, str) and isinstance(v, torch.Tensor)
                and v.ndim == 2 and v.is_floating_point() and v.layout == torch.strided}
    if not matrices:
        raise ValueError('No two-dimensional floating-point weights found')
    tied = {}
    canonical = {}
    # Preserve the known embedding name even if a serializer listed lm_head first.
    for name in sorted(matrices, key=lambda k: k.endswith('lm_head.weight')):
        w = matrices[name]
        root = name.removesuffix('lm_head.weight') + 'transformer.wte.weight'
        if name.endswith('lm_head.weight') and root in matrices and torch.equal(w, matrices[root]):
            tied[name] = tied[root]
            continue
        key = (w.untyped_storage().data_ptr(), w.storage_offset(), w.shape, w.stride(), w.dtype)
        tied[name] = canonical.setdefault(key, name)
    for name, w in matrices.items():
        if tied[name] == name:
            aliases = [k for k in matrices if k != name and tied[k] == name]
            yield name, aliases, w.detach().float().numpy(), True


def layers(path):
    suffix = path.suffix.lower()
    if suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            if len(set(data.files)) != len(data.files):
                raise ValueError('NPZ contains duplicate matrix names')
            for name in data.files:
                yield name, [], data[name], False
    elif suffix == '.npy':
        value = np.load(path, allow_pickle=False)
        yield path.stem, [], value, value.ndim == 2
    elif suffix in ('.pt', '.pth'):
        yield from torch_layers(path)
    else:
        raise ValueError('Input must be a .npz spectrum archive, .npy array or .pt/.pth tensor state dict')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--layer', action='append', default=[], help='Matrix name, repeat to select several')
    parser.add_argument('--output', type=Path, help='CSV output (default: stdout)')
    parser.add_argument('--max-d-gap', type=float, default=.01, help='Maximum absolute increase in intact KS (default: .01)')
    parser.add_argument('--min-tail-growth', type=float, default=3., help='Minimum strict/raw retained count ratio (default: 3)')
    args = parser.parse_args()
    if not np.isfinite([args.max_d_gap, args.min_tail_growth]).all() or args.max_d_gap < 0 or args.min_tail_growth <= 0:
        parser.error('--max-d-gap must be finite and nonnegative; --min-tail-growth must be finite and positive')
    if args.output and args.input.resolve() == args.output.resolve():
        parser.error('Choose an output path different from the input checkpoint')
    requested = set(args.layer)
    seen, rows = set(), []
    try:
        for name, aliases, value, matrix in layers(args.input):
            names = {name, *aliases}
            if requested and not requested.intersection(names):
                continue
            seen.update(names)
            try:
                if matrix and not np.isfinite(value).all():
                    raise ValueError('Non-finite matrix entries')
                spectrum = eigenvalues_from_matrix(value) if matrix else value
                row = measure(spectrum, args.min_tail_growth, args.max_d_gap)
            except (ValueError, IndexError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
                row = dict(triage='fit_unavailable', error=str(exc))
            rows.append(dict(layer=name, aliases='|'.join(aliases), **row))
        if requested - seen:
            raise ValueError('Unknown matrix name(s): ' + ', '.join(sorted(requested - seen)))
        if not rows:
            raise ValueError('Input contains no selected matrix')
    except Exception as exc:
        parser.exit(2, f'Cannot read {args.input}: {exc}\n')
    target = args.output.open('w', newline='') if args.output else sys.stdout
    try:
        writer = csv.DictWriter(target, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            target.close()
    return int(any(r['triage'] == 'fit_unavailable' for r in rows))


if __name__ == '__main__':
    sys.exit(main())
