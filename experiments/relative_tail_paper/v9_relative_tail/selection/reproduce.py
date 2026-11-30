"""Check the frozen layer-weight choice using the nine archived validation curves."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from rules import RULES


ROOT = Path(__file__).resolve().parent


def main():
    archived = pd.read_csv(ROOT / 'archive_means.csv')
    frozen = json.loads((ROOT / 'frozen_choice.json').read_text())
    assert {rule: list(exponents) for rule, exponents in RULES.items()} == frozen['candidates']
    records = []
    for (dataset, optimizer), group in archived.groupby(['dataset', 'optimizer']):
        minimum = group.val_loss.min()
        winners = group[np.isclose(group.val_loss, minimum, atol=1e-11, rtol=0)]
        for rule in RULES:
            records.append({'dataset': dataset, 'optimizer': optimizer, 'rule': rule,
                            'min_validation_loss': minimum, 'ties': len(winners),
                            'optimum_mean_alpha': winners[rule].mean(),
                            'mean_absolute_distance_from_two': (winners[rule] - 2).abs().mean()})
    cells = pd.DataFrame(records)
    assert len(cells) == 9 * len(RULES)
    cells.to_csv(ROOT / 'validation_optima.csv', index=False, float_format='%.12g')
    scores = cells.groupby('rule').mean_absolute_distance_from_two.mean().sort_values()
    np.testing.assert_allclose(scores, [frozen['validation_errors'][r] for r in scores.index], atol=1e-12, rtol=0)
    assert scores.index[0] == frozen['rule']
    print(f"Verified the frozen choice ({scores.index[0]}) in nine validation cells.")


if __name__ == '__main__':
    main()
