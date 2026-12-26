"""Build test PPL versus direct alpha tables for the three fixed-context phases."""
import json
import math
from pathlib import Path

import pandas as pd
from campaign import EST, check_score
from inventory import check_inventory


def report(plan, root):
    groups = {'K': {'K'}, 'Q': {'Q'}, 'KQ': {'K', 'Q'},
              'projections': {'K', 'Q', 'V', 'O', 'up', 'down'}, 'all_native': None}
    output, signatures, errors = [], set(), []
    for index, row in enumerate(plan):
        folder = root / str(index)
        item = dict(tag=row['tag'], step=row['step'], tokens=row['tokens'], test_ppl=None)
        try:
            rec = json.loads((folder/'record.json').read_text())
            ck = rec['checkpoint']
            if any(ck[k] != v for k, v in row.items()):
                raise ValueError('Plan identity differs')
            if rec['preflight'] != 'passed':
                raise ValueError(' | '.join(rec['issues']) or 'preflight failed')
            for name in ('config', 'weights', 'tokenizer'):
                if ck[name+'_sha256'] != row[name+'_pin']:
                    raise ValueError(name+' hash mismatch')
            test = rec['scores']['test']
            check_score(test, row['context'])
            signatures.add((test['target_sha'], test['labels_sha'], ck['tokenizer_sha256']))
            item['test_ppl'] = test['ppl']
            data = pd.read_parquet(folder/'metrics.parquet')
            if check_inventory(ck, data) != 145 or len(data) != 290:
                raise ValueError('Expected 144 block projections and one tied vocabulary matrix')
            keys = {(i,r) for i in range(24) for r in groups['projections']} | {(-1,'token_embedding')}
            if set(zip(data.ww_block,data.ww_role)) != keys or set(data.ww_scope) != {'native'}:
                raise ValueError('Bad block/role layout')
            for estimator in EST:
                d = data.loc[data.ww_estimator == estimator]
                for name, roles in groups.items():
                    part = d if roles is None else d.loc[d.ww_role.isin(roles)]
                    valid = [(a,r) for a,r in zip(part.alpha, part.gram_effective_rank)
                             if pd.notna(a) and math.isfinite(a) and a > 1
                             and pd.notna(r) and math.isfinite(r) and r > 0]
                    key = estimator+'_'+name
                    item[key+'_n'] = len(valid)
                    item[key+'_expected'] = len(part)
                    item[key+'_flagged'] = int(part.ww_error.ne('').sum())
                    item[key+'_alpha'] = (math.fsum(a*r for a,r in valid) /
                                          math.fsum(r for a,r in valid)) if valid else None
                    item[key+'_arithmetic'] = math.fsum(a for a,r in valid)/len(valid) if valid else None
            item['issues'] = ' | '.join(rec['issues'])
        except Exception as e:
            item['issues'] = str(e)[:600]
            errors.append(row['tag'])
        output.append(item)
    frame = pd.DataFrame(output)
    frame.to_csv(root/'luciole_alpha_ppl.csv', index=False)
    if len(signatures) != 1 or errors:
        print('Incomplete Luciole comparison, inspect scores and missing rows:', errors,
              'distinct test signatures:', len(signatures))
        return
    print('Verified',len(frame),'Luciole steps on identical test targets.')
    print(frame[['tag','test_ppl','MLE_KQ_alpha','Slope-MP_KQ_alpha',
                 'MLE_projections_alpha','Slope-MP_projections_alpha']].to_string(index=False))
