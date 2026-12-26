"""Build test PPL versus direct alpha tables for the three fixed-context phases."""
import json
import math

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
                    success = part.loc[part.status.eq('success')]
                    valid = [(a,r) for a,r in zip(success.alpha, success.gram_effective_rank)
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
    plot(frame, root/'luciole_alpha_ppl.svg')


def plot(frame, path):
    """Direct alpha on the x-axis. Share PPL scale and retain every scored point."""
    panels = [('K','Keys'), ('Q','Queries'), ('KQ','Keys and queries'),
              ('projections','All projections'), ('all_native','All unique matrices')]
    if len(frame) < 2:
        return
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="1680" viewBox="0 0 1220 1680">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" fill="#172c43">']
    def label(x, y, msg, size=15, anchor='start', bold=False):
        weight = 700 if bold else 400
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{msg}</text>')
    label(32,40,'Luciole-1B-Base  /  Training checkpoints',28,bold=True)
    label(32,68,'Gram effective-rank-weighted mean α  ·  WikiText-2 test perplexity  ·  16,384 targets per checkpoint',18)
    label(32,96,'Blue = initial training     Green = continued training     Orange = annealing     Hollow = incomplete α fits     Lines follow time')
    for idx, estimator in enumerate(EST):
        left = 115 + idx*590
        label(left+220,140,estimator,22,'middle',True)
        for j,(key,title) in enumerate(panels):
            top = 193+j*298
            label(left,top-14,title,18,bold=True)
            x = frame[estimator+'_'+key+'_alpha']
            y = frame.test_ppl
            if x.isna().all():
                label(left,top+90,'No valid fits')
                continue
            def limits(vals):
                pad = max(0.001,0.08*(vals.max()-vals.min()))
                return vals.min()-pad, vals.max()+pad
            a,b = limits(x)
            lo,hi = limits(y)
            for n in range(5):
                px,py = left+110*n, top+50*n
                out.append(f'<path d="M {left} {py} h 440" stroke="#d5dfe8"/>')
                label(left-9,py+5,f'{hi-(hi-lo)*n/4:.4g}',14,'end')
                label(px,top+223,f'{a+(b-a)*n/4:.4f}',14,'middle')
            label(left+220,top+247,'Weighted mean α',15,'middle')
            out.append(f'<text transform="translate({left-82} {top+100}) rotate(-90)" text-anchor="middle">Test PPL</text>')
            prev = None
            circles = []
            for k,row in frame.iterrows():
                if pd.isna(x[k]):
                    prev = None
                    continue
                px,py = left+440*(x[k]-a)/(b-a),top+200*(hi-y[k])/(hi-lo)
                if prev:
                    out.append(f'<path d="M {prev[0]} {prev[1]} L {px} {py}" stroke="#9ba9b7" fill="none"/>')
                prev = px,py
                color = {'1':'#1767ac','2':'#038371','3':'#b64d08'}[row.tag[5]]
                prefix = estimator+'_'+key
                n,expected = row[prefix+'_n'],row[prefix+'_expected']
                fill = color if n == expected else 'white'
                tip = f'{row.tag} · α {x[k]:.5f} · PPL {y[k]:.4f} · {n}/{expected} fits'
                circles.append(f'<circle cx="{px}" cy="{py}" r="5" stroke="{color}" stroke-width="2" fill="{fill}"><title>{tip}</title></circle>')
            out.extend(circles)
    out.append('</g></svg>')
    path.write_text(''.join(out))
