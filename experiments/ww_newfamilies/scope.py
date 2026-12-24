"""Annotate the series index with publisher-reported training context.

These notes describe the training run, not the number of validation targets.
Groups are a screening convenience and have no role in the estimators.
"""
import csv
notes={
'dodeca-32m':('duration unclear','Card states 40B but the displayed batch size times step count gives about 5B. Use step labels.'),
'dodeca-67m':('duration unclear','Card states 40B but the displayed batch size times step count gives about 5B. Use step labels.'),
'seedling-124m':('10B+','20B token tag'),
'gelu1l':('10B+','21.78B token file label. One block.'),
'open-sci-130m':('100B+','300B C4 training budget in release name'),
'nanochat-135m':('10B+','200 tokens per parameter at 135M. Pre-annealing checkpoints only.'),
'dolma-160m':('10B+','16B dose study, C10 only'),
'zh-qwen2-50k':('100B+','102.4B in the model card'),
'tucano-160m':('100B+','200B in the model card'),
'tucano-630m':('100B+','200B in the model card'),
'tucano2-600m':('100B+','About 400B in the model card'),
'map-neo-250m':('100B+','1002.65B last HF checkpoint folder'),
'beetle-fineweb3-24b':('10B+','24B monolingual control'),
'beetle-fineweb-2b':('short control','2B monolingual control'),
'pilea-600m':('100B+','998.2B in the model card'),
'lilmoo-670m':('100B+','165k steps. Approximately 10B per 5k steps.'),
'liltii-670m':('100B+','107.5k steps. Approximately 5B per 2.5k steps.'),
'convergent-adamw':('under 10B','9.6B final release tag'),
'convergent-muon':('under 10B','9.6B final release tag'),
'parallax-sdpa-600m':('duration unclear','Reported counts disagree. Compare by optimizer step.'),
'fineweb-repro':('reproduction','10B target'),
'anvaya-1b':('short control','1.485B reported'),
'tinyllama-1100m':('100B+','Post-1T trajectory through approximately 3T'),
'alder-1600m':('10B+','25.4B pretraining only'),
'copy-1670m':('10B+','200 intervals of about 185M tokens'),
'dmas':('10B+','Approximately 20B FineWeb-Edu'),
'fineweb-edu-1820m':('100B+','350B in the model card'),
'hplt-nor-2000m':('100B+','100B run. Latest selected release is labeled 90B.'),
'grad-4096':('10B+','Approximately 11B. Stable schedule only, cooldown forks excluded.'),
'puro-sma6':('late snapshots','Six closely spaced raw late snapshots, not a full trajectory.'),
'smollm3-3b':('supplement','SmolLM extension. Stage 1 only, 94.4B per 40k steps.'),
'davinci-stage1':('100B+','Stage 1 only. Last release tag 6091B.'),
'habsburg-3970m':('100B+','About 114B over five passes of a 22.9B corpus. Repeated data.'),
}
rows=list(csv.DictReader(open('series.csv')))
for r in rows:
    m=r['model']
    if m.startswith('monoweb-'):n=('100B+','About 143B. English-German matched study.')
    elif m.startswith(('blm-','instanton-')):n=('supplement','Repeated-data BabyLM experiment')
    elif m.startswith(('drgpt','drmistral')):n=('reproduction','Training budget is a target. Use measured step labels.')
    elif m.startswith(('phf-','mission-','ag-news','stepcredit')):n=('short control',r['group'])
    elif m.startswith('ttllama-'):n=('under 10B','Published learning curve through 9.8B')
    elif m.startswith('ppt-'):n=('stage only','Stage 2 only. Same seed for both recipes.')
    else:n=notes.get(m,('not binned','Use the reported step unit.'))
    r['training_context']=n[0];r['note']=n[1]
with open('series.csv','w') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
for filt in [('100B+',),('100B+','10B+'),('reproduction','short control','supplement','under 10B','stage only','late snapshots','duration unclear','not binned')]:
    g=[r for r in rows if r['training_context'] in filt]
    print(filt[0],len(g),len(set(r['family'] for r in g)),sum(int(r['selected']) for r in g))
