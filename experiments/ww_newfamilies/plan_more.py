from plan import *
add('BabyLM supplemental','instanton-27m','qyxu1994/instanton-baseline',r'chck_(\d+)M',size=27,bos=1,context=512,unit='million words',group='small corpus supplement')
add('TeenyTinyLlama','ttllama-160m','nicholasKluge/TeenyTinyLlama-160m',r'step-(\d+)',size=160,bos=1,group='Portuguese transfer')
add('TeenyTinyLlama','ttllama-460m','nicholasKluge/TeenyTinyLlama-460m',r'step(\d+)',size=460,bos=1,group='Portuguese transfer')
# Re-evaluate the two original Convergent releases with the HF5 rotary base.
for item in csv.DictReader(open('medium.csv')):
    if item['model'].startswith('convergent-'):
        item['step']=int(item['step']); rows.append(item)
for fn in ('phf-code.csv','phf-mle.csv','parallax.csv','drgpt2.csv','drmistral.csv'):
    for item in csv.DictReader(open(fn)):
        item['step']=int(item['step']); rows.append(item)
rows.sort(key=lambda r:(int(r['nominal_M']),r['model'],r['step']))
save('more')
