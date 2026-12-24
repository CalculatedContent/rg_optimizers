from plan import *
add('Anvaya','anvaya-1b','Vijayendra/Anvaya-1B',r'([\d.]+)([MB])(?:-final)?',unit='million tokens',size=1018,bos=128000,group='short FineWeb run')
steps=[1225,1829,2436,3031,4269,6042,7879,9090,10282,11445]
for r in rows:
    r['step']=dict(zip([160,240,320,400,560,800,1000,1200,1350,1500],steps))[r['step']]
    r['unit']='step'
add('TinyLlama','tinyllama-1100m','TinyLlama/tinyLlama-intermediate-checkpoints-after-1T-token',r'step-(\d+)k-token-\d+B',unit='thousand steps',size=1100,bos=1)
for style in ('baseline','monoweb','onlyparallel','onlycodeswitch'):
    add('MonoWeb','monoweb-en-de-'+style,'UCLNLP/monoweb',r'ckpt_exp_en_de_'+style+r'/iter_(\d+)/hf_model/model\.safetensors',kind='folder',size=1345,bos=1,group='bilingual')
add('Alder','alder-1600m','udgamlabs/alder-1.6b-checkpoints',r'pretrain/step_(\d+)/model\.safetensors',kind='folder',size=1600)
add('Copy first','copy-1670m','mainlp/copy-first-translate-later',r'step(\d+)',size=1670,bos=1,group='multilingual')
for item in csv.DictReader(open('dmas.csv')):
    item['step']=int(item['step']); rows.append(item)
add('FineWeb ablation','fineweb-edu-1820m','HuggingFaceFW/ablation-model-fineweb-edu',r'step-(\d+)-\d+BT',size=1820)
add('HPLT','hplt-nor-2000m','HPLT/hplt-3.0-nor_Latn-llama-2b-100bt',r'(\d+)(B)',unit='million tokens',size=2000,bos=1,group='Norwegian transfer')
add('HPLT','hplt-nld-2000m','HPLT/hplt2c_nld_checkpoints',r'checkpoint_(\d+)',size=2000,bos=1,group='Dutch transfer')
for fn in ('grad-4096.csv','puro-sma6.csv'):
    for item in csv.DictReader(open(fn)):
        item['step']=int(item['step']);rows.append(item)
save('large')
