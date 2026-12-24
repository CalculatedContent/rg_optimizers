from plan import *
for style in ('baseline','nca'):
    add('PPT','ppt-'+style,'qing-yao/ppt-final-160m-'+style+'-s208',r'stage2/snapshots/step-(\d+)/model\.safetensors',kind='folder',size=160,group='stage 2 controlled study')
add('Timaeus GPT-2','timaeus-log','timaeus/gpt-2-small-log-spacing',r'checkpoints/checkpoint-(\d+)/model\.safetensors',kind='folder',size=162,token='EleutherAI/pythia-14m')
add('SLIM-1','slim-1-base','lumasik/SLIM-1-base-chkp',r'checkpoint-(\d+)/model\.safetensors',kind='folder',size=185,bos=2,token='lumasik/SLIM-1-base')
for label in ('FineWeb-2B','FineWeb3-24B'):
    add('Beetle','beetle-'+label.lower(),'Beetle-'+label+'/beetle-monolingual-'+label.lower().removesuffix('-24b')+'-eng',r'step-(\d+)',size=194,context=512,bos=1,end=(7629 if label=='FineWeb-2B' else 91552,'main'),group='monolingual control')
add('zh-Pythia','zh-pythia-410m','hai-hu/zh-pythia-410m',r'step(\d+)',size=410,group='Chinese transfer')
add('BLOOM','bloom-560m','bigscience/bloom-560m-intermediate',r'global_step(\d+)',size=560,token='bigscience/bloom-560m',group='multilingual')
add('Polygl0t','pilea-600m','Polygl0t/Pilea-0.6B-Base',r'step-(\d+)(?:-end-of-stage-\d+)?',size=600,bos=0,group='multilingual')
add('Tucano','tucano2-600m','Polygl0t/Tucano2-0.6B-Base',r'step-(\d+)(?:-end-of-stage-\d+|-end-of-warmup)?',size=600,bos=1,group='Portuguese transfer')
add('Tucano','tucano-630m','TucanoBR/Tucano-630m',r'step(\d+)',size=630,bos=1,group='Portuguese transfer')
for name in ('LilTii','LilMoo'):
    add('Polygl0t',name.lower()+'-670m','Polygl0t/'+name+'-v0.2',r'stage[123]-step-(\d+)',size=670,bos=1,group='bilingual')
save('extended')
