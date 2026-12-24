from plan import *
add('SmolLM3 supplement','smollm3-3b','HuggingFaceTB/SmolLM3-3B-checkpoints',r'stage1-step-(\d+)',size=3000,bos=128000,group='SmolLM stage 1 supplement')
add('daVinci','davinci-stage1','SII-GAIR-NLP/davinci-llm-model',r'stage1-step(\d+)-token\d+B',size=3100,group='stage 1 pretraining')
add('Habsburg','habsburg-3970m','M2key1/HabsburgLLM',r'habsburg-step-(\d+)',size=3970,group='historical German transfer')
save('frontier')
