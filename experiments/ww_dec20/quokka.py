import requests,struct,json,re
b='https://huggingface.co/Maincode/Matilda-Quokka-1-40B/resolve/8271ff85d023e3b55ec1607200610ff8739aa233/'
py=requests.get(b+'modeling_quokka.py',timeout=30)
py.raise_for_status()
for i,s in enumerate(py.text.splitlines()):
 if re.search('Qwen|qkv|q_proj|query|chunk|gate|split\\(',s,re.I): print(i+1,s[:240])
idx=requests.get(b+'model.safetensors.index.json').json()['weight_map']
for key in ['model.layers.3.self_attn.q_proj.weight','model.layers.0.linear_attn.in_proj_qkv.weight','model.layers.95.self_attn.q_proj.weight']:
 with requests.get(b+idx[key]+'?download=true',headers={'Range':'bytes=0-196607'},stream=True,timeout=30) as r:
  data=r.raw.read(196608)
  n=struct.unpack('<Q',data[:8])[0]
  print(key,json.loads(data[8:n+8])[key])
