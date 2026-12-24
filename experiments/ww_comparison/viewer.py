"""Build a standalone offline K/Q explorer using two long CSV files.

Usage: python viewer.py [directory containing points.csv.gz and by_layer.csv.gz]
Only the Python standard library is required. Binary64 arrays keep unrounded
alpha values for Spearman ranks, including ties, without a large JSON payload.
"""
import base64
import csv
import gzip
import json
import math
from pathlib import Path
import struct
import sys


def pack(vals):
    return base64.b64encode(struct.pack('<%sd' % len(vals), *vals)).decode()


def read(directory):
    runs = {}
    for raw, filename in enumerate(['points.csv.gz', 'by_layer.csv.gz']):
        with gzip.open(directory / filename, 'rt', encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                step = int(float(row['step']))
                if step <= 0:
                    continue
                name = row['run']
                family = row['family']
                if name not in runs:
                    runs[name] = dict(name=name, family=family, ppl={}, means={}, layers={})
                run = runs[name]
                assert run['family'] == family
                p = float(row['ppl'])
                old_p = run['ppl'].setdefault(step, p)
                assert 0 < p < math.inf and math.isclose(old_p, p)
                slot = ['K','Q','KQ'].index(row['role'])*2 + ['mle','slope_mp'].index(row['estimator'])
                if raw:
                    key = int(float(row['block']))
                    groups = run['layers'].setdefault(key, [{}, {}, {}, {}])
                    valid = row['valid'].lower() in ('true', '1', '1.0', 'yes')
                    n = total = 0
                else:
                    key = row['method']
                    groups = run['means'].setdefault(key, [{}, {}, {}, {}, {}, {}])
                    valid = True
                    n = int(float(row['n'] or 0))
                    total = int(float(row['total'] or 0))
                a = float(row['alpha'] or 'nan') if valid else math.nan
                assert step not in groups[slot], (name, step, key, slot)
                groups[slot][step] = (a if math.isfinite(a) else math.nan, n, total)

    def compact(values):
        return values[0] if all(v == values[0] for v in values) else values

    if (directory/'long_checkpoint.csv').is_file():
        with open(directory/'long_checkpoint.csv') as stream:
            for v in csv.DictReader(stream):
                if v['model'] in runs:
                    runs[v['model']]['bos']=int(v['bos'])
    for run in runs.values():
        steps = sorted(run['ppl'])
        run['steps'] = steps
        run['ppl'] = [run['ppl'][s] for s in steps]
        for kind in ('means','layers'):
            for key, groups in run[kind].items():
                for i, g in enumerate(groups):
                    a, n, total = zip(*(g.get(s, (math.nan, 0, 0)) for s in steps))
                    groups[i] = [pack(a)]
                    if kind == 'means':
                        groups[i].extend([compact(n), compact(total)])
        assert run['means'] and run['layers'], run['name']
    assert runs, 'No post-initialization checkpoints'
    return list(runs.values())


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Keys &amp; queries · Alpha explorer</title>
<style>
*{box-sizing:border-box}
:root{--ink:#142f41;--muted:#516778;--paper:#f4f6f6;--line:#d7e0e4;--mle:#005b98;--mp:#bd4a1d;--pos:#007362;--neg:#98365d;--grid:#e3eaec}
body{margin:0;font:14px/1.48 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}
main{max-width:1510px;margin:auto;padding:30px clamp(12px,3vw,52px) 40px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,3vw,38px);font-weight:680;letter-spacing:-.045em;line-height:1.2;margin:6px 0}
h2{font-size:18px;letter-spacing:-.02em}h3{font-size:15px}
.eyebrow,label{font-size:11px;font-weight:680;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.eyebrow{color:var(--pos);letter-spacing:.13em}
header{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:20px}
.sub,.legend,footer{color:var(--muted);font-size:13px}
.controls,.chart,.matrix,details{border:1px solid var(--line);background:white;border-radius:13px;padding:16px}
.controls{display:grid;grid-template-columns:1fr 1.85fr 1.5fr 1fr;gap:14px;align-items:end}
label{display:block;min-width:0}
select,button{font:inherit;font-size:14px;color:var(--ink);font-weight:550;letter-spacing:0;cursor:pointer;border:1px solid #bdcdd5;border-radius:7px;background:white;min-height:40px;padding:6px 9px;text-transform:none}
select{display:block;width:100%;margin-top:5px;overflow:hidden;text-overflow:ellipsis}
button:hover,select:hover{background:#f1f8fb}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #1587bb;outline-offset:2px}
button:disabled{opacity:.5;cursor:auto}.wide{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 16px}
.bar{margin:19px 1px 10px}.legend{display:flex;align-items:center;gap:15px;flex-wrap:wrap;font-weight:600}
.c0{color:var(--mle)}.c1{color:var(--mp)}.sym{display:inline-block;width:9px;height:9px;margin-right:5px;border-radius:50%;background:currentColor}
.c1 .sym{border-radius:1px;transform:rotate(45deg);width:8px;height:8px}
.zoom{display:flex;align-items:center;font-size:13px;letter-spacing:0;text-transform:none;gap:4px;cursor:pointer}.zoom input{accent-color:var(--pos)}.near{border-top:1px solid var(--grid);margin-top:4px;padding-top:8px;display:flex;justify-content:space-between;gap:5px;flex-wrap:wrap;font-size:12px;font-weight:600}.ref{display:inline-block;width:20px;border-top:2px dashed #465b60;vertical-align:middle;margin-right:5px}
#plots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px}
#plots.pair{grid-template-columns:repeat(2,minmax(0,1fr))}
.chart{min-width:0;padding:14px 13px}
.chart svg{display:block;width:100%;overflow:visible;touch-action:pan-y}
.chart svg text{font-size:11px;fill:#516778}
.chart h2 span{font-weight:500;font-size:12px;letter-spacing:0;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}
th,td{text-align:right;padding:4px 1px}
th:first-child,td:first-child{text-align:left}
th{font-weight:560;color:var(--muted);font-size:12px}
thead{border-bottom:1px solid var(--line)}td:first-child{font-weight:600}
.text{margin:12px 2px 20px;color:#415965;font-size:13px;max-width:1040px}
.pos{color:var(--pos)}.neg{color:var(--neg)}.chart .sub{font-size:12px}
.matrix{margin-top:14px}.matrix p{margin:5px 0 9px}
#layerMap,#averageMap{overflow-x:auto;padding:3px 0 7px}
#averageMap table{max-width:920px;border-collapse:separate;border-spacing:3px}
#averageMap td{min-width:70px;padding:5px 8px;border-radius:5px}
#averageMap th:first-child{position:sticky;left:0;background:white}
#averageMap button{text-align:left;font-size:13px;min-height:30px;width:100%;padding:3px 6px}
#averageMap .current{outline:2px solid var(--ink);outline-offset:-2px}
#formula{font-size:13px;margin-top:4px;color:#31546b}.alert{font-size:12px;margin-top:6px;color:#8a3c13}
#layerMap table{border-collapse:separate;border-spacing:3px;table-layout:fixed;min-width:max-content}
#layerMap th,#layerMap td{text-align:center;padding:0}
#layerMap th:first-child{position:sticky;left:0;text-align:left;width:110px;background:white;z-index:1}
#layerMap button{border:0;min-height:31px;min-width:33px;width:100%;font-size:12px;border-radius:4px;padding:3px 4px;font-variant-numeric:tabular-nums}
#layerMap button:hover,#layerMap .current{outline:2px solid var(--ink);outline-offset:-2px}
#layerMap .current{font-weight:750}
.keystrip{gap:9px;display:flex;align-items:center;font-size:12px}
.strip{display:inline-block;background:linear-gradient(90deg,#98365d,#f5f7f8,#007362);height:10px;width:100px;border-radius:4px}
#tip{position:fixed;z-index:5;pointer-events:none;padding:11px 14px;border:1px solid var(--line);box-shadow:0 4px 18px #153f561f;background:white;border-radius:10px;font-size:13px;max-width:290px}
#tip[hidden]{display:none}
#tip b{font-weight:660}#tip .sub{font-size:12px}
summary{cursor:pointer;font-size:14px;font-weight:620}details{margin-top:14px}details p{margin-top:8px;font-size:13px;max-width:1020px}
footer{margin:15px 2px 0}
@media(max-width:1050px){#plots,#plots.pair{grid-template-columns:repeat(2,minmax(0,1fr))}.controls{grid-template-columns:1fr 1.5fr}}
@media(max-width:710px){#plots,#plots.pair{grid-template-columns:1fr}.controls{gap:9px;grid-template-columns:1fr 1fr}.controls label:nth-child(2),.controls label:nth-child(3){grid-column:1/-1}.controls label:last-child{grid-row:1;grid-column:2}main{padding-top:18px}.chart{padding:13px 10px}table{font-size:12px}th{font-size:11px}.legend{gap:11px}.matrix{padding:12px}}
</style>
</head>
<body>
<main>
<header><div>
<div class="eyebrow">WeightWatcher &nbsp; / &nbsp; Attention</div>
<h1>Do keys and queries approach α = 2?</h1>
<p id="summary" class="sub"></p>
</div></header>
<div class="controls">
<label>Family<select id="family"></select></label>
<label>Model / run<select id="run"></select></label>
<label>Average or block<select id="series"></select></label>
<label>Horizontal axis<select id="axis"><option value="ppl">Perplexity · log</option><option value="step">Training step</option></select></label>
</div>
<div class="bar wide">
<div><h2 id="heading"></h2><p id="info" class="sub"></p><p id="formula"></p></div>
<div class="legend"><span class="c0"><i class="sym"></i>MLE</span><span class="c1"><i class="sym"></i>Slope-MP</span><span><i class="ref"></i>α = 2</span><label class="zoom"><input type="checkbox" id="zoom">Zoom to 1.5–2.5</label></div>
</div>
<div id="plots"></div>
<p class="text"><b>Spearman ρ uses perplexity on both axis settings.</b> A positive ρ for α means lower α at better perplexity. A <b class="pos">positive ρ for |α − 2|</b> means closer to 2 at better perplexity. A <b class="neg">negative ρ for |α − 2|</b> means farther away. The last column shows the median distance across valid checkpoints.</p>
<section class="matrix">
<div class="wide"><h2>Which blocks get closer?</h2>
<div class="keystrip"><b class="neg">−1 &nbsp; Farther</b><i class="strip"></i><b class="pos">Closer &nbsp; +1</b></div></div>
<p class="sub">Spearman ρ between |α − 2| and perplexity for each block. Select any cell to see that block above. Block numbers start at 0.</p>
<div id="layerMap"></div>
<div class="wide"><span class="sub" id="layerNote"></span><button id="restore">Return to averages</button></div>
</section>
<details><summary>Compare all averages in this run</summary>
<div class="wide"><p>Choose an average to plot its values above. Each cell shows Spearman ρ with perplexity.</p><label>Statistic<select id="metric"><option value="distance">Distance |α − 2|</option><option value="alpha">Raw α</option></select></label></div>
<div id="averageMap"></div></details>
<details><summary>How to read these measurements</summary>
<p>Each point represents a checkpoint after initialization. Hover over or tap a point for the step, perplexity, fitted α and distance. The horizontal perplexity scale is logarithmic, with better scores on the left. Switch to training step to read checkpoints in time order.</p>
<p>The shaded band spans 1.8 to 2.2. Percentages show the share of usable checkpoints within that band. Zooming only changes the plotted range. The statistics still use all usable checkpoints.</p>
<p>Keys and queries have separate fits. For an average, the K + Q panel applies the chosen method to the pooled matrices. Its distance is measured <b>after</b> combining α values. Values on opposite sides of 2 can cancel, so inspect the blocks too. Effective rank uses exp(H), where H is spectral entropy.</p>
<p>In weight formulas, k counts fitted tail eigenvalues. M and N are the smaller and larger matrix dimensions. D is the Kolmogorov–Smirnov fit distance and r is effective rank. Weighted averages normalize over valid fits. Confidence here is a weighting heuristic.</p>
<p>n counts checkpoints with a usable estimate. Rank correlations use ties at their average rank. A dash means fewer than three paired points for an average or five for a block, no variation for a correlation, or no available value. A large correlation can reflect a small change in α. Check the actual distances and the number of observations.</p>
<p>BOS marks use of a beginning-of-sequence token. Each curve uses its own valid checkpoints. The report also compares individual layers on shared valid checkpoints. Compare checkpoints within a run. Evaluation data and tokenization may differ across runs. These descriptive correlations share a training trajectory and do not establish causation.</p>
</details>
<footer>Self-contained data and charts · No network connection required</footer>
</main>
<div id="tip" hidden></div>
<script>
'use strict';
const runs = __DATA__;
const $=s=>document.getElementById(s), F=$('family'), R=$('run'), S=$('series'), X=$('axis');
const means='m:', block='b:', labels=['Keys','Queries','Keys + queries'], est=['MLE','Slope-MP'];
const rules={
  'Tail k/N':'Weight k/N', 'Confidence + tail':'Weight (k/M) / (D + 0.02)', 'Inverse KS':'Weight 1/D', 'Effective rank':'Weight r = exp(H)', 'ERWAM':'Fixed Shakespeare weights, interpolated in descending effective-rank order',
  'Arithmetic':'Equal weights', 'Tail k/M':'Weight k/M', 'Root tail':'Weight √(k/N)', 'Regularized KS':'Weight 1 / (D + 0.02)', 'Confidence x k/N':'Weight (k/N) / (D + 0.02)',
  'Confidence x sqrt k':'Weight √k / (D + 0.02)', 'Precision proxy':'Weight k / (α − 1)²', 'Relative rank':'Weight r/M', 'Root rank':'Weight √r', 'Confidence x rank':'Weight r / (D + 0.02)',
  'RG geometric':'Geometric mean of α', 'Shifted geometric':'1 + geometric mean of (α − 1)', 'Harmonic':'Harmonic mean of α', 'Shifted harmonic':'1 + harmonic mean of (α − 1)', 'Tail geometric':'Geometric mean of α with weight k/N'
};
let r, last=means+'Tail k/N', cache=new Map(), heat=[];
const num=x=>x.toLocaleString('en-US',{maximumFractionDigits:3});
const fmt=(x,k=3)=>Number.isFinite(x)?x.toFixed(k):'—';
const signed=(x,k=2)=>!Number.isFinite(x)?'—':(Math.abs(x)<0.5*10**(-k)?Number(0).toFixed(k):(x<0?'−':'+')+Math.abs(x).toFixed(k));
const read=(v,i)=>Array.isArray(v)?v[i]:v;
const natural=(a,b)=>a.localeCompare(b,'en',{numeric:true,sensitivity:'base'});
function opt(parent,name,value){parent.appendChild(new Option(name,value))}
function data(key) {
  if(cache.has(key))return cache.get(key);
  const raw=key.startsWith(block), groups=(raw?r.layers:r.means)[key.slice(2)];
  const out=groups.map(([encoded,n,total])=>{
    const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
    const dv=new DataView(bytes.buffer), p=[], a=[], points=[];
    r.steps.forEach((s,i)=>{
      const y=dv.getFloat64(8*i,true);
      if(!Number.isFinite(y))return;
      a.push(y);p.push(r.ppl[i]);
      points.push({step:s,p:r.ppl[i],y,n:read(n,i),total:read(total,i),i});
    });
    const d=a.map(x=>Math.abs(x-2)), rp=rank(p);
    const ok=points.length>=(raw?5:3);
    return {points,flat:ok&&Math.max(...a)-Math.min(...a)<1e-6,alpha:ok?cor(rp,rank(a)):NaN,distance:ok?cor(rp,rank(d)):NaN,median:median(d),near:d.filter(x=>x<=.2).length/d.length};
  });
  cache.set(key,out);return out;
}
function rank(x){
  const order=x.map((v,i)=>i).sort((a,b)=>x[a]-x[b]), out=[];
  for(let i=0;i<x.length;){
    let j=i+1;
    while(j<x.length&&x[order[j]]===x[order[i]])j++;
    for(let k=i;k<j;k++)out[order[k]]=(i+j-x.length)/2;
    i=j;
  }
  return out;
}
function cor(x,y){
  if(x.length<3)return NaN;
  let xx=0,yy=0,xy=0;
  x.forEach((v,i)=>{xx+=v*v;yy+=y[i]*y[i];xy+=v*y[i]});
  return xx*yy===0?NaN:xy/Math.sqrt(xx*yy);
}
function median(values){
  if(!values.length)return NaN;
  const a=[...values].sort((x,y)=>x-y), mid=a.length>>1;
  return a.length%2?a[mid]:(a[mid-1]+a[mid])/2;
}
function selectFamily(){
  const old=R.value;
  R.replaceChildren();
  runs.filter(x=>x.family===F.value).map(x=>x.name).sort(natural).forEach(name=>opt(R,name,name));
  if([...R.options].some(o=>o.value===old))R.value=old;
  selectRun();
}
function selectRun(){
  const prior=S.value||last;
  r=runs.find(t=>t.name===R.value);cache.clear();
  S.replaceChildren();
  for(const [key,title,list] of [[means,'Averages',Object.keys(r.means)],[block,'Individual blocks',Object.keys(r.layers)]]){
    const group=document.createElement('optgroup');group.label=title;
    list.forEach(name=>opt(group,key===means?name:'Block '+name,key+name));
    S.appendChild(group);
  }
  const options=[...S.options].map(o=>o.value);
  if(!options.includes(last))last=options[0];
  S.value=options.includes(prior)?prior:last;
  setMatrix();setAverages();draw();
}
function paint(b,x){
  const t=Number.isFinite(x)?Math.min(1,Math.abs(x)):0;
  const rgb=(x>0?[0,115,98]:[152,54,93]).map((v,i)=>Math.round(v*t+[245,247,248][i]*(1-t)));
  b.style.backgroundColor='rgb('+rgb.join(',')+')';b.style.color=t>.62?'white':'#122b38';
}
function setAverages(){
  const table=document.createElement('table'), top=table.insertRow();
  for(const title of ['Method','K · MLE','K · Slope-MP','Q · MLE','Q · Slope-MP','K+Q · MLE','K+Q · Slope-MP']){
    const th=document.createElement('th');th.textContent=title;top.append(th);
  }
  heat=heat.filter(([b,key])=>key.startsWith(block));
  for(const name of Object.keys(r.means)){
    const key=means+name, tr=table.insertRow(),th=document.createElement('th'),b=document.createElement('button');
    b.textContent=name;b.title=rules[name]||name;
    b.onclick=()=>{S.value=key;draw();$('heading').scrollIntoView({block:'start'})};
    heat.push([b,key]);th.append(b);tr.append(th);
    for(const q of data(key)){
      const cell=tr.insertCell(),v=q[$('metric').value];
      cell.textContent=signed(v,3);cell.title='n = '+q.points.length;
      paint(cell,v);
    }
  }
  $('averageMap').replaceChildren(table);
}
$('metric').onchange=()=>{setAverages();draw()};
function setMatrix(){
  const map=$('layerMap'), keys=Object.keys(r.layers), rows=['K · MLE','K · Slope-MP','Q · MLE','Q · Slope-MP'];
  const table=document.createElement('table');
  table.style.minWidth=(123+keys.length*48)+'px';
  heat=[];
  for(let i=-1;i<4;i++){
    const tr=table.insertRow(), th=document.createElement('th');th.scope='row';
    th.textContent=i<0?'Block':rows[i];tr.append(th);
    keys.forEach(k=>{
      const cell=tr.insertCell(), b=document.createElement('button');
      const d=block+k, q=data(d)[Math.max(i,0)], x=q.distance;
      b.textContent=i<0?k:signed(x,2).replace(/^([+−])0\./,'$1.');
      b.title='Block '+k+(i<0?'':' · '+rows[i]+' · ρ '+signed(x,4)+' · n = '+q.points.length);
      b.setAttribute('aria-label',b.title);
      if(i>=0){
        paint(b,x);
      }
      b.onclick=()=>{S.value=d;draw();$('heading').scrollIntoView({block:'start'})};
      cell.appendChild(b);heat.push([b,d]);
    });
  }
  map.replaceChildren(table);
  $('layerNote').textContent=keys.length+' blocks · Each row uses the individual fits, independent of the average.';
}
function nice(lo,hi,count){
  const d=(hi-lo)/count, q=10**Math.floor(Math.log10(d));
  const step=[1,2,2.5,5,10].find(t=>t*q>=d)*q, ticks=[];
  for(let k=Math.ceil(lo/step);k<=Math.floor(hi/step)&&ticks.length<16;k++)ticks.push(k*step);
  return ticks;
}
function scoreRows(pair){
  return pair.map((q,i)=>'<tr><td class="c'+i+'"><i class="sym"></i>'+est[i]+'</td><td>'+q.points.length+'</td><td>'+signed(q.alpha)+'</td><td class="'+(q.distance>0?'pos':q.distance<0?'neg':'')+'">'+signed(q.distance)+'</td><td>'+fmt(q.median)+'</td></tr>').join('');
}
function plot(node,pair,role){
  const log=X.value==='ppl', W=Math.max(node.clientWidth,250), H=246, L=47,B=44,T=12, w=W-L-14, h=H-B-T;
  const xs=log?r.ppl:r.steps, values=xs.map(x=>log?Math.log10(x):x);
  const min=Math.min(...values),max=Math.max(...values), pad=(max-min||1)*.04;
  const x=v=>L+w*(v-min+pad)/(max-min+2*pad);
  const a=[2,...pair.flatMap(q=>q.points.map(pt=>pt.y))];
  let lo=Math.min(...a),hi=Math.max(...a),margin=Math.max((hi-lo)*.08,.045);lo-=margin;hi+=margin;
  const zoom=$('zoom').checked;
  if(zoom){lo=1.5;hi=2.5}
  const y=v=>T+h*(hi-v)/(hi-lo);
  let svg='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+labels[role]+' alpha against '+(log?'perplexity':'step')+'">';
  const text=(x,y,label,anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+label+'</text>';
  const line=(x1,y1,x2,y2,style='stroke="var(--grid)"')=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" '+style+'/>';
  const band1=Math.max(lo,1.8),band2=Math.min(hi,2.2);
  svg+='<rect x="'+L+'" width="'+w+'" y="'+y(band2)+'" height="'+(y(band1)-y(band2))+'" fill="#e5f3ef"/>';
  nice(lo,hi,5).forEach(t=>{if(Math.abs(y(t)-y(2))>14)svg+=line(L,y(t),L+w,y(t))+text(L-7,y(t)+4,String(+t.toFixed(2)),'end')});
  const ticks=nice(min-pad,max+pad,Math.max(3,Math.floor(w/65)));
  const compact=x=>log?String(+x.toPrecision(4)):x>=1000000?+(x/1e6).toPrecision(3)+'M':x>=10000?+(x/1e3).toPrecision(3)+'k':num(x);
  const suggested=(max-min>.52&&log)?Array.from({length:Math.ceil(max+pad)-Math.floor(min-pad)+1},(_,i)=>i+Math.floor(min-pad)).flatMap(i=>[1,2,3,5,7].map(m=>i+Math.log10(m))).filter(t=>t>=min-pad&&t<=max+pad):ticks;
  let prev=-100;
  for(const t of (max===min?[min]:suggested)){
    const label=compact(log?10**t:t), xx=x(t);
    if(xx-prev<Math.max(46,7*label.length)||xx+3.3*label.length>W)continue;
    prev=xx;svg+=line(xx,T,xx,T+h)+text(xx,H-26,label);
  }
  svg+=line(L,T+h,L+w,T+h,'stroke="#b6c6cd"')+text(L+w/2,H-4,log?'Perplexity (log scale)':'Training step');
  svg+=line(L,y(2),L+w,y(2),'stroke="#47626a" stroke-width="1.6" stroke-dasharray="5 4"')+text(L-7,y(2)+4,'2','end');
  svg+='<text transform="translate(10 '+(T+h/2)+') rotate(-90)" text-anchor="middle">α</text>';
  const points=[], size=r.steps.length>70?3.1:4.3;
  pair.forEach((q,i)=>{
    svg+='<g fill="'+(i?'var(--mp)':'var(--mle)')+'" fill-opacity=".78" stroke="white" stroke-width=".45">';
    for(const p of q.points){
      if(p.y<lo||p.y>hi)continue;
      const X=x(values[p.i]),Y=y(p.y);
      points.push({...p,X,Y,j:i});
      svg+=i?'<path transform="translate('+X+' '+Y+')" d="M 0 '+(-size*1.26)+' l '+size*1.26+' '+size*1.26+' l '+(-size*1.26)+' '+size*1.26+' l '+(-size*1.26)+' '+(-size*1.26)+' Z"/>':'<circle cx="'+X+'" cy="'+Y+'" r="'+size+'"/>';
    }
    svg+='</g>';
  });
  const hidden=a.length-1-points.length;
  if(!points.length)svg+=text(L+w/2,T+24,hidden?'All valid fits outside zoom':'No valid fits');
  else if(hidden)svg+=text(L+w,T-2,hidden+' points outside zoom','end');
  node.innerHTML=svg+'<circle class="cursor" cx="0" cy="0" r="6" fill="none" stroke="#172e40" stroke-width="1.5" visibility="hidden"/></svg>';
  const tip=$('tip'), ring=node.querySelector('.cursor');
  function clear(){tip.hidden=true;ring.setAttribute('visibility','hidden')}
  function move(e){
    const bounds=node.firstChild.getBoundingClientRect();
    const xx=(e.clientX-bounds.left)*W/bounds.width,yy=(e.clientY-bounds.top)*H/bounds.height;
    let best=40**2, pt=null;
    for(const p of points){const d=(xx-p.X)**2+(yy-p.Y)**2;if(d<best){best=d;pt=p}}
    if(!pt){clear();return}
    ring.setAttribute('cx',pt.X);ring.setAttribute('cy',pt.Y);ring.setAttribute('visibility','visible');
    tip.innerHTML='<b>'+labels[role]+' · Step '+num(pt.step)+'</b><br>Perplexity '+num(pt.p)+'<br>'+pair.map((q,j)=>{
      const item=q.points.find(t=>t.i===pt.i);
      return '<b class="c'+j+'">'+est[j]+'</b> '+(item?'α '+fmt(item.y,4)+' · |α − 2| '+fmt(Math.abs(item.y-2),4)+(item.total?'<div class="sub">'+item.n+' / '+item.total+' matrices</div>':''):'—');
    }).join('<br>').replace(/<\/div><br>/g,'</div>');
    tip.hidden=false;
    tip.style.left=Math.max(4,Math.min(e.clientX+13,innerWidth-tip.offsetWidth-7))+'px';
    tip.style.top=(e.clientY+tip.offsetHeight+18<innerHeight?e.clientY+13:Math.max(4,e.clientY-tip.offsetHeight-12))+'px';
  }
  node.onpointermove=move;node.onpointerdown=move;node.onpointerleave=clear;
}
function draw(){
  const key=S.value,raw=key.startsWith(block), all=data(key);
  if(!raw)last=key;
  $('tip').hidden=true;
  $('restore').disabled=!raw;
  heat.forEach(([b,k])=>b.classList.toggle('current',key===k));
  $('heading').textContent=r.name+' · '+S.selectedOptions[0].text;
  const protocol=r.family==='Pico'?'Paloma':(['DataDecide','Pythia'].includes(r.family)?'WikiText-2 test':'WikiText-2 validation'+(r.bos?' with BOS':''));
  $('formula').textContent=raw?'Individual fits for this block':rules[key.slice(2)]||'';
  $('info').textContent=r.steps.length+' checkpoints · Steps '+num(r.steps[0])+'–'+num(r.steps.at(-1))+' · '+protocol+' perplexity '+num(Math.min(...r.ppl))+'–'+num(Math.max(...r.ppl));
  const plots=$('plots');plots.classList.toggle('pair',raw);plots.replaceChildren();
  for(let i=0;i<all.length/2;i++){
    const pair=all.slice(i*2,i*2+2),card=document.createElement('section');
    card.className='chart';
    card.innerHTML='<h2>'+labels[i]+' <span>· '+(raw?'block '+key.slice(2):i===2?'pooled':'average')+'</span></h2><div class="canvas"></div><table><thead><tr><th>Estimator</th><th>n</th><th>ρ α</th><th>ρ |α−2|</th><th>Med |α−2|</th></tr></thead><tbody>'+scoreRows(pair)+'</tbody></table>';
    const footer=document.createElement('div');footer.className='near';
    footer.innerHTML='<span>Within 2 ± 0.2</span>'+pair.map((q,j)=>'<span class="c'+j+'">'+est[j]+' '+(Number.isFinite(q.near)?(100*q.near).toFixed(1)+'%':'—')+'</span>').join('');
    card.append(footer);
    pair.forEach((q,j)=>{
      if(q.flat){
        const note=document.createElement('p');note.className='alert';
        note.textContent=est[j]+' varies by less than 0.000001. The rank correlation may reflect numerical noise.';
        card.append(note);
      }
    });
    plots.appendChild(card);plot(card.querySelector('.canvas'),pair,i);
  }
}
const families=[...new Set(runs.map(x=>x.family))].sort(natural);
families.forEach(f=>opt(F,f,f));
if(families.includes('Pico'))F.value='Pico';
$('summary').textContent=families.length+' families · '+runs.length+' runs · '+num(runs.reduce((s,x)=>s+x.steps.length,0))+' post-initialization checkpoints';
F.onchange=selectFamily;R.onchange=selectRun;S.onchange=draw;X.onchange=draw;$('zoom').onchange=draw;
$('restore').onclick=()=>{S.value=last;draw();$('heading').scrollIntoView({block:'start'})};
let timer;
window.onresize=()=>{clearTimeout(timer);timer=setTimeout(draw,100)};
window.addEventListener('scroll',()=>{$('tip').hidden=true},{passive:true});
selectFamily();
</script>
</body>
</html>'''


if __name__ == '__main__':
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    output = path / 'Alpha_explorer.html'
    runs = read(path)
    encoded = json.dumps(runs, ensure_ascii=True, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    output.write_text(HTML.replace('__DATA__', encoded), encoding='utf-8')
    print(output, output.stat().st_size, 'bytes', len(runs), 'runs', sum(len(r['steps']) for r in runs), 'checkpoints')
