"""Uniform random group sampling, displayed in temporal order without changing data."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
from PIL import Image

PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>200 组六相机随机抽查</title>
<style>
body{margin:0;background:#10151d;color:#e7edf5;font:15px/1.5 system-ui}header{padding:18px 24px;background:#1b2431}h1{font-size:23px;margin:0 0 8px}p{margin:6px 0;color:#b4c2d4}button,select,input{background:#26364a;color:#fff;border:1px solid #4a607b;border-radius:6px;padding:8px;margin:4px}button{cursor:pointer}button:disabled{opacity:.4}nav{position:sticky;top:0;background:#10151df5;padding:8px 20px;z-index:2;border-bottom:1px solid #344359}main{padding:12px 20px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.camera{background:#1b2431;border-radius:8px;padding:10px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:6px}img{width:100%;display:block;background:#080b10}a{color:#92c9ff}small{color:#acbfd5}.tag{color:#8fe2a5}.meta{overflow-wrap:anywhere;font:12px/1.6 monospace;margin:8px 0}.headrow{display:flex;justify-content:space-between;gap:10px}.hint{color:#ffcf85}details{margin-top:12px}#jump{width:65px}@media(max-width:850px){.grid{grid-template-columns:1fr}header,main{padding:12px}}:focus-visible{outline:2px solid #8ed0ff}
</style><header><h1>随机抽查 · 200 组六相机 pair</h1><p id="summary"></p>
<p>从已发布组中等概率、无放回抽样，未按效果筛选。按场景 → 时序片段／固定对象组合 → 时间排序。随机抽样存在时间间隔，<b>不代表连续逐帧片段</b>。</p>
<p>默认左侧实拍 GT、右侧插入 input；可切换重建 target。缩略图仅用于浏览，点击图片打开原始 1600×900 PNG。六路保留，包括无可见插入的视角。</p></header>
<nav><select id="scene" aria-label="场景"></select><button id="prev">← 上一组</button><button id="next">下一组 →</button><span id="counter"></span>
<input id="jump" type="number" min="1" max="200" aria-label="跳到组"><button id="go">跳转</button><button id="play">播放本片段</button>
<select id="left" aria-label="左侧图像"><option value="gt">左：实拍 GT</option><option value="target">左：未编辑重建 target</option><option value="input">左：插入 input</option></select>
<select id="right" aria-label="右侧图像"><option value="input">右：插入 input</option><option value="gt">右：实拍 GT</option><option value="target">右：未编辑重建 target</option></select></nav>
<main><h2 id="title"></h2><div id="timing" class="hint"></div><div id="meta" class="meta"></div><div class="grid" id="views"></div><details><summary>全部 200 组索引（按展示顺序）</summary><div id="list"></div></details><p><a href="selection.json">下载抽样、分组及时间戳记录</a></p></main>
<script id="data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent), G=D.groups;
const $=id=>document.getElementById(id);let pos=0,timer=null;
const labels={gt:'实拍 GT',target:'未编辑重建 target',input:'生成资产回插 input'};
$('summary').textContent=`版本 ${D.version} ｜ ${G.length} 组 / ${G.length*6} 路 ｜ ${D.scenes} 个场景 ｜ 随机种子 ${D.seed}`;
for(const name of ['全部场景',...new Set(G.map(g=>g.scene))]){let o=document.createElement('option');o.value=name==='全部场景'?'':name;o.textContent=name;$('scene').appendChild(o)}
function chosen(){return G.map((g,i)=>i).filter(i=>!$('scene').value||G[i].scene===$('scene').value)}
function stop(){if(timer)clearInterval(timer);timer=null;$('play').textContent='播放本片段'}
function move(delta){const a=chosen(),j=a.indexOf(pos)+delta;if(j>=0&&j<a.length){pos=a[j];render()}}
function render(){const g=G[pos],prev=pos>0?G[pos-1]:null,a=chosen();$('counter').textContent=`第 ${pos+1} / ${G.length} 组`;$('jump').value=pos+1;
 $('prev').disabled=a.indexOf(pos)<=0;$('next').disabled=a.indexOf(pos)>=a.length-1;
 $('title').textContent=`${g.scene} · ${g.instances.length} 个插入对象 · ${g.multiview?'同实例跨相机':'单视角可见或无可见插入'}`;
 $('timing').textContent=prev&&prev.track===g.track?`与本片段上一抽样组相隔 ${((g.time-prev.time)/1e6).toFixed(3)} 秒；原始帧序差 ${g.frame-prev.frame}（有间隔时不作连续帧解释）`:'当前时序片段／对象组合的首个抽样组';
 $('meta').textContent=`组 ID：${g.id}\n轨迹分组：${g.track}\n帧序：${g.frame} ｜ 组参考时间：${g.time} μs ｜ 实例：${g.instances.join(', ')}\n资产：${g.assets.join(', ')}`;
 $('views').replaceChildren();
 for(const v of g.views){let box=document.createElement('section');box.className='camera';let title=document.createElement('div');title.className='headrow';let name=document.createElement('b');name.textContent=v.camera;let vis=document.createElement('span');vis.className='tag';vis.textContent=v.pixels?`插入可见 ${v.pixels.toLocaleString()} px`:'无可见插入';title.append(name,vis);box.append(title);let ts=document.createElement('small');ts.textContent=`实际曝光：${v.time} μs`;box.append(ts);let pair=document.createElement('div');pair.className='pair';
  for(const kind of [$('left').value,$('right').value]){let tile=document.createElement('div'),cap=document.createElement('small'),link=document.createElement('a'),im=document.createElement('img');cap.textContent=labels[kind];link.href=v.files[kind].original;link.target='_blank';link.rel='noopener';im.src=v.files[kind].thumbnail;im.alt=`${g.scene} ${v.camera} ${labels[kind]}`;im.width=480;im.height=270;link.append(im);tile.append(cap,link);pair.append(tile)}box.append(pair);$('views').append(box)}
 history.replaceState(null,'','#group-'+(pos+1));}
$('prev').onclick=()=>{stop();move(-1)};$('next').onclick=()=>{stop();move(1)};
$('go').onclick=()=>{const n=Number($('jump').value);if(Number.isInteger(n)&&n>=1&&n<=G.length){stop();$('scene').value='';pos=n-1;render()}};
$('scene').onchange=()=>{stop();pos=chosen()[0];render()};$('left').onchange=render;$('right').onchange=render;
$('play').onclick=()=>{if(timer){stop();return}const track=G[pos].track;$('play').textContent='暂停播放';timer=setInterval(()=>{if(pos+1>=G.length||G[pos+1].track!==track){stop();return}pos++;render()},1500)};
document.addEventListener('keydown',e=>{if(['INPUT','SELECT'].includes(e.target.tagName))return;if(e.key==='ArrowLeft'){$('prev').click()}if(e.key==='ArrowRight'){$('next').click()}});
G.forEach((g,i)=>{let p=document.createElement('p'),a=document.createElement('a');a.href='#group-'+(i+1);a.textContent=`${i+1}. ${g.scene} · 帧 ${g.frame} · ${g.time} μs · ${g.instances.length} 对象`;a.onclick=e=>{e.preventDefault();stop();$('scene').value='';pos=i;render();window.scrollTo({top:0})};p.append(a);$('list').append(p)});
const initial=Number(location.hash.replace('#group-',''));if(initial>=1&&initial<=G.length)pos=initial-1;render();
</script></html>'''


def build(dataset, output, count, seed):
    dataset=dataset.resolve();output=output.resolve()
    if output.exists():
        raise ValueError('Use a new gallery output directory')
    source=dataset/'metadata/groups.jsonl'
    pool=[json.loads(line) for line in source.read_text().splitlines()]
    selected=random.Random(seed).sample(pool,count)
    def track(g):
        t=g.get('temporal') or {}
        return (g['scene'],t.get('segment_id','unsegmented'),t.get('temporal_variant_id',''),tuple(sorted(g['instance_tokens'])))
    selected.sort(key=lambda g:(track(g),min(v['timestamp_us'] for v in g['views']),g['group_id']))
    output.mkdir(parents=True);(output/'thumbs').mkdir()
    groups=[];tasks={};plans={}
    order=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
    for g in selected:
        audit=json.loads((dataset/g['audit']).read_text())
        pixels={v['camera']:v['projected_visible_pixels'] for v in audit['views']}
        t=g.get('temporal') or {};assets=[];views=[]
        for m in g['members'].values():
            if m['plan'] not in plans:plans[m['plan']]=json.loads((dataset/m['plan']).read_text())
            assets.append(plans[m['plan']].get('asset_id','unknown'))
        assert len(g['views'])==6 and {v['camera'] for v in g['views']}==set(order)
        for v in sorted(g['views'],key=lambda v:order.index(v['camera'])):
            files={}
            for kind in ['gt','input','target']:
                f=v['files'][kind];path=dataset/f['path'];thumb='thumbs/'+f['sha256']+'.jpg'
                tasks[thumb]=path
                files[kind]=dict(thumbnail=thumb,original=os.path.relpath(path,output))
            views.append(dict(camera=v['camera'],time=v['timestamp_us'],pixels=pixels[v['camera']],files=files))
        groups.append(dict(id=g['group_id'],scene=g['scene'],instances=g['instance_tokens'],assets=assets,
                           track=' / '.join([*track(g)[:3],','.join(track(g)[3])]),frame=t.get('frame_index',0),
                           time=min(v['timestamp_us'] for v in g['views']),views=views,
                           multiview=g.get('visibility',{}).get('same_instance_multiview',False)))
    def thumbnail(item):
        relative,path=item
        with Image.open(path) as im:
            assert im.size==(1600,900)
            im.convert('RGB').resize((480,270),Image.Resampling.LANCZOS).save(output/relative,quality=85)
    with ThreadPoolExecutor(max_workers=4) as executor:list(executor.map(thumbnail,tasks.items()))
    counts=Counter(g['track'] for g in groups)
    data=dict(version=dataset.name,dataset=str(dataset),seed=seed,population=len(pool),scenes=len({g['scene'] for g in groups}),
              selection_method='uniform_without_replacement_then_sort_by_scene_segment_variant_members_timestamp',
              source_groups_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),groups=groups,
              tracks_with_multiple_selected_groups=sum(v>1 for v in counts.values()),temporal_gaps_expected=True)
    (output/'selection.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    (output/'index.html').write_text(PAGE.replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c')))
    print(json.dumps(dict(output=str(output/'index.html'),groups=len(groups),scenes=data['scenes'],
                          camera_views=len(groups)*6,thumbnails=len(tasks),temporal_tracks_with_multiple_samples=data['tracks_with_multiple_selected_groups']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=200);p.add_argument('--seed',type=int,default=20261126)
    a=p.parse_args();build(a.dataset,a.output,a.count,a.seed)
