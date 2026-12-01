"""Export an offline, asset-centred temporal review of published six-camera pairs.

This only reads the immutable publication. It does not change production selection.
"""
import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageOps


CAMERAS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
KINDS = ['gt', 'input', 'target']
DEFAULT_INSTANCES = [
    'b545d5819b7e4fb08a3939f6b0693a90',
    'bced2129eb6c49599d0c53e96b74858b',
    '69488a836d5b4359b9511d59b6e97e65',
    '38a56b92176d46ef8f351405245d9029',
    '717a653b5f254d89a96c2e2339b6ddb3',
    '5eb5b833885c413d8b02f4d322adb9fc',
    '24229a5cf1c94e598cdb6829189a2f2f',
    'a822144338604c31b258579e46208e4f',
    'e5e7512444644a9685079da297e5cfcf',
    'f1a100f7d8ec43099336767133626d5c',
]

PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>10 件资产 · 六相机时序 pair</title>
<style>
:root{color-scheme:dark;--bg:#10151e;--panel:#192331;--border:#334258;--text:#edf3fb;--muted:#b4c2d4;--accent:#78e1c6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
header{padding:24px 28px;border-bottom:1px solid var(--border)}h1{font-size:26px;line-height:1.3;margin:0 0 8px}h2{font-size:20px;margin:0 0 8px}h3{font-size:16px;margin:0}p{margin:6px 0;color:var(--muted)}small{color:var(--muted)}
.layout{display:grid;grid-template-columns:245px minmax(0,1fr)}aside{padding:18px 12px;border-right:1px solid var(--border)}main{min-width:0;padding:20px 24px}.asset{display:block;text-align:left;width:100%;margin:0 0 9px;padding:12px;background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:8px;cursor:pointer}.asset[aria-current=true]{border-color:var(--accent);box-shadow:inset 3px 0 var(--accent)}.asset small{display:block;line-height:1.5}
button,select{font:inherit;background:#25364b;color:var(--text);border:1px solid #4b607a;border-radius:6px;padding:7px 11px;cursor:pointer}button:disabled{opacity:.35;cursor:default}button:hover:not(:disabled){border-color:var(--accent)}:focus-visible{outline:2px solid var(--accent);outline-offset:2px}a{color:var(--accent)}
.toolbar{display:flex;gap:9px;align-items:center;flex-wrap:wrap;padding:12px 0}.sticky{position:sticky;top:0;background:#10151ef5;z-index:5;border-bottom:1px solid var(--border)}#slider{width:100%;accent-color:var(--accent)}.chips{display:flex;flex-wrap:wrap;gap:5px;margin:10px 0}.chips button{font-size:12px;padding:4px 8px}.chips .selected{background:#246b60;border-color:var(--accent)}.hint{color:#f4c580}.meta{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.7 ui-monospace,monospace;color:var(--muted)}details{margin:12px 0}summary{cursor:pointer;color:var(--muted)}
.focus,.camera{background:var(--panel);border:1px solid var(--border);border-radius:9px;padding:12px}.focus{max-width:1050px;margin:16px 0}.focus .pair{max-width:1000px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:14px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px}.headrow{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:4px}.visible{color:var(--accent)}.frame{position:relative;display:block;padding:0;border:0;background:#090d13;width:100%;overflow:hidden;border-radius:3px}.frame img{width:100%;height:auto;display:block;aspect-ratio:16/9;object-fit:contain}.bbox{position:absolute;border:2px solid #60ffd2;box-shadow:0 0 2px #000;pointer-events:none}.bbox:before{content:'当前资产';position:absolute;left:-2px;bottom:100%;font-size:10px;line-height:15px;background:#60ffd2;color:#08231d;white-space:nowrap;padding:0 3px}.nobox .bbox{display:none}figcaption{color:var(--muted);font-size:12px;margin-bottom:4px}figure{margin:0}
dialog{width:min(1300px,96vw);max-height:95vh;background:#10151e;color:var(--text);border:1px solid var(--border);border-radius:10px;padding:14px}dialog::backdrop{background:#000b}dialog img{display:block;width:100%;max-height:80vh;object-fit:contain}#close{float:right}footer{padding:20px;color:var(--muted);font-size:12px}
@media(min-width:1750px){.grid{grid-template-columns:repeat(3,minmax(0,1fr))}}@media(max-width:1000px){.layout{grid-template-columns:1fr}aside{display:flex;gap:8px;overflow:auto;padding:12px;border-bottom:1px solid var(--border)}.asset{min-width:210px;margin:0}.grid{grid-template-columns:1fr}main,header{padding:16px}.sticky{position:static}}
</style></head><body>
<header><h1>同一资产，在不同真实时刻如何参与 pair</h1><p id="summary"></p>
<p>按资产分组、按真实时间排序。车辆每件均匀抽取 16 个已发布时刻；人体展示本次发布中该资产的全部时刻。车辆抽样有间隔，播放用于顺序查看，不代表原视频帧率或连续逐帧。</p>
<p>默认左侧实拍 GT，右侧回插 input；可切换未编辑重建 target。绿框来自当前资产的可见掩码，只用于定位插入范围，不是实拍标注框。六路相机完整保留，联合插入的其他对象也保留。</p>
<p>所有预览图片已内嵌，可离线打开；预览为压缩图，原始数据仍为 1600×900。点击图片放大，完整来源路径在记录中。</p></header>
<noscript><p>此离线浏览页需要浏览器启用 JavaScript；下载 HTML 后用 Chrome、Edge 或 Firefox 打开。</p></noscript>
<div class="layout"><aside id="assets" aria-label="资产列表"></aside><main>
<div class="sticky"><h2 id="title"></h2><div id="counts"></div>
<div class="toolbar"><button id="prev">← 上一时刻</button><button id="play">顺序播放</button><button id="next">下一时刻 →</button><span id="counter"></span>
<select id="left" aria-label="左侧图像"><option value="gt">左：实拍 GT</option><option value="target">左：重建 target</option></select>
<label><input id="boxes" type="checkbox" checked> 标出当前资产</label><button id="download">下载来源记录</button></div>
<input id="slider" type="range" min="0" step="1" aria-label="时间位置"><div id="timing" class="hint"></div><div id="chips" class="chips"></div></div>
<details><summary>当前资产、组 ID 与原始帧序</summary><div id="meta" class="meta"></div></details>
<section class="focus"><div class="headrow"><h3>当前资产局部对照</h3><span id="focusCam" class="visible"></span></div><p><small>两侧使用相同像素裁剪，便于看清当前资产；完整场景在下方。</small></p><div id="focus" class="pair"></div></section>
<div id="views" class="grid"></div><footer id="footer"></footer></main></div>
<dialog id="zoom"><button id="close">关闭 ✕</button><p id="zoomTitle"></p><img id="zoomImage" alt="放大预览"></dialog>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
const labels={gt:'实拍 GT',input:'生成资产回插 input',target:'未编辑重建 target（参考）'};
let ai=0,fi=0,timer=null;
$('summary').textContent=`${D.assets.length} 件资产 / ${D.assets.length} 个场景 · 展示 ${D.displayed_groups} 个时刻 / ${D.displayed_groups*6} 路相机 · 当前发布版本 ${D.version}`;
function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='顺序播放'}
function selectAsset(i){stop();ai=i;fi=0;render()}
D.assets.forEach((a,i)=>{const b=document.createElement('button');b.className='asset';const title=document.createElement('b');title.textContent=`${String(i+1).padStart(2,'0')} · ${a.scene} · ${a.category_label}`;const text=document.createElement('small');text.textContent=`${a.environment}｜展示 ${a.groups.length} / 已发布 ${a.available_groups} 个时刻`;b.append(title,text);b.onclick=()=>selectAsset(i);$('assets').append(b)});
function imgTile(kind,key,box,caption){const fig=document.createElement('figure'),cap=document.createElement('figcaption'),button=document.createElement('button'),im=document.createElement('img');cap.textContent=labels[kind];button.className='frame';button.type='button';button.setAttribute('aria-label',caption+'，点击放大');im.src=D.images[key];im.alt=caption;im.width=640;im.height=360;button.append(im);if(box){let mark=document.createElement('span');mark.className='bbox';mark.style.left=(box[0]/16)+'%';mark.style.top=(box[1]/9)+'%';mark.style.width=((box[2]-box[0])/16)+'%';mark.style.height=((box[3]-box[1])/9)+'%';button.append(mark)}button.onclick=()=>{$('zoomImage').src=D.images[key];$('zoomTitle').textContent=caption+'（压缩预览）';$('zoom').showModal()};fig.append(cap,button);return fig}
function render(){const a=D.assets[ai],g=a.groups[fi],previous=fi?a.groups[fi-1]:null;
 [...$('assets').children].forEach((b,i)=>b.setAttribute('aria-current',i===ai?'true':'false'));
 $('title').textContent=`${a.scene} · ${a.category_label} · ${a.environment}`;
 $('counts').textContent=`该资产已发布 ${a.available_groups} 个时刻，跨度 ${a.span_seconds.toFixed(3)} 秒；本页展示 ${a.groups.length} 个。当前组共同插入 ${g.members.length} 个对象。`;
 $('counter').textContent=`展示 ${fi+1} / ${a.groups.length} · 原序列 ${g.source_ordinal} / ${a.available_groups}`;
 $('prev').disabled=fi===0;$('next').disabled=fi===a.groups.length-1;
 $('slider').max=a.groups.length-1;$('slider').value=fi;
 let timing=`相对首个已发布时刻 +${((g.time-a.first_timestamp_us)/1e6).toFixed(3)} s ｜参考时间 ${g.time} μs`;
 if(previous){timing+=` ｜距上一展示时刻 ${((g.time-previous.time)/1e6).toFixed(3)} s`;
   const skipped=g.source_ordinal-previous.source_ordinal-1;if(skipped)timing+=`，中间未展示 ${skipped} 个已发布时刻`;
   if(g.segment_id!==previous.segment_id)timing+=' ｜片段标识发生变化';
   if(g.members.join('|')!==previous.members.join('|'))timing+=' ｜该真实时刻的联合插入成员有变化';
 }else timing+=' ｜本资产第一个展示时刻';
 $('timing').textContent=timing;
 $('chips').replaceChildren();a.groups.forEach((q,i)=>{const b=document.createElement('button');b.textContent=`+${((q.time-a.first_timestamp_us)/1e6).toFixed(2)}s`;b.className=i===fi?'selected':'';b.onclick=()=>{stop();fi=i;render()};$('chips').append(b)});
 $('meta').textContent=`资产 ID：${a.asset_id}\n实例 ID：${a.instance_token}\n组 ID：${g.id}\n片段 ID：${g.segment_id}\n原记录帧序：${g.frame_index}｜划分：${g.split}\n组成员：${g.members.join(', ')}\n该资产非零可见相机：${g.views.filter(v=>v.pixels>0).map(v=>v.camera).join(', ')||'无'}\n来源场景描述：${a.description}`;
 $('views').replaceChildren();for(const v of g.views){let section=document.createElement('section');section.className='camera';const head=document.createElement('div');head.className='headrow';const name=document.createElement('b'),vis=document.createElement('span');name.textContent=v.camera;vis.className=v.pixels?'visible':'';vis.textContent=v.pixels?`当前资产 ${v.pixels.toLocaleString()} px`:'当前资产不可见';head.append(name,vis);const time=document.createElement('p');const fraction=v.fraction===null?'':` ｜可见比例 ${(v.fraction*100).toFixed(1)}%`;time.textContent=`曝光 ${v.time} μs${fraction}`;time.style.fontSize='12px';const pair=document.createElement('div');pair.className='pair';for(const k of [$('left').value,'input'])pair.append(imgTile(k,v.images[k],v.box,`${a.scene} ${v.camera} +${((g.time-a.first_timestamp_us)/1e6).toFixed(3)}s ${labels[k]}`));section.append(head,time,pair);$('views').append(section)}
 $('focusCam').textContent=g.focus.camera;$('focus').replaceChildren();for(const k of [$('left').value,'input'])$('focus').append(imgTile(k,g.focus.images[k],null,`${a.scene} ${g.focus.camera} 当前资产局部 ${labels[k]}`));
 document.body.classList.toggle('nobox',!$('boxes').checked);
 $('footer').textContent='可见比例的分母为该对象单独渲染、裁剪到图像内的面积；不是整个三维表面的比例。播放固定每秒一个展示时刻，到本资产末尾停止。所有画面均来自已发布 pair，本页没有重新生成或改变资产。';
}
$('prev').onclick=()=>{stop();if(fi>0){fi--;render()}};$('next').onclick=()=>{stop();if(fi+1<D.assets[ai].groups.length){fi++;render()}};
$('slider').oninput=()=>{stop();fi=Number($('slider').value);render()};$('left').onchange=render;$('boxes').onchange=()=>document.body.classList.toggle('nobox',!$('boxes').checked);
$('play').onclick=()=>{if(timer!==null){stop();return}if(fi===D.assets[ai].groups.length-1)fi=0;render();$('play').textContent='暂停';timer=setInterval(()=>{if(fi+1>=D.assets[ai].groups.length){stop();return}fi++;render()},1000)};
$('close').onclick=()=>$('zoom').close();$('zoom').onclick=e=>{if(e.target===$('zoom'))$('zoom').close()};
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','BUTTON'].includes(e.target.tagName)||$('zoom').open)return;if(e.key==='ArrowLeft')$('prev').click();if(e.key==='ArrowRight')$('next').click()});
$('download').onclick=()=>{const {images,...record}=D;const blob=new Blob([JSON.stringify(record,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='asset10_temporal_selection.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
render();
</script></body></html>'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_verified(root, record, cache):
    path = record['path']
    if path not in cache:
        raw = (root / path).read_bytes()
        assert digest(raw) == record['sha256'], path
        cache[path] = raw
    return cache[path]


def timestamp(group):
    return min(view['timestamp_us'] for view in group['views'])


def build(dataset, raw_root, output, per_rigid):
    dataset, output = dataset.resolve(), output.resolve()
    if output.exists():
        raise ValueError('Use a fresh output directory')
    source = dataset / 'metadata/groups.jsonl'
    source_raw = source.read_bytes()
    pool = [json.loads(line) for line in source_raw.splitlines()]
    by_instance = defaultdict(list)
    for group in pool:
        for token in group['instance_tokens']:
            if token in DEFAULT_INSTANCES:
                by_instance[token].append(group)
    scenes = {s['name']: s for s in json.loads((raw_root / 'scene.json').read_text())}
    categories = {c['token']: c['name'] for c in json.loads((raw_root / 'category.json').read_text())}
    instances = {i['token']: i for i in json.loads((raw_root / 'instance.json').read_text())}
    jobs, assets = {}, []
    filecache = {}

    def add_image(record, crop=None):
        # Dedupe exact image contents, including unchanged context views.
        key = digest((record['sha256'] + str(crop)).encode())[:24]
        task = {'path': record['path'], 'sha256': record['sha256'], 'crop': crop}
        if key in jobs:
            assert jobs[key]['sha256'] == task['sha256'] and jobs[key]['crop'] == crop
        else:
            jobs[key] = task
        return key

    for token in DEFAULT_INSTANCES:
        sequence = sorted(by_instance[token], key=lambda g: (timestamp(g), g['group_id']))
        assert sequence, token
        assert len({timestamp(g) for g in sequence}) == len(sequence), token
        kind = sequence[0]['members'][token]['kind']
        if kind == 'human' or len(sequence) <= per_rigid:
            indices = list(range(len(sequence)))
        else:
            indices = sorted({round(i * (len(sequence) - 1) / (per_rigid - 1)) for i in range(per_rigid)})
        scene = sequence[0]['scene']
        description = scenes[scene]['description']
        desc = description.lower()
        night = 'night' in desc
        rain = 'rain' in desc or 'wet' in desc
        environment = '夜间 / 雨湿路面' if night and rain else '夜间' if night else '雨天 / 湿路面' if rain else '白天'
        category = categories[instances[token]['category_token']]
        category_label = '行人' if kind == 'human' else '公交车' if 'bus' in category else '货车' if 'truck' in category else '乘用车'
        asset = dict(scene=scene, instance_token=token, kind=kind, category=category,
                     category_label=category_label, environment=environment, description=description,
                     available_groups=len(sequence), first_timestamp_us=timestamp(sequence[0]),
                     span_seconds=(timestamp(sequence[-1])-timestamp(sequence[0]))/1e6,
                     sampling='all_published_times' if kind == 'human' else 'uniform_sequence_indices_including_endpoints',
                     all_times=[dict(id=g['group_id'], time=timestamp(g), displayed=i in indices) for i, g in enumerate(sequence)],
                     groups=[])
        asset_ids = set()
        for index in indices:
            group = sequence[index]
            assert group['scene'] == scene
            member = group['members'][token]
            plan_raw = read_verified(dataset, {'path': member['plan'], 'sha256': member['plan_sha256']}, filecache)
            plan = json.loads(plan_raw)
            asset_ids.add(plan['asset_id'])
            assert plan['instance_token'] == token
            audit_raw = read_verified(dataset, {'path': group['audit'], 'sha256': group['audit_sha256']}, filecache)
            audit = json.loads(audit_raw)
            audit_views = {v['camera']: v for v in audit['views']}
            assert len(group['views']) == 6 and {v['camera'] for v in group['views']} == set(CAMERAS)
            views = []
            for view in sorted(group['views'], key=lambda v: CAMERAS.index(v['camera'])):
                camera = view['camera']
                av = audit_views[camera]
                assert av['timestamp_us'] == view['timestamp_us'] and av['sample_data_token'] == view['sample_data_token']
                entries = [o for o in av['object_visibility'] if o['instance_token'] == token]
                assert len(entries) == 1
                obj = entries[0]
                assert obj['asset_id'] == plan['asset_id']
                key = Path(obj['visible_mask']).stem.removeprefix(camera + '_')
                mask_record = group['auxiliary_masks'][camera][key]
                mask_raw = read_verified(dataset, mask_record, filecache)
                with Image.open(io.BytesIO(mask_raw)) as im:
                    assert im.size == (1600, 900)
                    mask = im.convert('L').point(lambda p: 255 if p / 255 > obj['alpha_threshold'] else 0)
                    box = mask.getbbox()
                if obj['visible_pixels'] > 100:
                    assert box is not None
                views.append(dict(camera=camera, time=view['timestamp_us'], sample_data_token=view['sample_data_token'],
                                  pixels=obj['visible_pixels'], fraction=obj['visible_fraction'], box=box,
                                  mask=mask_record, images={k: add_image(view['files'][k]) for k in KINDS},
                                  originals={k: str(dataset / view['files'][k]['path']) for k in KINDS}))
            focus = max(views, key=lambda v: v['pixels'])
            assert focus['box'] is not None
            x0, y0, x1, y1 = focus['box']
            pad = max(24, round(max(x1-x0, y1-y0) * .2))
            crop = [max(0, x0-pad), max(0, y0-pad), min(1600, x1+pad), min(900, y1+pad)]
            original_focus = next(v for v in group['views'] if v['camera'] == focus['camera'])
            temporal = group.get('temporal') or {}
            asset['groups'].append(dict(id=group['group_id'], time=timestamp(group), split=group['split'],
                                        source_ordinal=index+1, members=sorted(group['instance_tokens']),
                                        frame_index=temporal.get('frame_index'), segment_id=temporal.get('segment_id'),
                                        views=views, focus=dict(camera=focus['camera'], crop=crop,
                                        images={k: add_image(original_focus['files'][k], crop) for k in KINDS}),
                                        plan=member['plan'], plan_sha256=member['plan_sha256'],
                                        audit=group['audit'], audit_sha256=group['audit_sha256']))
        assert len(asset_ids) == 1
        asset['asset_id'] = next(iter(asset_ids))
        assets.append(asset)
        print(f"Selected {scene} {category_label}: {len(indices)} / {len(sequence)} times", flush=True)

    output.mkdir(parents=True)
    data = dict(version=dataset.name, dataset=str(dataset), population_groups=len(pool),
                source_groups_sha256=digest(source_raw), displayed_groups=sum(len(a['groups']) for a in assets),
                selection_method='10 representative assets across scenes and environments; no random quality estimate',
                original_resolution=[1600, 900], preview_resolution=[480, 270], focus_preview_resolution=[640, 360],
                frame_playback='1 displayed group per second; not real-time; stop at asset end', assets=assets)
    (output/'selection.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def thumbnail(item):
        key, task = item
        raw = (dataset / task['path']).read_bytes()
        assert digest(raw) == task['sha256'], task['path']
        with Image.open(io.BytesIO(raw)) as source_image:
            assert source_image.size == (1600, 900), task['path']
            im = source_image.convert('RGB')
            if task['crop']:
                im = ImageOps.pad(im.crop(tuple(task['crop'])), (640, 360), method=Image.Resampling.LANCZOS, color='#090d13')
            else:
                im = im.resize((480, 270), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            im.save(buffer, format='JPEG', quality=80 if task['crop'] else 73)
        return key, 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')

    images = {}
    print(f"Rendering {len(jobs)} compressed previews with 4 CPU workers", flush=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        for n, (key, url) in enumerate(executor.map(thumbnail, jobs.items()), 1):
            images[key] = url
            if n % 300 == 0:
                print(f"Previews {n}/{len(jobs)}", flush=True)
    data['images'] = images
    html = PAGE.replace('__DATA__', json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c'))
    (output/'index.html').write_text(html)
    receipt = dict(html=str(output/'index.html'), assets=len(assets), scenes=len({a['scene'] for a in assets}),
                   groups=data['displayed_groups'], camera_views=data['displayed_groups']*6,
                   embedded_previews=len(images), bytes=(output/'index.html').stat().st_size,
                   source_hashes_verified=True, all_source_images_1600x900=True)
    (output/'build_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-rigid', type=int, default=16)
    args = parser.parse_args()
    assert args.per_rigid >= 2
    build(args.dataset, args.raw_root, args.output, args.per_rigid)
