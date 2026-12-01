"""Per-scene temporal review sheets; selection never filters on visual quality."""
import argparse
import html
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.run_root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    excluded=set(json.loads((root/'control/config.json').read_text()).get('excluded_scenes',[]));index=[];selection=[]
    def link(p):return html.escape(os.path.relpath(p,out),quote=True)
    style='body{font:16px/1.5 system-ui;background:#111923;color:#eef;margin:24px}a{color:#9cd3ff}img{max-width:100%}.views{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}small{overflow-wrap:anywhere}'
    for scene in sorted((root/'scenes').iterdir()):
        if scene.name in excluded:continue
        entries=[]
        for audit in scene.glob('rendered/groups/*/audit.json'):
            data=json.loads(audit.read_text());entries.append((min(v['timestamp_us'] for v in data['views']),audit,data))
        if not entries:continue
        entries.sort(key=lambda x:(x[0],str(x[1])));chosen=[entries[i] for i in sorted({0,len(entries)//2,len(entries)-1})]
        if (out/(scene.name+'.jpg')).exists() and (out/(scene.name+'.html')).exists():
            for stamp,path,data in chosen:
                view=max(data['views'],key=lambda x:x.get('projected_visible_pixels',0))
                selection.append(dict(scene=scene.name,audit=str(path),camera=view['camera'],timestamp_us=stamp))
            index.append(f'<h2><a href="{scene.name}.html">{scene.name} · {len(entries)} 组</a></h2><a href="{scene.name}.html"><img loading="lazy" src="{scene.name}.jpg"></a>')
            continue
        canvas=Image.new('RGB',(1440,252*len(chosen)),(17,25,35));draw=ImageDraw.Draw(canvas)
        page=[f'<!doctype html><meta charset="utf-8"><title>{scene.name} quality review</title><style>{style}</style><h1>{scene.name}</h1><p>时间序列首、中、末 {len(chosen)} 组 / 共 {len(entries)} 组。仅为视觉抽查，全量自动检查另见报告；未验收。</p>']
        for i,(stamp,path,data) in enumerate(chosen):
            view=max(data['views'],key=lambda x:x.get('projected_visible_pixels',0));selection.append(dict(scene=scene.name,audit=str(path),camera=view['camera'],timestamp_us=stamp))
            for j,name in enumerate(['gt','target','input','removed']):
                image=path.parent/view['files'][name]['path']
                with Image.open(image) as im:
                    im=im.convert('RGB');im.thumbnail((356,208));canvas.paste(im,(j*360,i*252+38))
                draw.text((j*360+3,i*252+4),f'{scene.name} {view["camera"]} {name}',fill='white')
                draw.text((j*360+3,i*252+20),f't={stamp}',fill='#9cd3ff')
            page.append(f'<h2>t={stamp} · {len(data["instance_tokens"])} 个对象</h2><p><a href="{link(path)}">原始审核记录</a></p>')
            for v in data['views']:
                page.append(f'<h3>{v["camera"]}</h3><div class="views">')
                for name in ['gt','target','input','removed']:
                    image=path.parent/v['files'][name]['path'];href=link(image)
                    page.append(f'<div>{name}<a href="{href}"><img loading="lazy" src="{href}"></a></div>')
                page.append('</div>')
        canvas.save(out/(scene.name+'.jpg'),quality=88)
        (out/(scene.name+'.html')).write_text(''.join(page))
        index.append(f'<h2><a href="{scene.name}.html">{scene.name} · {len(entries)} 组</a></h2><a href="{scene.name}.html"><img loading="lazy" src="{scene.name}.jpg"></a>')
    (out/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>全场景质量复核</title><style>{style}</style><h1>全场景质量复核</h1><p>每个场景固定抽查首、中、末时刻；概览选择插入可见像素最多的相机。点场景查看抽样组全部六相机。未进行质量筛选，不代表自动验收通过。scene-0057 已按要求排除。</p>'+''.join(index))
    (out/'selection.json').write_text(json.dumps(dict(method='first_middle_last_by_exposure_then_largest_visible_camera',scenes=len(index),selection=selection,excluded_scenes=sorted(excluded),quality_approved=False),indent=2)+'\n')
    print(json.dumps(dict(scenes=len(index),sampled_groups=len(selection),index=str(out/'index.html'))))


if __name__=='__main__':main()
