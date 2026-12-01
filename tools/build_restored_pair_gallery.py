"""Offline review of restored scene pair outputs, without changing production."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from build_asset_temporal_gallery import PAGE, CAMERAS, KINDS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(root, output):
    output.mkdir(parents=True, exist_ok=False)
    jobs, assets, sources = {}, [], []
    def add_image(directory, record, crop=None):
        key=digest((record['sha256']+str(crop)).encode())[:24]
        jobs.setdefault(key,dict(path=str(directory/record['path']),sha256=record['sha256'],crop=crop))
        return key
    for scene in ['scene-0012','scene-1004']:
        folder=root/'pair_restoration/scenes'/scene
        files=sorted((folder/'full/groups').glob('*/audit.json'))
        files.sort(key=lambda p:min(v['timestamp_us'] for v in json.loads(p.read_text())['views']))
        if not files:
            raise ValueError('No generated pair: '+scene)
        groups=[];asset_ids=set();tokens=set()
        description=json.loads((root/'scenes'/scene/'data/v1.0-trainval/scene.json').read_text())[0]['description']
        for index,path in enumerate(files):
            raw=path.read_bytes();audit=json.loads(raw)
            if audit['scene']!=scene or len(audit['views'])!=6 or {v['camera'] for v in audit['views']}!=set(CAMERAS):
                raise ValueError('Incomplete camera group: '+str(path))
            if len(audit['instance_tokens'])!=1:
                raise ValueError('This restoration gallery expects one restored instance per group')
            token=audit['instance_tokens'][0];tokens.add(token);views=[]
            for view in sorted(audit['views'],key=lambda v:CAMERAS.index(v['camera'])):
                obj=next(o for o in view['object_visibility'] if o['instance_token']==token)
                asset_ids.add(obj['asset_id'])
                key=Path(obj['visible_mask']).stem.removeprefix(view['camera']+'_')
                mask_record=view['files'][key];mask_raw=(path.parent/mask_record['path']).read_bytes()
                if digest(mask_raw)!=mask_record['sha256']:
                    raise ValueError('Changed source mask')
                with Image.open(io.BytesIO(mask_raw)) as mask:
                    assert mask.size==(1600,900)
                    box=mask.convert('L').point(lambda x:255 if x/255>obj['alpha_threshold'] else 0).getbbox()
                views.append(dict(camera=view['camera'],time=view['timestamp_us'],sample_data_token=view['sample_data_token'],
                    pixels=obj['visible_pixels'],fraction=obj['visible_fraction'],box=box,
                    images={k:add_image(path.parent,view['files'][k]) for k in KINDS},
                    originals={k:str(path.parent/view['files'][k]['path']) for k in KINDS}))
            focus=max(views,key=lambda v:v['pixels'])
            x0,y0,x1,y1=focus['box'];pad=max(24,round(max(x1-x0,y1-y0)*.2))
            crop=[max(0,x0-pad),max(0,y0-pad),min(1600,x1+pad),min(900,y1+pad)]
            original=next(v for v in audit['views'] if v['camera']==focus['camera'])
            groups.append(dict(id=path.parent.name,time=min(v['timestamp_us'] for v in audit['views']),
                split=audit['split'],source_ordinal=index+1,frame_index=index,
                segment_id=scene+'_restored_short_clip',members=audit['instance_tokens'],views=views,
                focus=dict(camera=focus['camera'],crop=crop,images={k:add_image(path.parent,original['files'][k],crop) for k in KINDS}),
                audit=str(path),audit_sha256=digest(raw)))
            sources.append(dict(path=str(path),sha256=digest(raw)))
        assert len(tokens)==len(asset_ids)==1 and len(groups)<=10
        assets.append(dict(scene=scene,instance_token=next(iter(tokens)),asset_id=next(iter(asset_ids)),
            category_label='乘用车',environment='夜间' if 'night' in description.lower() else '白天',description=description,
            kind='rigid',available_groups=len(groups),first_timestamp_us=groups[0]['time'],
            span_seconds=(groups[-1]['time']-groups[0]['time'])/1e6,groups=groups,
            sampling='all_generated_times_in_actual_timestamp_order'))

        representative=groups[len(groups)//2]
        # Original six-camera mosaics contain no marks, captions or enhancement.
        for kind in ['gt','input']:
            canvas=Image.new('RGB',(1600,600))
            for i,view in enumerate(representative['views']):
                x0=round((i%3)*1600/3);x1=round((i%3+1)*1600/3)
                with Image.open(view['originals'][kind]) as im:
                    canvas.paste(im.convert('RGB').resize((x1-x0,300),Image.Resampling.LANCZOS),(x0,(i//3)*300))
            canvas.save(output/(scene+'_sixcam_'+kind+'.jpg'),quality=94)
        focus_view=max(representative['views'],key=lambda v:v['pixels'])
        for suffix,crop in [('full',None),('detail',representative['focus']['crop'])]:
            canvas=Image.new('RGB',(1500,320),'#ececec');draw=ImageDraw.Draw(canvas)
            for i,kind in enumerate(KINDS):
                with Image.open(focus_view['originals'][kind]) as im:
                    rgb=im.convert('RGB');rgb=rgb.crop(crop) if crop else rgb
                    tile=ImageOps.contain(rgb,(500,281),Image.Resampling.LANCZOS)
                    canvas.paste(tile,(i*500+(500-tile.width)//2,30+(281-tile.height)//2))
                draw.text((i*500+5,8),f'{scene} {focus_view["camera"]} | {kind}',fill='black')
            canvas.save(output/(scene+'_'+suffix+'_comparison.jpg'),quality=94)

    def thumbnail(item):
        key,task=item;raw=Path(task['path']).read_bytes()
        if digest(raw)!=task['sha256']:
            raise ValueError('Source image changed: '+task['path'])
        with Image.open(io.BytesIO(raw)) as im:
            assert im.size==(1600,900)
            im=im.convert('RGB')
            im=ImageOps.pad(im.crop(task['crop']),(800,450),color='#090d13') if task['crop'] else im.resize((800,450),Image.Resampling.LANCZOS)
            buf=io.BytesIO();im.save(buf,format='JPEG',quality=88 if task['crop'] else 82)
        return key,'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')
    with ThreadPoolExecutor(max_workers=4) as pool:
        images=dict(pool.map(thumbnail,jobs.items()))
    data=dict(version='restoration_20261128 · 待最终审核',displayed_groups=sum(len(a['groups']) for a in assets),
        assets=assets,images=images,original_resolution=[1600,900],source_audits=sources,
        published=False,frame_playback='One displayed time per second for browsing; actual intervals shown separately.')
    (output/'selection.json').write_text(json.dumps({k:v for k,v in data.items() if k!='images'},ensure_ascii=False,indent=2)+'\n')
    page=PAGE.replace('10 件资产 · 六相机时序 pair','scene-0012 / scene-1004 · 恢复 pair')
    page=page.replace('同一资产，在不同真实时刻如何参与 pair','scene-0012 / scene-1004：恢复生成的六相机 pair')
    old='按资产分组、按真实时间排序。车辆每件均匀抽取 16 个已发布时刻；人体展示本次发布中该资产的全部时刻。车辆抽样有间隔，播放用于顺序查看，不代表原视频帧率或连续逐帧。'
    new='两个场景各 10 个时刻，全部按实际时间排序展示。本批每组插入 1 件车辆。scene-0012 的另两件资产因当前模型没有可独立删除的对象表示，未强行插入。播放速度仅用于浏览，实际时间间隔在下方列出。'
    page=page.replace(old,new).replace('已发布','已生成').replace('当前发布版本','本次恢复版本')
    page=page.replace('未编辑重建 target（参考）','未编辑重建 target（参考）').replace('asset10_temporal_selection.json','restored_scenes_selection.json')
    page=page.replace('所有画面均来自已生成 pair，本页没有重新生成或改变资产。','所有画面均来自本次恢复的实际渲染；尚未并入正式训练集。本页没有改变资产或图像内容。')
    page=page.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    (output/'index.html').write_text(page)
    receipt=dict(html=str(output/'index.html'),scenes=2,groups=data['displayed_groups'],camera_pairs=data['displayed_groups']*6,
        embedded_images=len(images),source_hashes_verified=True,html_bytes=(output/'index.html').stat().st_size,
        images_embedded=True,requires_local_server=False,published=False)
    (output/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.root.resolve(),a.output.resolve())
