"""Build an offline, auditable candidate gallery from completed group records."""
import argparse
import html
import json
from pathlib import Path


ORDER = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']


def build(root):
    from PIL import Image, ImageDraw
    root = Path(root)
    cards = []
    exposure_keys=set()
    for record in sorted(root.glob('assets/*/groups/*/record.json')):
        group = record.parent
        rendered = group / 'rendered'
        data = json.loads(record.read_text())
        exposure_keys.update(data['sample_keys'])
        audit = json.loads((rendered / 'audit.json').read_text())
        preview = group / 'sixcam_input.jpg'
        crop_preview = group / 'comparison.jpg'
        if not preview.exists():
            canvas = Image.new('RGB', (1440, 596), '#17212c')
            draw = ImageDraw.Draw(canvas)
            for i, camera in enumerate(ORDER):
                frame = Image.open(rendered / f'{camera}_input.png').convert('RGB')
                frame.thumbnail((480, 270))
                x, y = (i % 3) * 480, (i // 3) * 298
                canvas.paste(frame, (x, y + 27))
                draw.text((x + 8, y + 7), camera, fill='white')
            canvas.save(preview, quality=87)
        if not crop_preview.exists():
            visible = [v for v in audit['views'] if v['projected_visible_pixels'] >= 50]
            if not visible:
                visible = [max(audit['views'], key=lambda v:v['native_actor_alpha_mass'])]
            canvas = Image.new('RGB', (1440, 300 * len(visible)), 'white')
            draw = ImageDraw.Draw(canvas)
            for i, view in enumerate(visible):
                camera = view['camera']
                mask = Image.open(rendered / f'{camera}_alpha.png')
                box = mask.point(lambda value: 255 if value > 25 else 0).getbbox()
                if box:
                    x0, y0, x1, y1 = box
                    box = (max(0, x0 - 45), max(0, y0 - 45), min(mask.width, x1 + 45), min(mask.height, y1 + 45))
                else:
                    box = (0, 0, mask.width, mask.height)
                for j, suffix in enumerate(['gt', 'input', 'target', 'removed']):
                    frame = Image.open(rendered / f'{camera}_{suffix}.png').convert('RGB').crop(box)
                    frame.thumbnail((360, 270))
                    canvas.paste(frame, (360 * j, 300 * i + 28))
                    draw.text((360 * j + 5, 300 * i + 7), camera + ' ' + suffix, fill='black')
            canvas.save(crop_preview, quality=90)
        rel = group.relative_to(root).as_posix()
        links = ' · '.join(f'<a href="{html.escape(rel)}/rendered/{camera}_{suffix}.png">{camera.removeprefix("CAM_")} {suffix}</a>' for camera in ORDER for suffix in ['input', 'target', 'gt', 'removed'])
        cards.append(f'''<article><h2>{html.escape(data['asset_id'])}</h2>
<p>{html.escape(data['scene'])} · {html.escape(data['split'])} · {html.escape(data.get('capture_group_key') or data['sample_token'])}</p>
<p class="pending">候选数据：待验收移除、身份/动作与遮挡；target 模糊不作为拒收理由。</p>
<img loading="lazy" src="{rel}/comparison.jpg" alt="GT / input / target / removed">
<details><summary>六相机 input（2 × 3）与原图</summary>
<img loading="lazy" src="{rel}/sixcam_input.jpg" alt="Six physical camera inputs"><p>{links}</p></details>
<p><a href="{rel}/plan.json">曝光与变换</a> · <a href="{rel}/rendered/audit.json">哈希与审计</a></p></article>''')
    status_path = root / 'service_status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    content = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>DriveHarm–SplatAD 候选预览</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;background:#f1f5f9;color:#17212c;max-width:1450px;margin:auto;padding:25px}}article{{background:white;padding:22px;margin:24px 0;border-radius:12px}}img{{max-width:100%;height:auto}}h1,h2{{line-height:1.3}}h2{{font-size:20px}}a{{color:#17639b}}.pending{{color:#8a5500}}summary{{cursor:pointer}}pre{{white-space:pre-wrap;background:#e8eef5;padding:16px}}</style>
<h1>DriveHarm–SplatAD：六相机候选数据</h1><p>本页已有 {len(cards)} 组，包含 {len(exposure_keys)} 个去重后的相机曝光 pair、{len(exposure_keys)*3} 张 triplet 图像。主监督 input → target；gt 是对应真实相机图像。</p>
<p>本页为待审候选，不代表全量数据已通过质量验收。重新打开或刷新页面可看到后台新增结果。</p>
<details><summary>队列状态</summary><pre>{html.escape(json.dumps(status, ensure_ascii=False, indent=2))}</pre></details>
{''.join(cards)}</html>'''
    temporary = root / 'START_HERE.html.tmp'
    temporary.write_text(content)
    temporary.replace(root / 'START_HERE.html')
    return len(cards)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(dict(groups=build(args.run_root), page=str(args.run_root / 'START_HERE.html'))))
