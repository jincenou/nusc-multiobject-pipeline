# 较差 SplatAD 对应数据：现有流水线源码事实与适配点

核实日期：2026-12-01 UTC。本文件来自本机源码和已发布元数据的只读核实；没有启动 GPU、没有适配或验证新 renderer、没有生成新数据。下面列出的是接续任务需要处理的真实接口与限制。

## 1. 实际代码入口

所有源码位于 `/mnt/ojc/workplace2/splatad_pair`，运行工作目录也应为该目录。原生缓存可能保留相对 checkpoint 路径，不应在 `/mnt` 直接运行原准备器。

| 入口 | 已核实源码行为 | 对新任务的直接含义 |
|---|---|---|
| `/mnt/ojc/workplace2/splatad_pair/tools/run_rigid_dataset_pipeline.py:106`、`:153`、`:282` | `--queue` 接收已有冻结 input_spec 的队列，依次准备、渲染、保存。 | 发布 groups 不是旧 queue；应从固定模板建立新任务适配层，不能直接重启旧队列。 |
| `/mnt/ojc/workplace2/splatad_pair/tools/run_prepared_asset_pilots.py:25`、`:43` | 最终调用 `render_object_subsets_v9.py`；通过 `CUDA_VISIBLE_DEVICES` 设置 GPU。 | 可复用调度逻辑，但新任务必须显式选择适配后的 renderer。此脚本只允许原 v8/v9 名称，使用新 renderer 需同步适配该允许列表。 |
| `/mnt/ojc/workplace2/splatad_pair/tools/batched_singleframe_execution.py:18`、`:36`、`:113` | 同 scene/captures/raw 的 2–10 个独立时刻可合并一次模型加载。 | 新任务按 scene＋checkpoint 分批，复用模型加载；不要混合不同模型保存点。 |
| `/mnt/ojc/workplace2/splatad_pair/tools/prepare_reviewed_rigid_clip.py:15`、`:106` | 从旧 source review 和 input_spec 重新准备 plans，并生成 manifest。 | 本任务已有冻结 plan，应优先直接复用发布模板与原 motion，而非重新运行对象筛选／姿态拟合。 |

旧调度参数中，`run_rigid_dataset_pipeline.py:282–288` 默认 `--maximum-workers 1`、`--minimum-free-gpu-mib 30000`；可指定 `--shared-gpus`、`--render-batch-size`、`--batch-save`。这些是原程序默认值，不是此次已完成的资源调度承诺。

`run_prepared_asset_pilots.py:43–47` 的生产调用明确传入 `--additional-subsets 0`、`--local-edit-envelope` 和队列给出的磁盘余量。底层 renderer 的裸默认值则是 `--additional-subsets 8`、`--minimum-free-gib 160`（`render_object_subsets_v9.py:147–156`），新适配层必须显式传入 **0** 和 **5 GiB**，不能误用裸默认值。完整六相机成员组合不能被随机拆分。

## 2. 中间 checkpoint 必须显式适配

### 2.1 现 renderer 硬编码 30000 步

`/mnt/ojc/workplace2/splatad_pair/tools/render_object_subsets_v9.py:213–217`：

```python
checkpoint = Path(meta['checkpoint'])
config_path = checkpoint.parent.parent / 'config.yml'
saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
if saved['step'] != 30000:
    raise ValueError('Require completed 30000-step reconstruction')
```

新任务要在独立适配代码中接受明确选定的真实训练步数，记录 checkpoint SHA、原始 step、config SHA 和来源 run。不能通过伪造 `saved['step']` 绕过限制。原正式流水线保持原有语义。

`/mnt/ojc/workplace2/splatad_pair/native.py:10–55` 的 `load_model(state, config, step, device)` 本身接受真实 step，并严格加载高斯、动态 actor、RGB CNN、appearance embedding 和速度优化器。`native.py:15–16` 拒绝 `use_camopt_in_eval` 的模型；若实际保存点启用了相机优化，需要准确适配，不能跳过几何校验。

### 2.2 probe 当前总是选择最后保存点

`/mnt/ojc/workplace2/splatad_pair/tools/probe_native.py:37` 当前执行：

```python
ckpt = max((args.run / 'nerfstudio_models').glob('step-*.ckpt'))
```

原 CLI 没有 `--checkpoint` 参数。新任务必须增加明确选点方式，否则即使修改了输出路径，也可能重新选择最终模型。

## 3. 缓存与 actor 注册限制

`/mnt/ojc/workplace2/splatad_pair/tools/probe_native.py:41–79` 将 checkpoint、config、parser、官方元数据及源码身份纳入 fingerprint；缓存包含：

- `result`：checkpoint、step、scene、actor 身份、训练坐标变换、时间偏移、各 actor 时间区间和 Gaussian 数。
- `cameras`、`images`、`rows`：真实相机参数、图像路径、精确曝光元数据。
- `groups`、`capture_groups`：六相机曝光组合。

不同 checkpoint 使用独立缓存与输出目录。可以复用官方物理相机数据的生成结果，但必须验证它与所选模型的坐标系、时间偏移及 actor 注册一致；不能只改旧缓存里的 checkpoint 字符串冒充新缓存。

`/mnt/ojc/workplace2/splatad_pair/tools/render_object_subsets_v9.py:220–233` 会从新权重恢复 actor UUID 与顺序、坐标系和时间偏移，核对缓存，并按新模型重新计算每个 actor 的 Gaussian 数。`native.py:59–86` 依据这些 actor ID 移除原物体，没有 Gaussian 的 actor 会报错。

不少当前样本来自 `registration03/registration_models` 下的独立模型训练。这是此前为对象所有权注册建立的模型来源，不是随便一个相同 scene 名字的模型。`/mnt/ojc/workplace2/splatad_pair/tools/launch_supplement_registration_pilots.py:55–65` 明确创建独立 registration model，并传入注册后的 prepared 数据进行训练。

因此，应首先沿源模板对应的原 run 搜索中间 checkpoint；不能拿相同 scene 的另一个、缺少对应 actor 的模型顶替。资产、官方物理对象身份、轨迹与 plan 可以沿用，但 actor UUID、尺寸、时间、训练坐标系、所有权注册必须成立。缺少兼容保存点应记录为待处理原因，而不是重新挑对象或缩小组合。

## 4. 从当前发布版本找回现成 plan 与 motion

`/mnt/ojc/workplace2/dataset/new/current/metadata/groups.jsonl` 提供完整成员及发布版 plan 路径；各场景的 `metadata/evidence/<scene>.json` 提供原 scene manifest、checkpoint 和哈希。原 manifest 的 `bundles[].members[]` 中有 `plan`、`motion` 目录及 kind。应按完整六曝光、成员集合及 plan SHA 精确匹配，而非依赖目录顺序或只匹配 scene。

已核实 scene-0002 的源证据：

- 发布证据：`/mnt/ojc/workplace2/dataset/new/current/metadata/evidence/scene-0002.json`。
- captures：`/mnt/ojc/workplace2/splatad_pair/experiments/full_frame_20261124/consolidated_preparation_20261128/multiobject_rebuild_v1/manual_screening_20261129/full_timelines/handoff_resume_20261130/registration03/ownership/scene-0002/native.captures.pt`。
- checkpoint：`/mnt/ojc/workplace2/splatad_pair/experiments/full_frame_20261124/consolidated_preparation_20261128/multiobject_rebuild_v1/manual_screening_20261129/full_timelines/handoff_resume_20261130/registration03/registration_models/scene-0002/splatad/reconstruction/nerfstudio_models/step-000030000.ckpt`。
- 原始 nuScenes：`/mnt/public_data/nuScenes`。

`/mnt/ojc/workplace2/splatad_pair/tools/render_object_subsets_v9.py:70–102` 已有复用完整性检查：plan SHA 必须等于 motion manifest 绑定值；motion 覆盖六路相机；各曝光时间、asset_frame、payload SHA 必须一致。已有 plan 里的 `world_from_native` 实际包含已确定的资产放置变换，应原样冻结，不重新拟合。

若资产在另一个对话中迁移，应通过资产 ID 与已有哈希解析新位置，并在新任务独立清单中记录路径映射。不要重新生成资产，不改写源发布计划或共享 payload。

## 5. 新模型必须重算的部分与背景质量保持

`/mnt/ojc/workplace2/splatad_pair/tools/render_object_subsets_v9.py:335–448` 的实际顺序：

1. 用当前 checkpoint 渲染未经编辑的 `target`。
2. 从该模型重算原 actor 的 alpha，并移除指定成员。
3. 渲染移除后的背景，获取当前场景投影。
4. 按冻结 plan 的物理位置载入现有 motion payload，联合计算所有资产与场景的深度顺序、透明度、实例可见性。
5. 合成 `input`，输出新的 alpha/mask，并恢复原模型验证 target 不变。

颜色、深度、场景投影、原 actor alpha、遮挡后 alpha 和最终图像必须来自新 checkpoint。不能把旧 input/target/mask 复制改名当作新训练阶段结果，也不能只替换二维背景后沿用旧遮挡。

**源码确认当前 v9 的局部保护不会把低质量背景替换为 GT。** `target` 在 `:339` 来自该 checkpoint；`:366–368` 的局部背景保护是：

```python
background = model.get_camera_outputs(camera)['rgb']
background = background * envelope[..., None] + target * (1 - envelope[..., None])
```

GT 仅在 `:462–463` 从对应真实曝光原图独立读取和保存。当前已读 v9 路径没有 GT 背景替换、GT 颜色匹配或重建去伪影处理。保留这项语义，新的 input 才会同时含有低质量重建背景和插入问题。

模型自身的 RGB CNN 属于该 checkpoint 的重建输出，照常使用。源码 `:519–520` 也记录了当前联合合成的实际定义：高斯中心深度与透明度排序，外部 RGB 叠加 native CNN 背景仍有近似性；这正是继承现有流程，而不是引入另一套合成方法。

## 6. 完整组合、时序与自动检查

`/mnt/ojc/workplace2/splatad_pair/tools/render_object_subsets_v9.py:32–40`：当 `temporal_contract_version == 2` 或 `independent_capture_contracts == True` 时，成员可见性不满足要求会暂存整个 capture，禁止自动用较小子集替换原组合。`:490–510` 实现相应暂存。

新模板 manifest 必须保留这一冻结成员语义。不同 checkpoint 的同一物理时刻是明确标记的不同质量变体，变体身份必须包含 checkpoint；每个变体内部仍只保留原来的一个完整组合。

`/mnt/ojc/workplace2/splatad_pair/tools/audit_subset_locality.py:66` 支持 `final_input_only=True`；`:96–99` 核对 checkpoint/cache/config 身份，`:188–197` 核对 GT 与原始像素。`:250–252` 明确记录 `target_blur_rejected=False`。可以复用完整性检查，不应把刻意保留的较差重建质量当作自动淘汰依据。

既有时序窗口使用发布模板的顺序与成员绑定。renderer 内部可生成自己的 temporal ID，但交付必须另存 `source_window_id`、`source_group_id` 和新变体映射，以精确保留原 1–10 帧关系。同一条变体序列固定使用同一 scene checkpoint。

## 7. 独立发布，保护源数据

`/mnt/ojc/workplace2/splatad_pair/tools/save_completed_rigid_clip.py:139–140` 要求同场景追加的数据具有相同 checkpoint/config 哈希。不同训练阶段不能追加到原场景合集中。

同文件 `:26–38` 的旧增量发布还要求已经存在 published baseline；原 `save()` 并不是任意空目录的首次发布器。新任务需要独立初始化发布状态或独立导出适配，不能拿原生产历史冒充新的 baseline。

`/mnt/ojc/workplace2/splatad_pair/tools/publish_production_dataset.py:496–498` 会替换所指定 output 根目录的 `current`。所有新任务 queue、dataset、production、ledger、缓存和输出均必须指向新任务目录。禁止指向 `dataset/new`、`dataset/old` 或其旧兼容链接。原 current、所有历史版本、原资产和既有任务队列只读。

## 8. 适配完成后参考的调用形态

以下只展示参数结构，使用不可直接执行的占位符；没有提供可误启动原生产队列的命令。新任务完成选点和接口适配后，才填入实际路径：

```text
工作目录：/mnt/ojc/workplace2/splatad_pair
Python：/mnt/ojc/miniconda3/envs/nuscenes_localization_v2_splatad/bin/python
PYTHONPATH：/mnt/ojc/workplace2/splatad_pair/experiments/full_frame_20261124/source:/mnt/ojc/workplace2/splatad_pair
CUDA_VISIBLE_DEVICES：本轮选定的一张物理卡

<新任务适配后的 renderer.py>
  --manifest <新 checkpoint 绑定的新 manifest.json>
  --output <新任务独立输出目录>
  --source /mnt/ojc/workplace2/splatad_pair/experiments/full_frame_20261124/source
  --hasim /mnt/ojc/workplace1/Hasim_trajectory_assets
  --additional-subsets 0
  --minimum-free-gib 5
  --local-edit-envelope
```

CPU 预检模式来自旧 renderer 的 `--validate-only`。它不加载 CUDA 模型，但会导入渲染相关依赖并读取 checkpoint；适配后的运行环境仍需核实。当前文档没有宣称中间保存点的 GPU 渲染已验证。
