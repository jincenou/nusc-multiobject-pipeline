# nuScenes Multi-object Pipeline

用于构建 **nuScenes 刚体多对象原位回插数据集**：从真实图像挑选对象，生成并绑定对象资产，再把多个资产联合放回原场景，在同一真实曝光下保存六相机输入与实拍 GT。支持单帧、1–10 帧真实时序，以及复用相同模板制作不同 SplatAD 重建阶段的数据。

本仓库整理自已经完成的首批 50 场景工程。保存实际生产源码、配置入口及使用说明；数据、资产、模型和环境需要单独迁移。**原生产流程已有实际数据；本次仓库整理完成 CPU 检查，尚未在另一台服务器进行完整 GPU 复跑。中间 checkpoint 路线仍需按文档适配。**

## 1. 最终要得到什么

同一条相机曝光保存四类文件：

|文件|含义|
|---|---|
|input|移除原对象并联合插入已有资产后的输入图|
|gt|同一真实时刻、同一相机的 nuScenes 实拍图，主要监督|
|target|同一场景模型未经编辑的重建参考|
|mask|插入对象在遮挡后可见的 alpha，不是人工 GT 分割|

主要训练关系是 **input → gt**。没有看见插入对象的相机仍保留，确保完整六相机上下文。六路相机曝光并非严格同步，必须使用各自真实时间。图像保持完整 1600×900。

一组可以联合插入两个或更多刚体对象；对象数按整组六相机统计，不要求每张图都能看到所有对象。时序保持同一对象身份、资产和组合，按真实时间排列，不补帧、不伪造固定 FPS。

## 2. 已有成果与本次任务的边界

首批范围为 50 场景、10,708 个时刻。现有正式合集输出覆盖 34 场景，包含 2,932 六相机组、16,248 条去重相机 pair；其中 2,793 组为本轮新生成，139 组为历史保留。本轮有 744 段 2–10 帧序列，覆盖 2,456 个时刻，另有 337 单帧。

用于再次生成较差重建对应版本的刚体模板为 **2,925 组**：2,793 本轮＋132 历史刚体多对象组，排除 7 个历史单人体组。7,734 份插入计划已有对应 motion，不需要重做绑定。源数据和这些模板未上传到 GitHub。

每个模板要复用原曝光、GT、成员、资产、物理姿态和时序；新的 checkpoint 需要重算背景、原对象移除、深度、遮挡及 mask。查到的 34 个源 run 当前只保留 30k 终态。先查中间权重备份，缺失时在独立 run 补齐早期模型。不能把终态加模糊或改名伪装成中间训练结果。

## 3. 仓库怎么读

```text
pipeline.py                         跨服务器配置、源码运行副本、检查与调度入口
config/server.example.json          服务器路径和 GPU 配置
config/tested_environment.json      历史实测依赖版本，不是完整环境锁
native.py、capture_groups.py 等      场景模型、曝光及合成核心模块
tools/                              实际生产脚本及其辅助依赖
tests/                              原工程的自动化测试
experiments/full_frame_20261124/code/ 场景训练与探测代码
docs/PIPELINE.md                     各阶段输入、输出和代码入口
docs/checkpoint_adaptation.md        中间保存点必须修改的位置
docs/source_snapshot.json            源码导入时的逐文件 SHA256
```

先读本 README，再读 [流程与入口](docs/PIPELINE.md)。只有要生成中间重建版本时，继续读 [checkpoint 适配说明](docs/checkpoint_adaptation.md)。历史辅助脚本保留是为了依赖闭合，不需要逐一运行；尤其不要启动旧队列或清理脚本。

## 4. 跨服务器准备

以下终端命令在仓库根目录执行。首先获取代码：

```bash
git clone https://github.com/jincenou/nusc-multiobject-pipeline.git
cd nusc-multiobject-pipeline
cp config/server.example.json config/local.json
mkdir -p resources outputs
```

将资源放入默认目录，或在 `config/local.json` 的 paths 字段填写新服务器已有位置：

|默认目录|需要迁移的东西|
|---|---|
|resources/nuScenes|有使用权限的 nuScenes 原始数据与 metadata|
|resources/neurad-studio|源工程使用的 SplatAD/NeuRAD 代码及本地改动|
|resources/Hasim_trajectory_assets|实际资产渲染适配器与其依赖|
|resources/generated_asset_library|已有资产实体及身份对应记录|
|resources/workplace2|需要复用的场景数据、模型、plans、motion、生产证据目录树|
|resources/workplace1|旧绑定引用的依赖树；只迁移被引用的内容|
|resources/queue.json|已冻结且路径闭合的生产队列，不是 groups.jsonl|

这些是资源约定，空目录不等于资源准备完成。最省事的迁移方式是保持原生产资源的相对目录结构，并用配置映射到新根。原资产路径变化时按身份与哈希找回同一资产，不重新生成。

### 环境

优先迁移原可用 Conda 环境，或按 `config/tested_environment.json` 在新服务器重建并安装对应 CUDA 扩展。核心历史环境是 Torch 2.0.1+cu118、NumPy 1.24.4、nuScenes devkit 1.2.0；SplatAD rasterizer 与 HaSim 是额外编译依赖。资产生成可能使用独立环境，不能只安装一个 pip 包就获得全部能力。

配置的 `python` 字段应指向已验证的场景环境 Python。先确认环境身份：

```bash
which python
python -c 'import sys; print(sys.prefix)'
python -m pip --version
python -c 'import torch, numpy; print(torch.__version__, numpy.__version__, torch.cuda.is_available())'
```

在原服务器导出环境可用 `conda env export --no-builds`；迁移前移除导出文件中的原机器 prefix，保留 CUDA 扩展的源代码版本和构建记录。环境快照中的 commit 不能替代未提交的上游改动。仓库不捏造未经验证的完整安装锁。

### 创建独立运行副本

```bash
python pipeline.py --config config/local.json prepare
python pipeline.py --config config/local.json doctor
```

`prepare` 将生产源码写入默认 `runtime/pipeline`，按配置替换已知原服务器资源前缀，并生成 `portability_receipt.json`。不会改原代码、数据、资产或发布索引；已有运行目录会拒绝覆盖。`doctor` 检查关键资源是否存在，缺失时非零退出。目录存在不等于环境或权重已经通过 GPU 验证。

**已签名的旧 JSON/plan/motion 文件不能直接全局替换路径后继续冒用旧 SHA。** 可以保持兼容挂载，也可以生成派生 manifest 并重算关联 SHA，记录 source_plan_sha256。源码前缀映射只解决源码路径，不自动修复迁移资源中的所有签名依赖。新服务器跑队列前，必须完成资源引用闭合。

## 5. 怎么运行生产

### 已经有资产和完整组合

这是复用当前数据最快的路径。准备好冻结 queue 后，先只检查：

```bash
python pipeline.py --config config/local.json validate
```

通过后应报告验证的 frozen rigid windows 数量，不能把零任务当作全量成功。确认输出根属于本次新任务后运行：

```bash
python pipeline.py --config config/local.json run
```

调度器执行准备、联合渲染、核验和保存，写状态及每阶段日志。默认一个 worker、一张配置 GPU，显存门槛为 30,000 MiB；根据模型实际峰值调整配置，不以 OOM 试探并发。发布会更新指定输出根的 current，因此新任务不得把输出指向旧正式数据目录。

### 从新场景或新对象开始

依次准备原始 GT 候选、源对象筛选记录、资产输入包、生成队列、绑定和冻结组合，具体脚本及输入输出见 [PIPELINE.md](docs/PIPELINE.md)。各脚本接受的参数以 `--help` 和对应源码为准。不能把裸 nuScenes 路径直接传给生产 queue。

对象身份按官方 instance token 归并，同一物理对象只生成一次资产。每时刻保留一个完整组合，至少两个合格刚体；单帧可直接生产，能组成时序的再保留原 1–10 帧窗口。不要求整条时间轴质量通过，也不恢复“每实例累计只能 10 帧”的旧限制。

### 中间训练保存点

当前生产 renderer 明确要求 30k，probe 默认选择最大 checkpoint。中间点必须先按适配文档支持显式 checkpoint、真实 step、独立 cache 和阶段输出；`run` 命令不会自动实现这些改造。两个差背景 demo 使用的是效果较差的 30k 终态，不能当作中途权重存在的证明。

## 6. 自动检查与输出读取

每批核对六路完整性、真实曝光、成员与资产身份、GT 一致性、图像尺寸、文件哈希、遮挡及 alpha。自动检查后保存，少量随机抽查；问题样本登记暂存，不反复生成或无止境修复。

```text
outputs/<stage>/current/
├── train/{input,gt,target,mask}/
├── val/{input,gt,target,mask}/
└── metadata/{groups.jsonl,exposures.jsonl,edited_pairs.jsonl,...}
```

`groups.jsonl` 是完整六相机组，`exposures.jsonl` 是去重相机 pair。图像路径相对于版本根。六相机时序优先使用导出的 windows/sequences；单相机 temporal_sequences 不等于六相机窗口。按官方场景划分 train/val，不能随机拆相邻帧。

读数据的 Python 示例（版本根用当前输出）：

```python
from pathlib import Path
import json
root = Path('outputs/default/current')
with (root / 'metadata/exposures.jsonl').open() as f:
    pair = json.loads(next(f))
input_path = root / pair['files']['input']['path']
gt_path = root / pair['files']['gt']['path']
```

图片可能共享硬链接，训练增强不要原地写回。不同发布版本、训练阶段和原始曝光存在重叠，不能直接相加宣称独立样本数。

## 7. 常见问题

|现象|检查与处理|
|---|---|
|30k 限制报错|中间点需要适配 renderer，不能改 checkpoint 内的 step 欺骗检查|
|迁移后 SHA 不一致|检查是否改了 plan/manifest；生成带来源关系的派生记录并更新引用|
|同场景找不到 actor|核对模型是否来自同一注册 run；同名场景不保证 actor 所有权一致|
|OOM|减少并发、按 scene/checkpoint 合批加载，等待显存，别反复启动同一任务|
|背景模糊|中间点任务预期保留此信号；检查错位、无效模型和文件损坏，而不是自动替换成 GT|
|已有资产路径消失|查资产整理映射和 SHA，不重新生成对象|
|只产生部分图却显示进程退出|用期望 group×checkpoint 清单核对成功、暂存和缺失，退出码不是覆盖率|

## 8. 验证与后续复测

CPU 基础检查：

```bash
python -m compileall -q pipeline.py native.py tools
python pipeline.py --help
```

换服务器还需验证：资源引用闭合、CUDA 扩展可用、一个多对象六相机时刻、一条完整短序列、GT 与源一致、输出根隔离，以及中断恢复不会重复生成。GPU 正式复测完成前不能把 CPU 检查通过写成全流程复现成功。

原始数据、第三方代码和模型遵循各自授权；本仓库未附带它们，也未替第三方重新授予许可。
