# 流程和代码入口

所有路径相对于准备后的 runtime/pipeline。tools 保留了生产模块及其历史辅助依赖，主流程按下表使用；文件存在不代表需要把全部脚本都运行一遍。清理、旧队列和旧示例不属于新任务入口。

|阶段|入口|输入 → 输出|
|---|---|---|
|原始 GT 与候选|assemble_full_timeline_candidates.py、index_fresh_native_opportunities.py|官方实例和六相机曝光 → 候选、身份映射|
|冻结源对象|freeze_rigid_source_decisions.py、build_fresh_source_inputs.py|source_review 与 cohort → 唯一物理对象输入包|
|生成资产|run_capacity_fresh_queue.py、fresh_generation_results.py|已准备 generation queue → 资产与生成状态|
|绑定|bind_fresh_asset_batch.py、prefill_frozen_rigid_plans.py|已有资产、原轨迹 → plan 与 motion|
|冻结组合|prepare_reviewed_rigid_clip.py|input_spec → 完整成员 manifest|
|批量生产|run_rigid_dataset_pipeline.py|冻结 queue → 联合回插、检查、保存|
|实际渲染|render_object_subsets_v9.py|checkpoint、cache、plan/motion → 六路 input/target/gt/mask|
|检查与发布|audit_subset_locality.py、save_completed_rigid_clip.py、publish_production_dataset.py|实际文件及证据 → 版本与 current|
|时序与报告|export_fresh_temporal_windows.py、report_fresh_scope_coverage.py|正式组与生产账本 → 1–10 帧窗口、覆盖报告|

## 复用已有数据的优先路径

读取正式 metadata/groups.jsonl 及 plans，保持 group、六路曝光、成员、资产、真实姿态和划分；以 source_group_id 对齐。已有 indexes/windows.jsonl / sequences.jsonl 直接复用。通过 scene evidence 的 manifest 找回 motion，按 plan SHA 与 motion manifest SHA 匹配。不要从头启动生成队列。

## 三种输入不能混用

1. 原始 nuScenes 和模型仅提供观测与场景，尚不是生成队列。
2. input_spec / queue 带筛选结果、资产绑定、完整组合和证据，是生产入口。
3. 发布 groups/exposures 是数据消费索引；回放前需要模板适配，不能直接传给 --queue。

## 中间训练模型

见 checkpoint_adaptation.md。现版本 v9 限制 30k，probe 默认最新点；新任务需要明确选点、独立 cache、真实 step 和独立发布账本。当前源码整理未把这项未来任务伪装成已完成。资产与物理模板保持不变，深度、遮挡、alpha 必须重算。
