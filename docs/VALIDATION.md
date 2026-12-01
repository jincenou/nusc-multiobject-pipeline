# 本次整理验证（2026-12-01 UTC）

- 导入 358 个源码／测试文件，来源 SHA256 记录于 source_snapshot.json。
- Python 语法检查通过。
- 标准库跨服务器 bootstrap 创建运行副本、生成路径映射回执以及拒绝覆盖已有目录的检查通过。
- 使用原场景环境运行 test_delta_subsets、test_batched_singleframe_execution、test_rigid_temporal_v2：27 passed。
- 默认系统 Python 没有 pytest；验证使用原场景 Conda 环境，没有安装或更改依赖。
- 未进行新服务器 GPU 全流程复测，未重新生成数据或资产。

运行副本和资源配置不进入版本控制；源数据、权重和资产未上传。
