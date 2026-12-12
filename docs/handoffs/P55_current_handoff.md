# P55 三折折外预测实验交接（Grouped OOF Handoff）

2026-12-13 · `experiment/train12-oof-gates` · 当前状态为准备完成（Prepared），尚未训练。唯一指导为 [P54 实验计划](../superpowers/plans/P54_train12_oof.md)。旧 P01、P02 仅存于历史归档。旧选择阶段（Select）模型不作为训练输入。

## 进度与下一步（Status and Next Step）

- T1、T2 已执行。见 [P56 验收与复审](../../reports/P56_preparation.md) 和[机器可读摘要](../../reports/P56_preparation.json)。R1 首轮指出的问题已修复，三项独立复审均通过（PASS，代码版本 `d0edeac`）。没有建立折外教师、校准门控、验证前向或评分。
- 本地目录为 `D:/work/26.7.14_kaggle/_train12_oof_gates`，历史目录联接 `D:/work/2026.7.14_kaggle` 需指向同一项目。旧工作树只读。使用 [P54 配置](../../configs/experiments/p54_oof.json) 和[折表](../../metadata/splits/P54_train12_folds.json)。完整准备产物在本机 `outputs/p54_train12_oof_v1/`，不进 Git。
- 下一项为 T3 轻量折外目标（Out-of-Fold Targets）。先验证准备摘要和工作盘的可用空间。只传递受限批次，不把调度器（Dispatcher）、物理容器、全量训练标签或支持统计表给模型。T3 不包含大模型训练。T4 前另过 R2 和磁盘预算检查。
- 训练用户分层已经锁定。25 类仅 user1 有 3 条，A 的折外教师对它没有正例。保留 40 列及全部行，缺支持只屏蔽相应监督项。user6、user7 在 T7 前不做前向，T8 独立评分。严禁读取 final4、旧预测或旧门控。
- 旧 P12 的 ABC→V 复用例外没有启用。旧权重、像素和原始文件不做拷贝、不原位修改、不清理。串行训练的预计峰值加预留量为 31.33 GiB，准备时 D 盘空闲 20.55 GiB，估算缺口 10.78 GiB。
