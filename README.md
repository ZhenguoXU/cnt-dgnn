# CNT-DGNN · Robust temporal link prediction

同一组未来交互，在完整历史和缺失历史下能否得到相近的预测表现？用同一个动态图模型分别回放两段历史，比较平均精确率。

Evaluate dynamic link prediction under incomplete interaction histories.

[![CPU checks](https://github.com/chrisxu003/cnt-dgnn/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/cnt-dgnn/actions/workflows/test.yml)

## 快速运行

在仓库根目录使用 Python 3.11 虚拟环境。以下命令安装 CPU 版 PyTorch，运行示例并执行测试。无需下载研究数据或预训练权重。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m cnt_dgnn --input examples/events.csv --epochs 3 --missing 0.5
python -m pytest -q
```

## 事件流与实验设计

[示例 CSV](examples/events.csv) 使用 `source,target,time,value`。前三列必填。节点编号从 0 连续递增，至少 3 个节点、5 条事件。时间须非负且严格递增，单维边特征 `value` 默认为 1。节点集合预先给定，交互按有向事件处理。

- [动态图模型](src/cnt_dgnn/model.py) 从历史交互提取邻居记忆，经时间衰减、稀疏消息聚合和门控更新得到候选节点表示。
- [训练](src/cnt_dgnn/experiment.py) 使用前 70% 事件，对同一查询分别计算正常视图和随机屏蔽邻居视图，联合优化二分类损失与两者预测概率的均方差。示例使用固定稀疏连接掩码。
- [测试](src/cnt_dgnn/experiment.py) 先清空记忆和邻接，分别回放完整训练历史和随机删去一部分事件的历史。两次使用相同测试事件、相同的负样本和固定模型权重。每条事件先评分，再写入已观测的真实交互。

## 怎样读结果

示例的 20 条事件中，14 条用于训练，6 条用于在线测试。`--missing 0.5` 会从第二次回放的历史里删去 7 条。`full_history_ap` 与 `partial_history_ap` 分别是两次测试的平均精确率。`--missing 0` 可以检查两次回放结果是否相同。

每条真实交互搭配一个当时的替代目标，排除源节点和本次真实目标。替代目标仍可在其他时刻发生交互。缺失发生在评估回放阶段，训练时模型可以看到完整训练流。比较不同方法时需固定种子、查询、负样本和删除位置。

`--seed` 默认为 42。内置数据只演示评估协议。实际鲁棒性结论需要真实网络、多种缺失比例和多次重复。
