# CNT-DGNN · Robust temporal link prediction

[![CPU checks](https://github.com/chrisxu003/cnt-dgnn/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/cnt-dgnn/actions/workflows/test.yml)

用相同的查询、种子与缺失位置比较固定稀疏拓扑和训练期间会重连的稀疏拓扑，同时检验权重扰动和历史缺失的不同影响。

Evaluate dynamic link prediction under incomplete interaction histories.

[核心模型](src/cnt_dgnn/model.py) · [实验实现](src/cnt_dgnn/study.py) · [复验指南](REPRODUCE.md) · [基础示例](QUICKSTART.md) · [关键测试](tests/test_bridge.py)

## 动态图消息聚合的拓扑与历史扰动

**Email-Eu-core-temporal 部门 3**

按时间取 Email-Eu-core-temporal 部门 3 的前 420 条非自环交互，65 个节点，训练、验证、测试分别包含 275、57、88 条事件。下表是当前实现的独立实验结果，训练 6 轮，使用 7、19、42 三个种子。数值为跨种子均值和总体标准差。

| 指标 | 均值 | 标准差 |
| --- | ---: | ---: |
| 演化拓扑 AP | 0.6591 | 0.0098 |
| 固定拓扑 AP | 0.6593 | 0.0100 |
| 历史边记忆 AP | 0.7933 | 0.0303 |
| 删除一半历史后的 AP | 0.6689 | 0.0209 |
| 演化拓扑 AP 保持率 | 1.0147 | 0.0187 |
| 固定拓扑 AP 保持率 | 1.0081 | 0.0099 |
| 时间扰动 AP | 0.6324 | 0.0321 |
| 随机权重移除 AP | 0.6519 | 0.0064 |
| 高幅值权重移除 AP | 0.6527 | 0.0178 |

两种拓扑的平均 AP 接近，历史边记忆在这个高重复率子集上的 AP 更高。保持率按每个种子先计算比值再求平均，部分大于 1 的结果意味着删除后样本排序有所改善。本次桥接分析涉及 17 个源节点，相关方向并不稳定。

[查看逐种子记录](benchmarks/case.json) · [数据要求与评估口径](REPRODUCE.md)

## 从安装到复验

在仓库根目录使用干净的 Python 3.11 虚拟环境。以下命令使用有同时事件的合成交互流，无需下载研究数据。四轮短训练用于检查数值可复现性。上表的实际数据实验另见[完整命令](REPRODUCE.md)。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m pytest -q
python -m cnt_dgnn.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m cnt_dgnn.research --out outputs/reference --verify
```

训练保存每个种子的模型与 `report.json`。最后一条命令在新进程中加载检查点，重新计算评估结果，发生偏差时以非零状态退出。要与已提交的[数值基准](benchmarks/reference.json)核对，可在最后一条命令末尾加 `--reference benchmarks/reference.json`。

## 研究范围

此处记录本仓库的评估协议和本次 CPU 实验。原始研究数据、历史权重与整套论文对照实验未随仓库分发。
