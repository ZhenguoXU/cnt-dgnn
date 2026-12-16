# 配对鲁棒性和桥接实验

[返回首页](README.md) · [基础操作](QUICKSTART.md) · [训练与评估源码](src/cnt_dgnn/study.py)

另见[全机构邮件网络的两种缺失实验](PAPER_REPRODUCTION.md)。该实验使用独立的输入配置、检查点与数值基准。

## 1. 准备数据

标准 CSV 包含 `source,target,time` 和可选的 `value`。时间须为有限数值。`--format snap` 读取空白分隔的三列整数节点 ID 与秒级时间，支持 gzip。剔除原始 SNAP 自环，按时间排序，默认一天为一个时间单位。`--limit` 会保留边界处同一时刻的全部记录。`--negative novel` 可选用优先排除历史邻居的旧采样策略。

按时间取 Email-Eu-core-temporal 部门 3 的前 420 条非自环交互，65 个节点，训练、验证、测试分别包含 275、57、88 条事件。

## 2. 在仓库根目录运行

按首页安装依赖。`--out` 必须指向新目录。若只需要验证安装与训练链路，直接运行首页的内置算例即可。

```bash
python -m cnt_dgnn.research --format snap --limit 420 --input data/email-Eu-core-temporal-Dept3.txt.gz --epochs 6 --seeds 7 19 42 --out outputs/case
python -m cnt_dgnn.research --out outputs/case --input data/email-Eu-core-temporal-Dept3.txt.gz --verify
```

训练时传入的数据文件必须在复验时原样提供。若文件与本仓库中记录的输入逐字节相同，可在第二条命令末尾加 `--reference benchmarks/case.json`。压缩头或 Excel 元数据改变也会影响输入指纹。自备等价数据可以使用自己的报告和检查点复验。

## 3. 训练与评估协议

1. 节点词表固定。按不同时间戳分成 65% 训练、15% 验证和 20% 测试。同一时间组先统一评分，再将同一节点收到的更新取均值写回。默认负样本排除源和该时刻的全部真实目标，允许过去交互过的节点。
2. 从同样的 SFMA 掩码和模型权重开始。两组都用余弦课程逐步提高邻居屏蔽率，联合优化历史度加权二分类和两视图概率一致性。演化组在预热后按权重幅度剪枝并根据列度再生，同时清理被剪连接的 Adam 状态。固定组保持初始掩码。
3. 只在预热后按验证 AP 选择检查点。每次评估先清空记忆和图，回放训练及验证历史。测试事件在线评分后写入，两组始终共享同一批测试查询和负样本。额外报告是否见过该有向边的简单基线。
4. 逐次删去历史的 0%、25%、50%、75%，每次重复使用嵌套删除位置。另测时间戳扰动后重新排序，以及每层屏蔽 25% 最大绝对值权重或等量随机权重。各次权重扰动前恢复完整模型。默认两次随机试验，`--trials` 可增加重复数。
5. 对每个至少有两次测试交互的源节点，计算对应删除曲线相对完整历史 AP 的归一化梯形面积。使用训练图上的度与两跳邻居数计算 Spearman 相关。少于五个有效节点或统计量恒定时返回 `null`。同时报告 SFMA 内部权重度的变异系数。

## 4. 读取结果

| 文件 | 内容 |
| --- | --- |
| `outputs/case/report.json` | 配置、版本、输入指纹、训练历史、逐种子指标、汇总统计与权重校验值 |
| `outputs/case/seed-7.pt` 等 | 用于恢复评估状态的检查点，未包含优化器续训进度 |
| [benchmarks/case.json](benchmarks/case.json) | 本次实际数据的配置与逐种子指标 |
| [benchmarks/reference.json](benchmarks/reference.json) | 无外部输入文件的四轮数值基准 |

`--verify` 从本地报告读取配置，不重新训练。在 CPU 上以单线程和固定种子重建数据，校验权重文件的 SHA-256，然后逐字段比较重新计算出的评估结果。只加载本机生成或已确认可信的检查点。

`--reference` 还会检查每个种子的指标和汇总值。浮点数使用相对容差 `1e-5` 和绝对容差 `1e-6`。不同硬件、数学库或排序并列处理可能导致偏差。单次权重复验通过只证明本地评估可重放。独立重训后再通过数值基准，才能确认当前环境复现了对应结果。

## 5. 检查代码

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

[持续集成](.github/workflows/test.yml) 在 Linux CPU 上执行上述检查、单模型示例和两种子短训练，并在独立进程中验证权重。持续集成不需要访问实际研究数据。
