# WaveletFusion

**双分支小波记忆选股** · A PyTorch implementation of dual-branch wavelet memory for cross-sectional stock ranking.

同一只股票可以长期上涨、近期放缓。模型把不同时间尺度上的整体涨跌和速度变化分别打分，再用历史记忆调整两路权重。每个市场单独训练、计算反馈并分配目标持仓。

## 运行合成示例

使用 Python 3.10 或更高版本。依赖为 PyTorch、NumPy 和 SciPy。可以在新虚拟环境中执行以下命令。

```bash
git clone https://github.com/xuyuanyuanyuan/WaveletFusion.git
cd WaveletFusion
python -m pip install -e .
python demo.py
python -m unittest discover -s tests -v
```

[demo.py](demo.py) 在 CPU 上生成 600 个交易日、72 只模拟股票。它依次构造训练目标、训练三个随机种子、计算最后 20 个信号日的排名，并求出最后一天的目标持仓。示例为节省时间只训练一轮。它不联网获取行情，不下单。

## 从价格到持仓

| 环节 | 方法 | 代码 |
| --- | --- | --- |
| 多尺度分解 | 比较两段相邻、等长的累计对数收益。和表示趋势，后段减前段表示细节。半窗遍历 1 到 120 日，按对数距离平滑为 16 个重叠尺度组。 | [features.py](wavelet_fusion/features.py) |
| 双分支记忆 | 每组用 96 个观测汇总特征与变化强度。网络为趋势和细节分别调整尺度权重，两路分数在股票池内各自标准化后相加。 | [model.py](wavelet_fusion/model.py) |
| 训练和合并 | 用 5 日、20 日的收益排序残差和 5 日风险训练。先合并三个种子的个股分数并标准化，再进入同一个账户的校正流程。 | [pipeline.py](wavelet_fusion/pipeline.py) |
| 延迟反馈 | 已结算的收益排名用来更新价格交互、价量交互两类信号的权重。平滑率为 2/43，每天至少需要 60 个可用标签。 | [feedback.py](wavelet_fusion/feedback.py) |
| 背景与市场开关 | 核心分数为 0.75 倍个股分数减去 0.25 倍反馈分数。加入滞后动量、下行风险、同行风险与成交活跃度。按本池市场广度和高低贝塔股票的相对表现切换排序方向与目标贝塔。 | [portfolio.py](wavelet_fusion/portfolio.py) |
| 目标持仓 | 以每单位分数 12 基点形成优化输入，考虑持仓集中度、交易成本、换仓和平衡市场风险的代价。求解只做多、总权重为 1 的目标组合。 | [optimizer.py](wavelet_fusion/optimizer.py) |

### 权重如何变化

设两段收益为 R₁、R₂，波动调整后的趋势和细节分别为 T、D。即便两段之和相同，交换顺序也会改变 D 的符号。每个半窗先计算强度 `log(1 + D²)`，再按尺度组聚合。

```text
age_weight(j) = ((j + 1)^α − j^α) / 96^α       j = 0 … 95
branch_weights = softmax(2 × energy_memory + 0.5 × network_correction)
```

j = 0 对应最新观测。每个模型学习一个 α，范围为 0.5 到 1。部署时 α 固定，两路的 16 个尺度权重仍因股票和日期而异。训练时使用网络的原始读出，部署时使用带强度记忆的读出，见 [score](wavelet_fusion/model.py)。

## 接入自己的数据

用按交易日升序、按证券列对齐的 NumPy 数组替换示例中的 `synthetic_panel()`。D 表示交易日数，N 表示股票数。股票池和行业应使用信号当时可见的记录。

| 输入 | 形状与含义 |
| --- | --- |
| `returns` | [D, N] 有限的日简单总收益率，以小数表示。缺失和停牌按数据源的因果规则预处理。 |
| `amount` | [D, N] 每日成交额。缺失时仅向前填充。 |
| `live`、`valid` | [D, N] 布尔数组，分别表示行情可观测、当日可参与选股。 |
| `index_total` | [D] 正数的市场全收益指数水平。 |
| `industry` | [D, N] 当期行业编号，负数表示未知。 |
| `open_returns` | [D, N] 第 i 行为开盘 i 到开盘 i+1 的简单收益率。不可用观测及最后一行填 NaN。 |

**时间约定**　信号日在 t 日收盘，最早执行日在 t+1 日开盘。个股小波最新输入截至 t−5 日，市场开关可以使用 t 日收盘信息。决策日 t 对应的 5 日收益要到 t+6 日开盘才结算。传给 `predict` 的 `forward5` 按决策日存放，函数内部会延迟使用。训练时将 `cutoff` 设为允许观察到的最后一个开盘日下标，确保所有训练目标在评估开始前结算。

- `make_features` 和 `predict` 使用左闭右开的 `[start, stop)`。前者最早从下标 339 开始。后者至少从 440 开始，建议从 560 或更晚开始，以保留完整的 220 日反馈预热。增量推理时保持起点一致。
- `forward_returns_from_open` 使用复利。若现金分红保留到卖出时再结算，用 `forward_returns_from_prices` 传入日内、隔夜价格倍数和现金分红比例。把生成的 5 日和 20 日标签以 `forward_returns={5: y5, 20: y20}` 传给 `make_targets`，并把 `y5` 传给 `predict`。
- `fit` 默认训练 4 轮，批量为 20 只股票，使用 AdamW。通过 `WaveletGate.from_npz(path)` 可加载匹配的数值型模型参数。保存时可用 `np.savez(path, **{k: v.cpu().numpy() for k, v in model.state_dict().items()})`。
- `predict(..., return_weights=True)` 返回按日期排布的个股分数、反馈、校正分、带方向的排名、目标贝塔、优化输入和形状为 `[T, N, 2, 16]` 的权重。两路顺序依次为趋势和细节。对无效股票应使用 `valid` 屏蔽。
- `target_weights` 接收当日有效股票的预期收益输入、贝塔和已有持仓占净值的比例。单股上限为原持仓与 2% 中的较大者。空仓起步至少需要 50 只有效股票。目标贝塔为软约束，取 0 时仍可持有股票。交易成本参数默认为买卖各 15 基点，额外卖出税费由调用方传入。

## 范围与验证

本仓库发布模型、训练逻辑、反馈和目标组合求解。行情、历史成分、已训练权重、交易所撮合、整手约束、现金结算、退池事件和历史回测结果不随代码分发。目标持仓与实际成交存在差异。合成示例用于检查计算流程，不能用于推断真实收益。

[测试](tests/test_core.py)覆盖输入滞后、标签结算、现金分红、训练梯度、权重归一化、改变未来数据后的历史输出和组合约束。
