# WaveletFusion

**双分支小波记忆与双向时间交叉注意力** · A PyTorch implementation of multiscale stock ranking with signed wavelet details.

同一只股票可以长期上涨、近期放缓。模型把不同时间尺度上的整体涨跌和速度变化分别打分，再用历史记忆调整两路权重。每个市场单独训练、计算反馈并分配目标持仓。

## 论文数据与复核

[三池个股分数与 5 日、20 日收益](paper/README.md) · [表一逐日账户](paper/accounts/Table1_daily_net.csv) · [表二逐日账户](paper/accounts/Table2_daily_net.csv) · [基线与消融脚本](paper/research/README.md)

用 `python paper/verify.py` 可离线核验 20 个模型、三池 470,508 条有效个股日记录及两张表的 81 个年化值。运行验证只需 NumPy。公开面板使用池内编号，重训需另备原始行情和上游依赖。

## 运行合成示例

使用 Python 3.10 或更高版本。依赖为 PyTorch、NumPy 和 SciPy。可以在新虚拟环境中执行以下命令。

```bash
git clone https://github.com/xuyuanyuanyuan/WaveletFusion.git
cd WaveletFusion
python -m pip install -e .
python demo.py
python pace_demo.py
python -m unittest discover -s tests -v
```

[demo.py](demo.py) 在 CPU 上生成 600 个交易日、72 只模拟股票。它依次构造训练目标、训练三个随机种子、计算最后 20 个信号日的排名，并求出最后一天的目标持仓。示例为节省时间只训练一轮。它不联网获取行情，不下单。

## M2 怎样保留不同尺度的信息

同一段上涨可以在最近十天加速，同时在过去六十天放缓。每个决策日先把截至五个交易日前的相邻两段收益分成趋势 A 与有符号变化 D。两路都保留 16 个尺度，分别利用 96 个时点的记忆。M2 增加两个方向的时间检索。

1. 趋势的最新 16 维向量生成 8 维查询，在变化分支最近 20 个时点的 8 维键上计算注意力，用 16 维值向量修正趋势的尺度打分。
2. 变化分支以独立参数检索趋势历史。每个方向有 512 个训练参数，M2 合计 1,980 个。
3. 推理先从训练打分中移除全局偏好，再结合历史能量选尺度。每只股票每天得到两组尺度权重。训练期的回归头和风险头只参与学习。

在 [demo.py](demo.py) 中使用 `fit(..., variant="M2")`。原有 `fit(...)` 默认仍为 M1。新模型从数值型存档载入时使用 `TemporalGate.from_npz(path, variant="M2")`。训练与载入要指定相同的配置。调用 `model.time_weights(x)` 查看形状为 `[N,T,2,20]` 的日期权重，方向依次为 A 查 D、D 查 A，日期从早到晚。

| 需要验证的因素 | 训练时的 variant 或推理时的选项 |
| --- | --- |
| 时间检索方式 | `M1`、`M2mean`、`M2self`、`M2` 分别关闭检索、等权读取对方、检索自身、检索对方 |
| 趋势与变化分支 | `no_A`、`no_D` 同时移除相应输入、交互、交叉路径与输出。风险头和正则只用保留的分支 |
| 记忆、能量、交互、成交额变化 | `no_mem`、`no_energy`、`no_I`、`no_Q` |
| 检索方向 | `no_DtoA`、`no_AtoD` 分别关闭 A 查 D、D 查 A |
| 仅改变推理时的 D 输出 | `score` 和 `predict` 接受 `detail_readout`。可选 `"dynamic"`、`"off"`、`"equal"`、`"flip"`、`"magnitude"` 或 0 到 15 的整数。内部检索和 A 保持不变。幅度对照取各尺度 D 的绝对值，再按原来的权重汇总 |

## 从尺度权重读出实际窗口

传入合并种子后的权重，将高斯带还原到 1 至 120 天的候选半窗。每天可看股票池中位数，也可以只跟踪同一只股票在两个时点的变化。

```python
import numpy as np
from wavelet_fusion.pace import effective_half_width

# result = predict(..., return_weights=True)
half = effective_half_width(result["weights"], result["valid"])
detail = half[..., 1]
daily_median = np.nanmedian(detail, axis=1)
if len(detail) > 20:
    change = np.abs(detail[20:] - detail[:-20])
    change = change[np.isfinite(change)]
    if change.size:
        print(np.median(change), np.mean(change > 5))
```

输出维度为 [日期, 股票, 分支]。最后一维依次是趋势、变化，单位是每半段包含的交易日数。任一端不合格就排除该股票。平均半窗描述各尺度权重的重心，同一均值可以对应多种权重分布。

## 三类历史快慢检验

[pace_demo.py](pace_demo.py) 用合成数据比较普通多窗口收益、未平滑两段差、平滑后的 A、D 以及 D 的绝对值。五种表示都为 16 维。[pace.py](wavelet_fusion/pace.py) 在前后两半的累计对数价格上分别拟合直线。两段与总收益同号时，绝对斜率变大为加速。用训练日期拟合岭回归，按后续日期报告历史路径识别率。

* **同幅配对**在同一天匹配一只加速和一只减速的股票。累计对数收益最多相差 25 个基点，120 日波动尺度比不超过 1.20。
* **快慢切换**相隔五日比较两个 20 日窗口，要求两个判断都正确。
* **长短分歧**在 10 和 60 日总体方向一致、快慢相反时，分别判断两个窗口的斜率变化方向。

给 `evaluate_pace` 提供按日期排列的 `[T,N,16]` 特征、对应决策日下标以及训练行数。训练日可与测试日留有间隔，测试日须连续。使用 `x[:, 95:, :, 1].transpose(0, 1)` 读取变化向量。取共同名单时要求决策日与小波端点均有效。所有快慢标签只用于诊断，评估未来排名要另用结算后的开盘收益。

## 从价格到持仓

| 环节 | 方法 | 代码 |
| --- | --- | --- |
| 多尺度分解 | 比较两段相邻、等长的累计对数收益。和表示趋势，后段减前段表示细节。半窗遍历 1 到 120 日，按对数距离平滑为 16 个重叠尺度组。 | [features.py](wavelet_fusion/features.py) |
| 双分支记忆和检索 | 每组用 96 个观测汇总特征与变化强度。M2 双向检索 20 个时点后分别调整尺度权重，两路分数在股票池内各自标准化后相加。 | [model.py](wavelet_fusion/model.py) · [attention.py](wavelet_fusion/attention.py) |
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
| `index_total` | [D] 正数的市场全收益指数水平。须与研究时使用的全收益指数逐日对齐。替换为价格指数会改变下跌日划分及贝塔估计。 |
| `industry` | [D, N] 当期行业编号，负数表示未知。 |
| `open_returns` | [D, N] 第 i 行为开盘 i 到开盘 i+1 的简单收益率。不可用观测及最后一行填 NaN。 |

**时间约定**　信号日在 t 日收盘，最早执行日在 t+1 日开盘。个股小波最新输入截至 t−5 日，市场开关可以使用 t 日收盘信息。决策日 t 对应的 5 日收益要到 t+6 日开盘才结算。传给 `predict` 的 `forward5` 按决策日存放，函数内部会延迟使用。训练时将 `cutoff` 设为允许观察到的最后一个开盘日下标，确保所有训练目标在评估开始前结算。

- `make_features` 和 `predict` 使用左闭右开的 `[start, stop)`。前者最早从下标 339 开始。后者至少从 440 开始，建议从 560 或更晚开始，以保留完整的 220 日反馈预热。增量推理时保持起点一致。
- `forward_returns_from_open` 使用复利。若现金分红保留到卖出时再结算，用 `forward_returns_from_prices` 传入日内、隔夜价格倍数和现金分红比例。把生成的 5 日和 20 日标签以 `forward_returns={5: y5, 20: y20}` 传给 `make_targets`，并把 `y5` 传给 `predict`。
- `fit` 默认训练 4 轮，批量为 20 只股票，使用 AdamW。通过 `WaveletGate.from_npz(path)` 可加载匹配的数值型模型参数。保存时可用 `np.savez(path, **{k: v.cpu().numpy() for k, v in model.state_dict().items()})`。
- `predict(..., return_weights=True)` 返回按日期排布的个股分数、反馈、校正分、带方向的排名、目标贝塔、优化输入和形状为 `[T, N, 2, 16]` 的权重。两路顺序依次为趋势和细节。对无效股票应使用 `valid` 屏蔽。
- `target_weights` 接收当日有效股票的预期收益输入、贝塔和已有持仓占净值的比例。单股上限为原持仓与 2% 中的较大者。空仓起步至少需要 50 只有效股票。目标贝塔为软约束，取 0 时仍可持有股票。交易成本参数默认为买卖各 15 基点，额外卖出税费由调用方传入。

## 范围与验证

仓库包含模型训练、反馈、目标组合求解及论文实验的逐日结果。原始行情、真实股票代码对照、公司行动数据和已训练权重另行保管。目标持仓与实际成交存在差异。合成示例用于检查计算流程，不能用于推断真实收益。

[测试](tests/test_core.py)覆盖输入滞后、标签结算、现金分红、训练梯度、权重归一化、改变未来数据后的历史输出和组合约束。
