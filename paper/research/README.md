# 论文实验代码

研究脚本按原实验的目录关系整理。核验已发表格所需的逐日数值和脚本在[上一级目录](../README.md)。本目录面向有原始面板的研究者，重新训练需另备数据和上游模型。

## 模型与脚本的对应关系

| 模型或实验 | 入口 | 使用的结果 |
|---|---|---|
| RollingRidge、ICweighted、MarkovSwitching、MarkovRidge | [statistical.py](baselines/statistical.py)、[allocate.py](baselines/allocate.py) | 逐日系数乘当日因子暴露，再加入截距 |
| RidgeSource、RidgeAdapt | [adapt_ridge.py](baselines/adapt_ridge.py) | 同一交易日的因子与系数 |
| MLP、LSTM、Transformer、PatchTST、StockMixer | [temporal.py](baselines/temporal.py) | 学习型预测分数 |
| XGBoost | [tree_gpu.py](baselines/tree_gpu.py)、[xgb_night.py](baselines/xgb_night.py) | 学习型预测分数 |
| HireVAE、RSAP-DFM、PRISM-VQ | [factors_night.py](baselines/factors_night.py)、[适配代码](adapters/factor-baselines) | 学习型预测分数 |
| Kronos | [kronos_night.py](baselines/kronos_night.py) | 冻结模型读出 |
| TimeMixer、MultiWave、WaveDSTN | [fit.py](fusion/attn5/m2/scale_comparison/fit.py)、[multiscale.py](fusion/attn5/m2/scale_comparison/multiscale.py)、[wavedstn.py](fusion/attn5/m2/scale_comparison/wavedstn.py) | 使用 Alpha158 的日频回归适配 |
| WaveletFusion | [local_fit.py](fusion/attn5/local_fit.py)、[extensions.py](fusion/attn5/extensions.py)、[router.py](fusion/router.py) | 取 M2 的三种子预测均值并按当日股票池标准化 |
| 表一交易规则 | [16 个基线与 M2](fusion/attn5/m2/baseline_replay/replay.py)、[3 个多尺度基线](fusion/attn5/m2/scale_comparison/replay_new.py) | 在池内重新分配持仓并计算费后账户 |
| 表二重训 | [m2_fit.py](fusion/attn5/m2_fit.py) | no_A、no_D、no_mem |
| 表二推理与账户 | [m2_trace.py](fusion/attn5/m2_trace.py)、[m2_account.py](fusion/attn5/m2_account.py) | one_scale、freeze、direct 与其余行的账户 |
| 附加分析 | [m2_targets.py](fusion/attn5/m2_targets.py)、[m2_shapley.py](fusion/attn5/m2_shapley.py)、[m2_verify.py](fusion/attn5/m2_verify.py)、[pace](fusion/attn5/m2/pace) | 训练目标、贡献分解、校验、历史表征与未来收益标签 |

脚本保留了实验时使用的模块导入方式。建议从相应目录直接执行，每个阶段单独启动 Python。表一和表二只采用三个池子各自的训练和交易结果。目录中保留的历史对照、调试与其他实验分支不计入这两张表。

## 复现输入

* 推荐 Python 3.11 或更高版本，NumPy、pandas、SciPy、PyTorch。GPU 基线还使用 CUDA、XGBoost、psutil、PyYAML、safetensors、Clarabel 等依赖。用正常解释器运行，代码中的断言用于校验日期、掩码和账户。
* 用 `NIGHT_ROOT` 指向私有输入根目录。其下 `main/latest/panels/{CSI300,CSI500,SP500}/` 需要 `tape.npz`、`rows.npy`、`exposure.npy`。行号矩阵的负数表示该日股票不可用，其余位置指向 101 维因子暴露。行情包含日期、代码、可交易状态、复权与开盘数据、现金分配、成交额、行业、指数等。参见 [Pool](baselines/data.py) 和 [Alpha158](fusion/attn5/m2/scale_comparison/alpha158.py)。境内基准还需要 `main/latest/data/cn/benchmark/` 的 000300、000905、H00300、H00905 日序列。
* 用 `WF_ACTIONS` 指定公司行动 CSV，字段为 `book_close,old,successor,ratio,cash,source`。实际成交引擎用它处理退池和转换。需使用与行情匹配的公司行动记录。
* Qlib 基线按 [temporal.py](baselines/temporal.py) 读取 `baselines/vendor/qlib/contrib/model/pytorch_{nn,lstm,transformer}.py`。用 `HSMM_BUNDLE` 指定第三方代码根目录，按脚本的相对路径提供 `code/research/return-baselines/upstream/{PatchTST,StockMixer}`、`code/research/factor-baselines/PRISM-VQ`、`code/Kronos-master`、`weights/kronos_small`。这些代码和权重需从各自作者处取得。适配代码默认在 `adapters/`，可用 `WF_ADAPTERS` 覆盖。
* 预处理、模型训练及回放会生成较大的中间文件。在可写的工作副本执行。原始数据、公司行动和训练缓存不要提交。可选 `WF_ARCHIVE` 只供持有原始归档校验清单的研究者使用。

## 运行次序

以下为有完整输入时的入口示例。先在本目录编译 CPU 回放库，再进行训练。脚本会用 Python 账户对照快速求解器。完整的原始训练环境和大规模重训未在本发布目录再次执行。

```bash
python build_replay.py
cd baselines
python data.py
python covars.py
python statistical.py
python allocate.py basic
python adapt_ridge.py
python baseline_run.py
cd ../fusion/attn5
python local_fit.py M2
python backtest.py M2
python m2/baseline_replay/replay.py base
cd m2/scale_comparison
python alpha158.py A B C
for k in A B C; do
  python fit.py "$k" WaveDSTN TimeMixer MultiWave
done
python replay_new.py models
```

表二的最小实验路径从 `fusion/attn5` 开始，前置文件为 M2 的权重、三种子分数和逐日账户。

```bash
python m2_fit.py ABC no_A no_D no_mem
python m2_trace.py ABC
python m2_account.py ABC table2
```

`table2` 只计算论文的七行。扩展诊断的 `all` 模式还使用 M1、M2mean、M2self、关闭检索的分数、[isolate.py](fusion/attn5/isolate.py) 的独立账户、其他消融重训和历史验证文件。部分历史检查依赖研究时的缓存和校验记录。若只需评估论文指标，运行 `python paper/verify.py` 即可。

## 与原始归档的关系

发布版沿用原研究脚本的模型、预测与账户计算，提取了所调用的数学函数，替换了机器路径，限制基线入口为池内方向，并将归档中选定的参数写成固定配置。表一的 M2 日收益会与提交的 CSV 逐日比对。表二的最小入口抽取原有七行的计算。工作目录名、验证入口和部分运行依赖做过调整，旧运行记录中的源文件字节摘要不能直接套用到本目录。
