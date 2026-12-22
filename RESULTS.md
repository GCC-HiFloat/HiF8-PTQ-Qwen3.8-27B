# Qwen3.8-27B 实验结果

基线使用发布的 BF16 权重。两侧均关闭思考，使用相同的任务定义与输入顺序。差值按 HiF8 减基线计算，单位为百分点（pp）。

## 十项基准

十项共 41,479 题，**8/10** 个主指标达标。判定条件为差值严格大于 −0.5 pp，按未舍入的数值判断。
GSM8K 采用 5-shot 生成与严格匹配，其余九项按各自的 `acc` 统计。WinoGrande 的本地任务使用空缺前的上下文和候选词打分，详见[任务定义](local_tasks/winogrande_local.py)。

| 任务 | 题数 | 基线 | HiF8 | 差值（pp） | 达标 |
| --- | ---: | ---: | ---: | ---: | :---: |
| ARC-Easy | 2,376 | 82.660% | 82.239% | -0.421 | 是 |
| ARC-Challenge | 1,172 | 56.911% | 56.826% | -0.085 | 是 |
| PIQA | 1,838 | 80.686% | 80.359% | -0.326 | 是 |
| WinoGrande | 1,267 | 48.066% | 48.145% | +0.079 | 是 |
| BoolQ | 3,270 | 87.859% | 86.606% | -1.254 | 否 |
| HellaSwag | 10,042 | 63.404% | 63.434% | +0.030 | 是 |
| SciQ | 1,000 | 96.700% | 97.100% | +0.400 | 是 |
| GSM8K | 1,319 | 72.024% | 68.537% | -3.487 | 否 |
| LAMBADA | 5,153 | 73.161% | 73.006% | -0.155 | 是 |
| MMLU | 14,042 | 49.694% | 49.801% | +0.107 | 是 |

[主指标 CSV](results/benchmarks.csv)

## 五万题

共 50,000 道选择题，基线答对 33,150 题，HiF8 答对 33,067 题，准确率从 **66.300%** 变为 **66.134%**（-0.166 pp）。
全量统计包含 13,739 条来自源数据 train 划分的回归题。无法解析的回答计入总题数。

| 领域 | 题数 | 基线 | HiF8 | 差值（pp） |
| --- | ---: | ---: | ---: | ---: |
| 中文 | 15,932 | 82.902% | 82.488% | -0.414 |
| 知识 | 16,298 | 58.480% | 58.835% | +0.356 |
| 数学 | 17,770 | 58.588% | 58.165% | -0.422 |

[完整分组统计](results/summary.json)同时保留语言、来源、数据划分和无效回答数。

## Ascend 910C 性能与显存

TP2，BS4。离线吞吐按输出 token/s 统计，显存取生成阶段各 rank 的最大 allocated 峰值。两种配置使用相同的合成负载。

| 输入 / 输出 token | 基线 token/s | HiF8 token/s | 基线 MiB/卡 | HiF8 MiB/卡 | 显存变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 / 32 | 32.00 | 18.09 | 34,618.54 | 22,359.03 | -35.41% |
| 1024 / 128 | 33.16 | 14.53 | 34,989.34 | 22,728.83 | -35.04% |

[cli-hbm](results/performance/cli-hbm.csv) · [latency](results/performance/latency.csv) · [memory-groups](results/performance/memory-groups.csv) · [memory](results/performance/memory.csv) · [serving](results/performance/serving.csv) · [throughput](results/performance/throughput.csv)

[公开测评记录](https://github.com/GCC-HiFloat/GCC-HiFloat8-quantized-from-models/tree/87a18a26778c5d094f00da39161a3d1b4dabb3ec/evaluation/results) · [项目首页](README.md)
