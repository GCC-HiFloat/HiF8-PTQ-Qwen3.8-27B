# Qwen3.8-27B · HiFloat8 PTQ

面向 Ascend 910C 的 Qwen3.8-27B 静态 W8A8KV8 推理。使用发布的 BF16 权重作为对照，推理拓扑为 TP2。

| 五万题准确率（基线 → HiF8） | 十项基准达标 | 测量记录 |
| --- | :---: | --- |
| 66.300% → 66.134%（-0.166 pp） | 8/10 | [逐项精度、吞吐与显存](RESULTS.md) |

[模型配置](configs/models/qwen3.8-27b/config.json)给出权重目录和并行参数。运行 `python check_results.py` 可直接核对随仓库提供的分数，仅需 Python 标准库。模型权重和原始数据需自行准备。

## 量化方法

模型通过 `Qwen3_5ForConditionalGeneration` 接入。64 层中有 48 层 GDN 和 16 层完整注意力，校准程序名中的 `qwen35` 对应这个架构。权重、分词器和校准样本均按 Qwen3.8-27B 单独处理。

400 个线性投影和词嵌入共 401 个量化张量，融合后有 256 组固定线性输入 scale。完整注意力层各有 4 个 KV 头，TP2 按本地头切分 scale。GDN 的卷积与递归状态、a/b 投影、归一化和输出头保留浮点。可对照[校准器](src/vllm_ascend_hif8/qwen35_calibrator.py)和 [KV 缓存实现](src/vllm_ascend_hif8/kv_cache.py)查看这两条路径。

## 环境与构建

在独立的 Python 3.12 环境中准备 PyTorch / torch-npu 2.10、CANN 9.1 和适配 Ascend 910C 的  vLLM、vLLM-Ascend。各项目沿用相同的 Python 包名 `vllm_ascend_hif8`，请分别安装。下列命令在仓库根目录执行。

`ASCEND_ENV_FILE` 可指定 CANN 的环境脚本。依赖也可按源码放入 `.deps/vllm`、`.deps/vllm-ascend` 和 `.deps/lm-evaluation-harness`。校准和测评需要 transformers、safetensors、pyarrow 及 lm-evaluation-harness。

```bash
source scripts/env_common.sh
export HIF8_SOC=ascend910_93
bash csrc/opp/build.sh ascend910_93
python -m pip install --no-build-isolation -e .
```

## 校准与导出

将 BF16 权重和分词器放入 `models/qwen3.8-27b/bf16/`，将 WikiText-2 raw 的训练划分保存为 `data/wikitext-2-raw-v1-train.parquet`。校准从训练集抽取 128 个长度为 2,048 的窗口。导出后检查张量类型、scale 和模型配置。

```bash
mkdir -p runs
python scripts/calibrate_qwen35_static_hif8.py models/qwen3.8-27b/bf16 runs/calibration.json \
  --dataset-parquet data/wikitext-2-raw-v1-train.parquet \
  --samples 128 --sequence-length 2048 --batch-size 1 --seed 42 --device npu:0
python -m vllm_ascend_hif8.exporter models/qwen3.8-27b/bf16 models/qwen3.8-27b/hif8 \
  --calibration runs/calibration.json
python scripts/verify_export.py models/qwen3.8-27b/bf16 models/qwen3.8-27b/hif8 --contract-only
```

## 配对测评与 vLLM bench

按 [任务定义](local_tasks/)中 `data_files` 的路径准备本地 Parquet 文件，保留 `data/eval/qwen35_eight` 和 `data/eval/qwen35_ten` 两个数据目录名。十项入口按 TP2 加载一个实例，逐项检查题数和两侧输入。两路共用同一个测评根目录，每次新实验请更换目录。

```bash
source scripts/env_formal.sh qwen bf16
python scripts/evaluate_ten.py --precision bf16 --root runs/ten
source scripts/env_formal.sh qwen hif8
python scripts/evaluate_ten.py --precision hif8 --root runs/ten
```

五万题入口默认按 16 卡分成两组运行对照。`data/knowledge-reasoning-50k/` 需包含 `questions.jsonl`、`answers.jsonl` 和 `manifest.json`，题库整理逻辑见[初始选题](scripts/prepare_knowledge_reasoning.py)与[题库扩展](scripts/expand_knowledge_reasoning.py)。性能测试使用独立合成负载，等测评释放设备后再运行。

```bash
python scripts/evaluate_formal.py run --model qwen3.8-27b \
  --dataset data/knowledge-reasoning-50k --root runs/50k
python scripts/run_model_vllm_bench.py --model qwen3.8-27b \
  --root runs/bench --devices 0,1
```

[模型实现](src/vllm_ascend_hif8/)负责权重加载、计算与缓存，[Ascend C 算子](csrc/)提供设备实现。[测试](tests/)可用 `HIF8_RUN_NPU_TESTS=0 python -m pytest -q` 运行 CPU 部分。

[源码与实验出处](https://github.com/GCC-HiFloat/GCC-HiFloat8-quantized-from-models/tree/87a18a26778c5d094f00da39161a3d1b4dabb3ec)
