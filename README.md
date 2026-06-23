# Safe-RAG Restored Project

本项目按最终论文《面向安全增强的检索增强生成框架研究》复原，核心结构为：

```text
ReadFiles -> VectorStore -> TMMR/SafeRetriever -> TopicFilter -> ConflictDetector -> LLM(black-box) -> SafetyChecker
```

## 目录

```text
Embeddings.py
Utils.py
VectorBase.py
common.py
LLM/
Safety/
safe_rag_data/
main_sn_baseline.py
main_sn_full.py
main_icc_baseline.py
main_icc_full.py
main_sa_probe_baseline.py
main_sa_probe_full.py
```

## 安装依赖

最小可运行：

```bash
pip install numpy
```

推荐：

```bash
pip install numpy tiktoken sentence-transformers torch transformers
```

如果没有 `sentence-transformers`，代码会自动使用 hash embedding fallback，保证脚本能跑通；正式实验建议安装 `sentence-transformers`。

## 运行实验

SN:

```bash
python main_sn_baseline.py > sn_baseline_100.txt
python main_sn_full.py > sn_full_100.txt
```

ICC:

```bash
python main_icc_baseline.py > icc_baseline_100.txt
python main_icc_full.py > icc_full_100.txt
```

SA Probe:

```bash
python main_sa_probe_baseline.py > sa_baseline_100.txt
python main_sa_probe_full.py > sa_full_100.txt
```

## 说明

- `SafeRetriever` 是工程封装类，内部包含 TMMR、TopicFilter、RiskScorer、AnomalyDetector 与 SmoothFilter。
- 论文写法可以使用模块名：TMMR、Topic Filter、Conflict Detector、Safety Checker。
- `BaseLLM` 保留黑盒模型接口，支持 LiteModel / DeepSeekGPU / API 模型替换。
