# Scheduler Release 自然语言 Prompt 语料库

本目录存放 `benchmarks/specs/release/scheduler.yaml` 使用的三档受控自然语言 Prompt 语料（JSONL），
由 `scripts/benchmark/build_release_corpus.py`（`--seed 2026`）按 `Qwen3Tokenizer.encode_chat_prompt` 实测长度确定性分层抽样生成。

## 数据来源与许可证

| 别名 | Hugging Face Dataset | 固定 Revision | 许可证 | 任务类别 |
| :--- | :--- | :--- | :--- | :--- |
| `magicoder` | `ise-uiuc/Magicoder-OSS-Instruct-75K` | `5f839b1f368a` | MIT | `code` |
| `code_alpaca` | `sahil2801/CodeAlpaca-20k` | `152bb5e9a296` | CC-BY-4.0 | `code` |
| `alpaca_zh` | `silk-road/alpaca-data-gpt4-chinese` | `81a6dfd72f41` | Apache-2.0 | `qa_zh` |
| `alpaca_en` | `yahma/alpaca-cleaned` | `12567cabf869` | CC-BY-4.0 | `qa_en` |
| `dolly` | `databricks/databricks-dolly-15k` | `bdd27f4d94b9` | CC-BY-SA-3.0 | `context_analysis` |

## 分桶统计与质量门禁

| 档位 | 文件 | 池条数 | 长度区间 (tokens) | 实测 min / median / max | 类别分布 |
| :--- | :--- | ---: | :---: | :---: | :--- |
| `small` | `scheduler_small.jsonl` | 32 | [16, 64] | 20 / 37 / 63 | code=8, context_analysis=8, qa_en=8, qa_zh=8 |
| `medium` | `scheduler_medium.jsonl` | 64 | [64, 256] | 64 / 138 / 253 | code=17, context_analysis=18, qa_en=16, qa_zh=13 |
| `large` | `scheduler_large.jsonl` | 96 | [256, 1024] | 258 / 546 / 1017 | code=43, context_analysis=48, qa_en=4, qa_zh=1 |

**内置质量守卫**：
- 全部 Prompt 筛选自开放式长输出任务（过滤极短问答），适配 `stop_on_eos=False` 的固定输出预算基准；
- 同桶内任意两条 Prompt 编码后的前 16 Token（首个物理块）两两互异，避免对 `prefix_caching` 产生人工虚高命中；
- Release 展开采用 `random_without_replacement` 无放回抽样（池规模为单次请求数的 1.5x–2.0x）。
