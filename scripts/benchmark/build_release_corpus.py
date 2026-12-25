#!/usr/bin/env python3
"""离线构建 Scheduler Release 三档自然语言 Prompt 受控语料库（JSONL）。

从宽松许可的公开 Hugging Face 数据集（固定 revision）中按 Qwen3Tokenizer 实际编码长度
分层抽样，执行去重、开放式长输出筛选与物理块级前缀防污染检查（确保同桶任意两条 Prompt
的首个 16-Token 物理块互不相同，避免对 prefix caching 评测造成人工命中污染）。

本脚本为一次性离线构建工具，不进入核心运行时依赖栈。

用法：
    python scripts/benchmark/build_release_corpus.py
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from mini_infra.bench.paths import SPECS_DIR
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.model import DEFAULT_MODEL_ID, resolve_model_directory

DEFAULT_CORPORA_DIR = SPECS_DIR / "release" / "corpora"
BLOCK_SIZE_FOR_PREFIX_GUARD = 16


@dataclass(frozen=True)
class DatasetSource:
    """固定 revision 的公开数据集来源元信息。"""

    name: str
    repo_id: str
    revision: str
    filename: str
    license: str
    category: str


DATASET_SOURCES: tuple[DatasetSource, ...] = (
    DatasetSource(
        name="magicoder",
        repo_id="ise-uiuc/Magicoder-OSS-Instruct-75K",
        revision="5f839b1f368a76b161028bb9edff055db34022b2",
        filename="data-oss_instruct-decontaminated.jsonl",
        license="MIT",
        category="code",
    ),
    DatasetSource(
        name="code_alpaca",
        repo_id="sahil2801/CodeAlpaca-20k",
        revision="152bb5e9a29651266b018106053980070a0521a1",
        filename="code_alpaca_20k.json",
        license="CC-BY-4.0",
        category="code",
    ),
    DatasetSource(
        name="alpaca_zh",
        repo_id="silk-road/alpaca-data-gpt4-chinese",
        revision="81a6dfd72f416aff605e7d189bfbbc46a2511fee",
        filename="Alpaca_data_gpt4_zh.jsonl",
        license="Apache-2.0",
        category="qa_zh",
    ),
    DatasetSource(
        name="alpaca_en",
        repo_id="yahma/alpaca-cleaned",
        revision="12567cabf869d7c92e573c7c783905fc160e9639",
        filename="alpaca_data_cleaned.json",
        license="CC-BY-4.0",
        category="qa_en",
    ),
    DatasetSource(
        name="dolly",
        repo_id="databricks/databricks-dolly-15k",
        revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        filename="databricks-dolly-15k.jsonl",
        license="CC-BY-SA-3.0",
        category="context_analysis",
    ),
)


@dataclass(frozen=True)
class BucketSpec:
    """单档语料桶规格：总范围、对数近似分层子区间与每子区间配额。"""

    # 档位名称（如 "small" / "medium" / "large"），对应输出文件 scheduler_<scale>.jsonl
    scale: str
    # 该档 Prompt 经 encode_chat_prompt 编码后的最小允许 Token 数（闭区间下界）
    min_tokens: int
    # 该档 Prompt 经 encode_chat_prompt 编码后的最大允许 Token 数（闭区间上界）
    max_tokens: int
    # 对数近似分层子区间列表，每项 (lo, hi, quota) 表示在闭区间 [lo, hi] 内抽取 quota 条
    sub_bins: tuple[tuple[int, int, int], ...]

    @property
    def total_count(self) -> int:
        return sum(quota for _, _, quota in self.sub_bins)


BUCKET_SPECS: tuple[BucketSpec, ...] = (
    BucketSpec(
        scale="small",
        min_tokens=16,
        max_tokens=64,
        sub_bins=((16, 24, 8), (25, 36, 8), (37, 48, 8), (49, 64, 8)),
    ),
    BucketSpec(
        scale="medium",
        min_tokens=64,
        max_tokens=256,
        sub_bins=((64, 96, 16), (97, 136, 16), (137, 192, 16), (193, 256, 16)),
    ),
    BucketSpec(
        scale="large",
        min_tokens=256,
        max_tokens=1024,
        sub_bins=((256, 384, 24), (385, 544, 24), (545, 768, 24), (769, 1024, 24)),
    ),
)

_DOLLY_ALLOWED_CATEGORIES = frozenset(
    {"summarization", "open_qa", "brainstorming", "general_qa"}
)


@dataclass(frozen=True)
class CandidatePrompt:
    """经过预筛选与分词编码的候选自然语言 Prompt 记录。"""

    # 来源数据集别名（对应 DatasetSource.name，如 "magicoder" / "alpaca_zh"）
    source: str
    # 任务类别标签（对应 DatasetSource.category），用于桶内按类别轮询均衡抽样
    category: str
    # 提取并清洗后的原始自然语言 Prompt 文本
    prompt: str
    # 经 Qwen3Tokenizer.encode_chat_prompt 编码后的实际 Token 数（用于分层分桶）
    token_len: int
    # 编码后前 BLOCK_SIZE_FOR_PREFIX_GUARD 个 Token ID，防止同桶首个 physical block 碰撞：
    # - prefix caching 以首块为 block hash 链根节点，前 16 Token 互异即可保证零命中；
    # - Release 语料对标无共享前缀流量（v0.8.0+ 开启 prefix caching 验证 miss 零回退，
    #   共享前缀收益由专用 suite 评测），避免 chat template + 相似起手句式引发偶发假命中。
    prefix_block: tuple[int, ...]


def _load_raw_records(source: DatasetSource) -> list[dict[str, Any]]:
    path = hf_hub_download(
        repo_id=source.repo_id,
        filename=source.filename,
        revision=source.revision,
        repo_type="dataset",
    )
    if source.filename.endswith(".jsonl"):
        records: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
    with open(path, encoding="utf-8") as f:
        return list(json.load(f))


def _extract_prompt(source: DatasetSource, row: dict[str, Any]) -> str | None:
    """提取适合长输出生成的开放式自然语言 Prompt；短答/空记录返回 None。"""
    if source.name == "magicoder":
        problem = str(row.get("problem", "")).strip()
        solution = str(row.get("solution", "")).strip()
        if not problem or len(solution) < 200:
            return None
        return problem
    if source.name == "code_alpaca":
        inst = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        out = str(row.get("output", "")).strip()
        if not inst or len(out) < 120:
            return None
        return f"{inst}\n\n{inp}" if inp else inst
    if source.name == "alpaca_zh":
        inst = str(row.get("instruction_zh", "")).strip()
        inp = str(row.get("input_zh", "")).strip()
        out = str(row.get("output_zh", "")).strip()
        if not inst or len(out) < 120:
            return None
        return f"{inst}\n\n{inp}" if inp else inst
    if source.name == "alpaca_en":
        inst = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        out = str(row.get("output", "")).strip()
        if not inst or len(out) < 300:
            return None
        return f"{inst}\n\n{inp}" if inp else inst
    if source.name == "dolly":
        cat = str(row.get("category", "")).strip()
        if cat not in _DOLLY_ALLOWED_CATEGORIES:
            return None
        inst = str(row.get("instruction", "")).strip()
        ctx = str(row.get("context", "")).strip()
        resp = str(row.get("response", "")).strip()
        if not inst or len(resp) < 220:
            return None
        return f"{inst}\n\n{ctx}" if ctx else inst
    raise ValueError(f"未知数据集来源: {source.name}")


def _collect_candidates(
    tokenizer: Qwen3Tokenizer, seed: int
) -> dict[str, list[CandidatePrompt]]:
    """从全部数据源扫描并按类别归集处于 [16, 1024] Token 内的候选 Prompt。"""
    rng = random.Random(seed)
    by_category: dict[str, list[CandidatePrompt]] = {}
    seen_texts: set[str] = set()

    for source in DATASET_SOURCES:
        rows = _load_raw_records(source)
        rng.shuffle(rows)
        # 每源最多编码 6000 条合格样本以保持构建速度在数秒内
        encoded_from_source = 0
        for row in rows:
            text = _extract_prompt(source, row)
            if text is None or text in seen_texts:
                continue
            # 快速字符预过滤以跳过极端超长输入
            if len(text) > 8000:
                continue
            token_ids = tokenizer.encode_chat_prompt(text)
            token_len = len(token_ids)
            if token_len < 16 or token_len > 1024:
                continue
            seen_texts.add(text)
            by_category.setdefault(source.category, []).append(
                CandidatePrompt(
                    source=source.name,
                    category=source.category,
                    prompt=text,
                    token_len=token_len,
                    prefix_block=tuple(token_ids[:BLOCK_SIZE_FOR_PREFIX_GUARD]),
                )
            )
            encoded_from_source += 1
            if encoded_from_source >= 6000:
                break
    return by_category


def _select_bucket(
    spec: BucketSpec,
    by_category: dict[str, list[CandidatePrompt]],
    used_prompts: set[str],
    seed: int,
) -> list[CandidatePrompt]:
    """在单档内按子区间分层轮询类别抽样，确保题材均衡且首物理块无重复。"""
    rng = random.Random(seed)
    categories = ["code", "qa_zh", "qa_en", "context_analysis"]
    selected: list[CandidatePrompt] = []
    used_prefixes: set[tuple[int, ...]] = set()

    for bin_idx, (lo, hi, quota) in enumerate(spec.sub_bins):
        pools: dict[str, list[CandidatePrompt]] = {}
        for cat in categories:
            pool = [
                c
                for c in by_category.get(cat, [])
                if lo <= c.token_len <= hi and c.prompt not in used_prompts
            ]
            rng.shuffle(pool)
            pools[cat] = pool

        bin_selected: list[CandidatePrompt] = []
        cursor = bin_idx % len(categories)
        stalled = 0
        while len(bin_selected) < quota and stalled < len(categories):
            cat = categories[cursor]
            cursor = (cursor + 1) % len(categories)
            pool = pools[cat]
            picked: CandidatePrompt | None = None
            while pool:
                cand = pool.pop()
                if cand.prefix_block in used_prefixes:
                    continue
                picked = cand
                break
            if picked is None:
                stalled += 1
                continue
            stalled = 0
            used_prefixes.add(picked.prefix_block)
            used_prompts.add(picked.prompt)
            bin_selected.append(picked)

        if len(bin_selected) != quota:
            raise RuntimeError(
                f"scale={spec.scale} 子区间 [{lo}, {hi}] 仅找到 {len(bin_selected)}/{quota} 条合格样本"
            )
        selected.extend(bin_selected)

    rng.shuffle(selected)
    return selected


def _validate_bucket(
    spec: BucketSpec,
    items: list[CandidatePrompt],
    tokenizer: Qwen3Tokenizer,
) -> None:
    """强制门禁：数量、长度范围、文本去重与首 16-Token 物理块零碰撞。"""
    assert len(items) == spec.total_count, (
        f"{spec.scale}: 期望 {spec.total_count} 条，实际 {len(items)}"
    )
    texts = [item.prompt for item in items]
    assert len(texts) == len(set(texts)), f"{spec.scale}: 存在重复 Prompt"
    prefixes: set[tuple[int, ...]] = set()
    for item in items:
        assert item.prompt.strip(), f"{spec.scale}: 存在空白 Prompt"
        encoded = tokenizer.encode_chat_prompt(item.prompt)
        assert len(encoded) == item.token_len, f"{spec.scale}: token_len 校验不一致"
        assert spec.min_tokens <= len(encoded) <= spec.max_tokens, (
            f"{spec.scale}: token_len={len(encoded)} 超出 [{spec.min_tokens}, {spec.max_tokens}]"
        )
        prefix = tuple(encoded[:BLOCK_SIZE_FOR_PREFIX_GUARD])
        assert prefix not in prefixes, (
            f"{spec.scale}: 检测到前 {BLOCK_SIZE_FOR_PREFIX_GUARD} Token 物理块碰撞"
        )
        prefixes.add(prefix)


def _write_readme(
    output_dir: Path,
    stats_by_scale: dict[str, list[CandidatePrompt]],
    seed: int,
) -> None:
    lines = [
        "# Scheduler Release 自然语言 Prompt 语料库",
        "",
        "本目录存放 `benchmarks/specs/release/scheduler.yaml` 使用的三档受控自然语言 Prompt 语料（JSONL），",
        "由 `scripts/benchmark/build_release_corpus.py`（`--seed "
        + str(seed)
        + "`）按 `Qwen3Tokenizer.encode_chat_prompt` 实测长度确定性分层抽样生成。",
        "",
        "## 数据来源与许可证",
        "",
        "| 别名 | Hugging Face Dataset | 固定 Revision | 许可证 | 任务类别 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for src in DATASET_SOURCES:
        lines.append(
            f"| `{src.name}` | `{src.repo_id}` | `{src.revision[:12]}` | {src.license} | `{src.category}` |"
        )

    lines.extend(
        [
            "",
            "## 分桶统计与质量门禁",
            "",
            "| 档位 | 文件 | 池条数 | 长度区间 (tokens) | 实测 min / median / max | 类别分布 |",
            "| :--- | :--- | ---: | :---: | :---: | :--- |",
        ]
    )
    for spec in BUCKET_SPECS:
        items = stats_by_scale[spec.scale]
        lens = sorted(i.token_len for i in items)
        med = lens[len(lens) // 2]
        cat_counts: dict[str, int] = {}
        for item in items:
            cat_counts[item.category] = cat_counts.get(item.category, 0) + 1
        cat_str = ", ".join(f"{k}={v}" for k, v in sorted(cat_counts.items()))
        lines.append(
            f"| `{spec.scale}` | `scheduler_{spec.scale}.jsonl` | {len(items)} | "
            f"[{spec.min_tokens}, {spec.max_tokens}] | {lens[0]} / {med} / {lens[-1]} | {cat_str} |"
        )

    lines.extend(
        [
            "",
            "**内置质量守卫**：",
            "- 全部 Prompt 筛选自开放式长输出任务（过滤极短问答），适配 `stop_on_eos=False` 的固定输出预算基准；",
            f"- 同桶内任意两条 Prompt 编码后的前 {BLOCK_SIZE_FOR_PREFIX_GUARD} Token（首个物理块）两两互异，避免对 `prefix_caching` 产生人工虚高命中；",
            "- Release 展开采用 `random_without_replacement` 无放回抽样（池规模为单次请求数的 1.5x–2.0x）。",
            "",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="离线构建 Scheduler Release 三档自然语言 Prompt JSONL 语料库"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CORPORA_DIR)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    model_dir = resolve_model_directory(DEFAULT_MODEL_ID)
    tokenizer = Qwen3Tokenizer(model_dir)
    by_category = _collect_candidates(tokenizer, seed=args.seed)
    print(
        "已归集候选样本数:",
        {k: len(v) for k, v in sorted(by_category.items())},
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    used_prompts: set[str] = set()
    stats_by_scale: dict[str, list[CandidatePrompt]] = {}

    for idx, spec in enumerate(BUCKET_SPECS):
        items = _select_bucket(
            spec, by_category, used_prompts, seed=args.seed + 100 * (idx + 1)
        )
        _validate_bucket(spec, items, tokenizer)
        stats_by_scale[spec.scale] = items

        out_path = args.output_dir / f"scheduler_{spec.scale}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item_idx, item in enumerate(items):
                rec = {
                    "id": f"{spec.scale}_{item_idx:03d}",
                    "source": item.source,
                    "category": item.category,
                    "token_len": item.token_len,
                    "prompt": item.prompt,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        lens = sorted(i.token_len for i in items)
        print(
            f"[{spec.scale}] 写入 {out_path} ({len(items)} 条, "
            f"token_len min={lens[0]} median={lens[len(lens) // 2]} max={lens[-1]})"
        )

    _write_readme(args.output_dir, stats_by_scale, seed=args.seed)
    print(f"已写入 {args.output_dir / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
