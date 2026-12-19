#!/usr/bin/env python3
r"""Issue #30 复现脚本：用 Nsight Systems 对比 Paged Varlen FlashAttention、Paged Eager
与 Dense Flash。

对应分析议题：
    https://github.com/yurun00/mini-infra-qwen3/issues/30

在重度长度偏斜负载 `varlen_prefill_skew`（`1x2048 + 7x64`，`output_budget=8`，
`max_running_requests=8`，`continuous-batching`）下，依次用 `nsys profile` 采集三条对比
路径，并通过 `nsys stats` 导出 Kernel / CUDA API / MemOps 汇总表：
- `paged_flash`: `paged-kv-cache` + `attention_backend=flash`
- `paged_eager`: `paged-kv-cache` + `attention_backend=eager`
- `dense_flash`: `dense-kv-cache` + `attention_backend=flash`

默认将新生成的 `.nsys-rep`、`.stats.txt` 与单用例 JSON 写入 `tmp/nsys`（避免覆盖本目录
`results/` 下归档的原始采集结果或污染受控 `benchmarks/` 目录）。

典型运行命令：

1. 预览完整命令计划（Dry Run，无需 GPU 或 nsys）：
    python scripts/profiling/nsys/varlen_attention/capture.py --dry-run

2. 采集三条路径并导出 `nsys stats` 汇总表：
    python scripts/profiling/nsys/varlen_attention/capture.py \
      --output-dir tmp/nsys

3. 仅对已有 `.nsys-rep` 重新导出 `nsys stats` 汇总表：
    python scripts/profiling/nsys/varlen_attention/capture.py \
      --stats-only \
      --output-dir scripts/profiling/nsys/varlen_attention/results
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_PROMPT_LENS: tuple[int, ...] = (2048, 64, 64, 64, 64, 64, 64, 64)
_DEFAULT_STATS_REPORTS = "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum"
_CUDA_ALLOC_CONF = "expandable_segments:True"


@dataclass(frozen=True)
class _ContrastTarget:
    """Issue #30 中的单条 Nsight Systems 对比采集路径。"""

    name: str
    caching_method: str
    attention_backend: str


_TARGETS: dict[str, _ContrastTarget] = {
    "paged_flash": _ContrastTarget(
        name="paged_flash",
        caching_method="paged-kv-cache",
        attention_backend="flash",
    ),
    "paged_eager": _ContrastTarget(
        name="paged_eager",
        caching_method="paged-kv-cache",
        attention_backend="eager",
    ),
    "dense_flash": _ContrastTarget(
        name="dense_flash",
        caching_method="dense-kv-cache",
        attention_backend="flash",
    ),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Issue #30 复现脚本：使用 Nsight Systems 采集并汇总 "
            "paged_flash / paged_eager / dense_flash"
        )
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=tuple(_TARGETS),
        default=list(_TARGETS),
        help="要采集或汇总的对比路径（默认: 全部三条）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tmp/nsys"),
        help="采集产物（.nsys-rep / .stats.txt / .case.local.json）输出目录（默认: %(default)s）",
    )
    parser.add_argument(
        "--tag",
        default="nsys",
        help="传给 mini-infra bench scheduler case 的 --tag（默认: %(default)s）",
    )
    parser.add_argument(
        "--max-running-requests",
        type=int,
        default=8,
        help="调度器最大并发请求数（默认: %(default)s）",
    )
    parser.add_argument(
        "--prompt-lens",
        type=int,
        nargs="+",
        default=list(_DEFAULT_PROMPT_LENS),
        help="逐请求 Prompt 长度列表（默认: 2048 64 64 64 64 64 64 64）",
    )
    parser.add_argument(
        "--output-budget",
        type=int,
        default=8,
        help="统一输出 Token 预算（默认: %(default)s）",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="预热轮次（默认: %(default)s）",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="正式测量轮次（默认: %(default)s）",
    )
    parser.add_argument(
        "--stats-reports",
        default=_DEFAULT_STATS_REPORTS,
        help="传给 nsys stats --report 的报表列表（默认: %(default)s）",
    )
    parser.add_argument(
        "--mini-infra-bin",
        default=None,
        help="可选：显式指定 mini-infra 可执行文件路径（默认优先使用 .venv/bin/mini-infra）",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="跳过 nsys profile，仅对 --output-dir 中已有的 .nsys-rep 运行 nsys stats",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将要执行的命令，不运行 nsys 或加载模型",
    )
    return parser.parse_args(argv)


def _resolve_mini_infra_bin(explicit: str | None) -> str:
    """解析 mini-infra 可执行文件路径，优先使用仓库内 .venv/bin/mini-infra。"""
    if explicit is not None:
        return explicit
    venv_bin = _REPO_ROOT / ".venv" / "bin" / "mini-infra"
    if venv_bin.exists():
        return str(venv_bin)
    found = shutil.which("mini-infra")
    if found is not None:
        return found
    return ".venv/bin/mini-infra"


def _build_profile_cmd(
    target: _ContrastTarget,
    args: argparse.Namespace,
    *,
    mini_infra_bin: str,
) -> list[str]:
    """构造单条路径的 `nsys profile` 完整命令。"""
    report_prefix = args.output_dir / target.name
    case_output = args.output_dir / f"{target.name}.case.local.json"
    return [
        "nsys",
        "profile",
        "-o",
        str(report_prefix),
        "--force-overwrite=true",
        "--trace=cuda,nvtx,osrt",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-memory-usage=true",
        mini_infra_bin,
        "bench",
        "scheduler",
        "case",
        "--tag",
        args.tag,
        "--caching-method",
        target.caching_method,
        "--batching-method",
        "continuous-batching",
        "--attention-backend",
        target.attention_backend,
        "--max-running-requests",
        str(args.max_running_requests),
        "--prompt-lens",
        *(str(length) for length in args.prompt_lens),
        "--output-budget",
        str(args.output_budget),
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
        "--output",
        str(case_output),
    ]


def _build_stats_cmd(target_name: str, args: argparse.Namespace) -> list[str]:
    """构造单条路径的 `nsys stats` 汇总命令。"""
    rep_path = args.output_dir / f"{target_name}.nsys-rep"
    return [
        "nsys",
        "stats",
        "--report",
        args.stats_reports,
        str(rep_path),
    ]


def _strip_nsys_notices(raw_output: str) -> str:
    """剔除 nsys stats 的本地 SQLite 提示行，保留纯净报表正文。"""
    lines = [
        line
        for line in raw_output.splitlines()
        if not line.startswith("NOTICE:")
        and not line.startswith("        It is assumed")
        and not line.startswith("        Consider using")
        and not line.startswith("Processing [")
    ]
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines) + "\n"


def _format_cmd(cmd: Sequence[str], *, cuda_alloc_conf: str | None = None) -> str:
    prefix = (
        f"PYTORCH_CUDA_ALLOC_CONF={shlex.quote(cuda_alloc_conf)} "
        if cuda_alloc_conf is not None
        else ""
    )
    return prefix + shlex.join(cmd)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_running_requests < 1:
        raise ValueError("--max-running-requests 必须大于 0")
    if args.output_budget < 1:
        raise ValueError("--output-budget 必须大于 0")
    if any(length < 1 for length in args.prompt_lens):
        raise ValueError("--prompt-lens 中每个长度必须大于 0")

    mini_infra_bin = _resolve_mini_infra_bin(args.mini_infra_bin)
    selected_targets = [_TARGETS[name] for name in args.targets]

    if args.dry_run:
        if not args.stats_only:
            print("# --- Capture (nsys profile) ---")
            for target in selected_targets:
                cmd = _build_profile_cmd(target, args, mini_infra_bin=mini_infra_bin)
                print(_format_cmd(cmd, cuda_alloc_conf=_CUDA_ALLOC_CONF))
        print("# --- Summary (nsys stats) ---")
        for target in selected_targets:
            cmd = _build_stats_cmd(target.name, args)
            stats_path = args.output_dir / f"{target.name}.stats.txt"
            print(f"{_format_cmd(cmd)} > {shlex.quote(str(stats_path))}")
        return 0

    if shutil.which("nsys") is None:
        raise RuntimeError("未找到 nsys 可执行文件，请先安装 NVIDIA Nsight Systems")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    capture_env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": _CUDA_ALLOC_CONF}

    if not args.stats_only:
        for target in selected_targets:
            cmd = _build_profile_cmd(target, args, mini_infra_bin=mini_infra_bin)
            print(f"=== Capturing {target.name} ===", flush=True)
            print(_format_cmd(cmd, cuda_alloc_conf=_CUDA_ALLOC_CONF), flush=True)
            subprocess.run(cmd, env=capture_env, check=True)

    for target in selected_targets:
        rep_path = args.output_dir / f"{target.name}.nsys-rep"
        if not rep_path.exists():
            raise FileNotFoundError(f"缺少 nsys 采集文件: {rep_path}")
        cmd = _build_stats_cmd(target.name, args)
        print(f"=== Summarizing {target.name} ===", flush=True)
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        cleaned = _strip_nsys_notices(completed.stdout)
        stats_path = args.output_dir / f"{target.name}.stats.txt"
        stats_path.write_text(cleaned, encoding="utf-8")
        print(cleaned)
        print(f"汇总已写入 {stats_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
