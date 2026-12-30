"""静态 AST 架构守护单测：确保现代生产主干与 legacy 子包严守五层单向依赖栈、纯 CPU 红线
与栈下共享配置包零 torch 独立性。"""

import ast
import subprocess
import sys
from pathlib import Path

import mini_infra
import mini_infra.config
import mini_infra.core
import mini_infra.core.legacy
import mini_infra.engine
import mini_infra.engine.legacy
import mini_infra.model
import mini_infra.model.attention
import mini_infra.model.legacy
import mini_infra.worker
import mini_infra.worker.legacy

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "mini_infra"

# 五层运行时栈及栈下横切基础设施（不含 cli / bench / verification 实验与命令门面）
RUNTIME_DIRS = (
    "config",
    "inputs",
    "model",
    "worker",
    "core",
    "engine",
    "entrypoints",
    "profiling",
)
RUNTIME_TOP_FILES = (
    "__init__.py",
    "block_table.py",
    "device.py",
    "kv_transfer.py",
    "utils.py",
)

# 唯一允许按 EngineConfig 将请求分派至 legacy 实现的薄路由边界文件（相对 SRC_ROOT）
ALLOWED_LEGACY_ROUTERS = frozenset(
    {
        Path("entrypoints/offline.py"),
        Path("engine/dispatch.py"),
    }
)


def _module_name_for_path(py_path: Path) -> str:
    rel = py_path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(["mini_infra", *parts])


def _extract_imported_modules(py_path: Path) -> set[str]:
    """解析单个 Python 文件的全部 import / from ... import 目标模块全限定名。"""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    current_module = _module_name_for_path(py_path)
    is_pkg_init = py_path.name == "__init__.py"
    package_parts = (
        current_module.split(".") if is_pkg_init else current_module.split(".")[:-1]
    )

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                ascend = node.level - 1
                base_parts = (
                    package_parts[: len(package_parts) - ascend]
                    if ascend > 0
                    else package_parts
                )
                base = ".".join(base_parts)
                mod = f"{base}.{node.module}" if node.module else base
            else:
                mod = node.module or ""
            if mod:
                imported.add(mod)
            for alias in node.names:
                if alias.name != "*":
                    imported.add(f"{mod}.{alias.name}" if mod else alias.name)
    return imported


def _iter_runtime_files() -> list[Path]:
    files = [SRC_ROOT / name for name in RUNTIME_TOP_FILES]
    for dirname in RUNTIME_DIRS:
        files.extend(sorted((SRC_ROOT / dirname).rglob("*.py")))
    return files


def test_spine_never_imports_legacy():
    """现代主干模块（除两个显式薄路由文件外）严禁导入任何 mini_infra.*.legacy 模块。"""
    violations: list[str] = []
    for py_path in _iter_runtime_files():
        rel = py_path.relative_to(SRC_ROOT)
        if "legacy" in rel.parts or rel in ALLOWED_LEGACY_ROUTERS:
            continue
        for target in sorted(_extract_imported_modules(py_path)):
            parts = target.split(".")
            if parts[0] == "mini_infra" and "legacy" in parts:
                violations.append(f"{rel} -> {target}")
    assert not violations, (
        "现代主干模块严禁依赖 legacy 子包，发现违规导入:\n  " + "\n  ".join(violations)
    )


def test_main_packages_do_not_reexport_legacy_symbols():
    """顶层包与各层主包（config / model / core / engine / worker）严禁在公开命名空间重导
    出 legacy 符号。"""
    legacy_symbols = (
        set(mini_infra.model.legacy.__all__)
        | set(mini_infra.core.legacy.__all__)
        | set(mini_infra.worker.legacy.__all__)
        | set(mini_infra.engine.legacy.__all__)
    )
    assert legacy_symbols

    main_packages = (
        mini_infra,
        mini_infra.config,
        mini_infra.model,
        mini_infra.model.attention,
        mini_infra.core,
        mini_infra.engine,
        mini_infra.worker,
    )
    leaks: list[str] = []
    for pkg in main_packages:
        exported = set(getattr(pkg, "__all__", ()))
        for sym in sorted(legacy_symbols):
            if sym in exported or hasattr(pkg, sym):
                leaks.append(f"{pkg.__name__}.{sym}")
    assert not leaks, "主包命名空间泄漏了 legacy 符号:\n  " + "\n  ".join(leaks)


def test_top_level_lazy_exports_all_resolve():
    """顶层延迟导出 __all__ 中全部符号均可正常解析，杜绝拼写错漏。"""
    for symbol in mini_infra.__all__:
        assert hasattr(mini_infra, symbol), f"mini_infra.{symbol} 无法解析"


def test_config_package_is_pure_cpu_and_below_stack():
    """栈下共享配置包 mini_infra/config/ 必须零 torch 导入、严禁依赖五层栈任何模块，且运
    行期独立导入不得间接拉入 torch。"""
    forbidden_domains = frozenset(
        {
            "model",
            "worker",
            "core",
            "engine",
            "entrypoints",
            "cli",
            "bench",
            "verification",
        }
    )
    violations: list[str] = []
    for py_path in sorted((SRC_ROOT / "config").rglob("*.py")):
        rel = py_path.relative_to(SRC_ROOT)
        for target in sorted(_extract_imported_modules(py_path)):
            parts = target.split(".")
            if parts[0] == "torch":
                violations.append(f"{rel} -> {target} (config 严禁依赖 torch)")
            if (
                parts[0] == "mini_infra"
                and len(parts) > 1
                and parts[1] in forbidden_domains
            ):
                violations.append(f"{rel} -> {target}")
    assert not violations, "mini_infra/config 违反栈下纯 CPU 红线:\n  " + "\n  ".join(
        violations
    )

    # 独立子进程验证：导入 mini_infra.config、mini_infra.block_table、
    # mini_infra.kv_transfer 与 mini_infra.core（含 core.kv_connector）均不会间接加载
    # torch
    for proto_filename in ("block_table.py", "kv_transfer.py"):
        proto_path = SRC_ROOT / proto_filename
        for target in sorted(_extract_imported_modules(proto_path)):
            parts = target.split(".")
            if parts[0] == "torch":
                violations.append(
                    f"{proto_filename} -> {target} ({proto_filename} 严禁依赖 torch)"
                )
            if (
                parts[0] == "mini_infra"
                and len(parts) > 1
                and parts[1] in forbidden_domains
            ):
                violations.append(f"{proto_filename} -> {target}")
    assert not violations, "栈下纯 CPU 线协议模块违反红线:\n  " + "\n  ".join(violations)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, mini_infra.config, mini_infra.block_table, "
                "mini_infra.kv_transfer, mini_infra.core, mini_infra.core.kv_connector; "
                "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"独立导入纯 CPU 包意外拉入 torch:\n{proc.stderr}"


def test_main_spine_respects_five_layer_stack():
    """现代主干全量模块必须严格遵守五层纵向单向依赖栈与纯 CPU 红线（含 core 零 torch、
    core/worker/model 严禁反向依赖 engine）。"""
    rules: tuple[tuple[str, frozenset[str], bool], ...] = (
        (
            "inputs",
            frozenset(
                {
                    "model",
                    "worker",
                    "core",
                    "engine",
                    "entrypoints",
                    "cli",
                    "bench",
                    "verification",
                }
            ),
            True,
        ),
        (
            "model",
            frozenset(
                {
                    "core",
                    "worker",
                    "engine",
                    "entrypoints",
                    "cli",
                    "bench",
                    "verification",
                }
            ),
            False,
        ),
        (
            "worker",
            frozenset({"core", "engine", "entrypoints", "cli", "bench", "verification"}),
            False,
        ),
        (
            "core",
            frozenset(
                {"worker", "engine", "entrypoints", "cli", "bench", "verification"}
            ),
            True,
        ),
        (
            "engine",
            frozenset({"entrypoints", "cli", "bench", "verification"}),
            False,
        ),
        (
            "entrypoints",
            frozenset({"cli", "bench", "verification"}),
            False,
        ),
    )
    violations: list[str] = []
    for rel_dir, forbidden_domains, forbid_torch in rules:
        for py_path in sorted((SRC_ROOT / rel_dir).rglob("*.py")):
            rel = py_path.relative_to(SRC_ROOT)
            if "legacy" in rel.parts:
                continue
            for target in sorted(_extract_imported_modules(py_path)):
                parts = target.split(".")
                if forbid_torch and parts[0] == "torch":
                    violations.append(f"{rel} -> {target} ({rel_dir} 严禁依赖 torch)")
                if (
                    parts[0] == "mini_infra"
                    and len(parts) > 1
                    and parts[1] in forbidden_domains
                ):
                    violations.append(f"{rel} -> {target}")
    assert not violations, "主干模块违反五层单向依赖栈约束:\n  " + "\n  ".join(violations)


def test_legacy_subpackages_respect_five_layer_stack():
    """各层 legacy 子包内部依然必须严格遵守五层纵向单向依赖栈与纯 CPU 红线。"""
    rules: tuple[tuple[str, frozenset[str], bool], ...] = (
        (
            "model/legacy",
            frozenset(
                {
                    "core",
                    "worker",
                    "engine",
                    "entrypoints",
                    "cli",
                    "bench",
                    "verification",
                }
            ),
            False,
        ),
        (
            "core/legacy",
            frozenset(
                {"worker", "engine", "entrypoints", "cli", "bench", "verification"}
            ),
            True,  # forbid torch
        ),
        (
            "worker/legacy",
            frozenset({"core", "engine", "entrypoints", "cli", "bench", "verification"}),
            False,
        ),
        (
            "engine/legacy",
            frozenset({"entrypoints", "cli", "bench", "verification"}),
            False,
        ),
    )
    violations: list[str] = []
    for rel_dir, forbidden_domains, forbid_torch in rules:
        for py_path in sorted((SRC_ROOT / rel_dir).rglob("*.py")):
            rel = py_path.relative_to(SRC_ROOT)
            for target in sorted(_extract_imported_modules(py_path)):
                parts = target.split(".")
                if forbid_torch and parts[0] == "torch":
                    violations.append(f"{rel} -> {target} (core 严禁依赖 torch)")
                if (
                    parts[0] == "mini_infra"
                    and len(parts) > 1
                    and parts[1] in forbidden_domains
                ):
                    violations.append(f"{rel} -> {target}")
    assert not violations, "legacy 子包违反纵向分层依赖约束:\n  " + "\n  ".join(
        violations
    )


def test_worker_modules_form_strict_acyclic_dag():
    """worker 内部模块必须形成严格无环 DAG：model_runner / draft_proposer 不得依赖
    worker 或 kv_connector，kv_connector 不得依赖 worker / model_runner /
    draft_proposer。"""
    forbidden_edges: list[tuple[Path, tuple[str, ...]]] = [
        (
            Path("worker/model_runner.py"),
            (
                "mini_infra.worker.draft_proposer",
                "mini_infra.worker.kv_connector",
                "mini_infra.worker.worker",
            ),
        ),
        (
            Path("worker/draft_proposer.py"),
            (
                "mini_infra.worker.kv_connector",
                "mini_infra.worker.worker",
            ),
        ),
    ]
    for kv_conn_path in sorted((SRC_ROOT / "worker" / "kv_connector").rglob("*.py")):
        forbidden_edges.append(
            (
                kv_conn_path.relative_to(SRC_ROOT),
                (
                    "mini_infra.worker.draft_proposer",
                    "mini_infra.worker.model_runner",
                    "mini_infra.worker.worker",
                ),
            )
        )

    violations: list[str] = []
    for rel_path, forbidden_prefixes in forbidden_edges:
        imported = _extract_imported_modules(SRC_ROOT / rel_path)
        for target in sorted(imported):
            if any(
                target == prefix or target.startswith(prefix + ".")
                for prefix in forbidden_prefixes
            ):
                violations.append(f"{rel_path} -> {target}")
    assert not violations, "worker 模块存在非法反向/循环导入:\n  " + "\n  ".join(
        violations
    )


def test_dense_wrapper_shares_backbone_parameters_zero_copy():
    """DenseQwen3ForCausalLM 与主干 Qwen3ForCausalLM 100% 共享底层参数存储（零额外显存拷
    贝）。"""
    from mini_infra.model.legacy import DenseQwen3ForCausalLM
    from mini_infra.verification.smoke import build_tiny_model

    backbone = build_tiny_model()
    dense_model = DenseQwen3ForCausalLM(backbone)

    backbone_ptrs = {p.data_ptr() for p in backbone.parameters()}
    dense_ptrs = {p.data_ptr() for p in dense_model.parameters()}
    assert backbone_ptrs == dense_ptrs
    assert backbone.model.rotary_emb.inv_freq.data_ptr() == (
        dense_model.model.rotary_emb.inv_freq.data_ptr()
    )
