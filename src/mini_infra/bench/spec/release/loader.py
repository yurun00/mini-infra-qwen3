"""Release 标准负载的加载与发现。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_infra.bench.paths import SPECS_DIR
from mini_infra.bench.spec.common.raw import load_raw_spec, spec_sha256
from mini_infra.bench.spec.common.schema import SuiteEngine
from mini_infra.bench.spec.common.workload import ResolvedWorkloadSpec
from mini_infra.bench.spec.release.expand import (
    ResolvedReleaseScale,
    expand_release_scales,
    resolve_release_spec,
)
from mini_infra.bench.spec.release.schema import ReleaseScale, ReleaseSpec
from mini_infra.config import EngineConfig


@dataclass(frozen=True)
class LoadedReleaseSpec:
    """已校验并已展开的 release 标准负载声明：`scales` 为默认 seed 下三档展开后的负载。"""

    spec: ReleaseSpec
    path: Path
    raw: dict[str, Any]
    sha256: str
    scales: dict[ReleaseScale, ResolvedReleaseScale]

    @property
    def default_engine_config(self) -> EngineConfig:
        """release YAML 声明的默认 EngineConfig（`bench release` 可通过命令行覆盖）。"""
        return self.spec.default_engine_config

    def resolve(
        self, seed: int | None = None
    ) -> dict[ReleaseScale, ResolvedReleaseScale]:
        """以指定 seed 重新展开三档负载（seed 缺省即 `scales`，取 default_seed）。"""
        return (
            self.scales
            if seed is None
            else resolve_release_spec(
                self.spec, seed, base_dir=self.path.resolve().parent
            )
        )


def load_release_spec(path: Path) -> LoadedReleaseSpec:
    """加载、校验并展开一份 release YAML（默认 seed）；非法负载在加载期暴露。"""
    raw = load_raw_spec(path)
    spec = ReleaseSpec.model_validate(raw)
    if path.stem != spec.engine:
        raise ValueError(
            f"{path}: 文件名 {path.stem!r} 必须与 engine {spec.engine!r} 一致"
        )
    return LoadedReleaseSpec(
        spec=spec,
        path=path,
        raw=raw,
        sha256=spec_sha256(raw),
        scales=resolve_release_spec(spec, base_dir=path.resolve().parent),
    )


def get_release_spec(
    engine: SuiteEngine, specs_dir: Path | None = None
) -> LoadedReleaseSpec:
    """按引擎加载内置演进标准负载 `<specs_dir>/release/evolution/<engine>.yaml`。"""
    path = (
        (specs_dir if specs_dir is not None else SPECS_DIR)
        / "release"
        / "evolution"
        / f"{engine}.yaml"
    )
    if not path.exists():
        raise ValueError(f"未找到 {engine} 的 release 负载声明: {path}")
    return load_release_spec(path)


def release_workloads(
    engine: SuiteEngine,
    *,
    seed: int | None = None,
    specs_dir: Path | None = None,
) -> dict[ReleaseScale, ResolvedWorkloadSpec]:
    """三档标准负载规格（small / medium / large）；seed 缺省取 YAML 的 default_seed。专供
    测试使用（Test-only）。"""
    loaded = get_release_spec(engine, specs_dir=specs_dir)
    return expand_release_scales(
        loaded.spec, seed=seed, base_dir=loaded.path.resolve().parent
    )


__all__ = [
    "LoadedReleaseSpec",
    "get_release_spec",
    "load_release_spec",
    "release_workloads",
]
