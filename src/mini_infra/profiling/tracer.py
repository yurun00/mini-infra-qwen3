"""PyTorch Profiler 探针与 Module Scope 追踪器。

用法示例
========

1. 基础算子与模块耗时归因（不写磁盘）：

    from mini_infra.profiling import profile_scope

    with profile_scope(model, device=device) as collector:
        # 执行模型前向或推理循环
        output = model(...)

    # 注意：必须在退出 with 块（Profiler 完成事件汇总）后再解析指标
    breakdown = collector.get_latency_breakdown(top=10)
    print(f"Total: {breakdown.total_ms:.2f} ms")
    print("按模块占比:", breakdown.time_share_by_module)
    print("按算子类别占比:", breakdown.time_share_by_kernel_category)
    for k in breakdown.top_kernels:
        print(f"  {k.name} ({k.category}): {k.cuda_ms:.2f} ms x{k.calls}")

2. 导出 TensorBoard / Perfetto Trace（*.pt.trace.json）：

    from mini_infra.profiling import TensorBoardOptions, profile_scope

    tb_opts = TensorBoardOptions(
        log_dir="./tmp/tb_trace",
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    )
    with profile_scope(model, device=device, tensorboard_options=tb_opts) as collector:
        output = model(...)
    breakdown = collector.get_latency_breakdown(top=10)
    # 可通过 https://ui.perfetto.dev/ 或 `tensorboard --logdir ./tmp/tb_trace` 查看

3. 单独挂载 Scope Hooks 配合自定义 torch.profiler.profile：

    from torch.profiler import ProfilerActivity, profile
    from mini_infra.profiling import install_scope_hooks

    handles = install_scope_hooks(model)
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            output = model(...)
    finally:
        for h in handles:
            h.remove()

4. CLI 快捷入口（Lockstep 路径）：

    mini-infra run --profile --tensorboard-dir ./tmp/tb_trace
    mini-infra bench lockstep case --profiling-mode all-repeats --tensorboard-dir ./tmp/tb_trace

5. Host 侧 CUDA Runtime Launch 提交事件统计（关闭 Scope Hooks，避免扰动 CPU 排行）：

    from mini_infra.profiling import profile_scope

    with profile_scope(device=device) as collector:
        runner.execute_model(...)
        synchronize(device)
    launch = collector.get_launch_profile(top_cpu=20)
    print(launch.kernel_launch_calls, launch.graph_launch_calls, launch.memcpy_calls)
"""

import os
from contextlib import contextmanager
from typing import Any

import torch

from mini_infra.profiling.analyzer import (
    parse_launch_profile,
    parse_op_latency_breakdown,
)
from mini_infra.profiling.types import (
    LaunchProfile,
    OpLatencyBreakdown,
    TensorBoardOptions,
)

# module 级 scope：类名 -> 类别。最外层的 scope 吸收子模块（如 attention 内的 q/k norm 与投影）。
MODULE_SCOPES: dict[str, str] = {
    "Qwen3Attention": "attention_block",
    "DenseQwen3Attention": "attention_block",
    "Qwen3MLP": "mlp_block",
    "RMSNorm": "norm",
    "RotaryEmbedding": "rope",
    "Embedding": "embedding",
}


def install_scope_hooks(model: torch.nn.Module) -> list[Any]:
    """给关键模块挂 record_function 范围，使 profiler 能把耗时归到 attention/mlp/norm/lm_head 等模块。"""
    from torch.profiler import record_function

    handles = []
    stack: list[Any] = []

    def pre(label: str):
        def hook(_module: torch.nn.Module, _inputs: Any) -> None:
            if stack:  # 已在某个 scope 内，不重复计数
                stack.append(None)
                return
            ctx = record_function(f"mi_scope::{label}")
            ctx.__enter__()
            stack.append(ctx)

        return hook

    def post(_module: torch.nn.Module, _inputs: Any, _output: Any) -> None:
        ctx = stack.pop()
        if ctx is not None:
            ctx.__exit__(None, None, None)

    for name, module in model.named_modules():
        label = MODULE_SCOPES.get(type(module).__name__) or (
            "lm_head" if name == "lm_head" else None
        )
        if label:
            handles.append(module.register_forward_pre_hook(pre(label)))
            handles.append(module.register_forward_hook(post))
    return handles


class ProfileCollector:
    """包装已完成的 Profiler 实例，提供指标解析方法。"""

    def __init__(self, prof: Any):
        self.prof = prof

    def get_latency_breakdown(self, top: int | None = 10) -> OpLatencyBreakdown:
        return parse_op_latency_breakdown(self.prof, top=top)

    def get_launch_profile(self, top_cpu: int = 20) -> LaunchProfile:
        """解析 Host 侧 CUDA Runtime / Driver 提交事件与 Top CPU 事件（适用于观察 CUDA Graph 启动开销）。"""
        return parse_launch_profile(self.prof, top_cpu=top_cpu)


@contextmanager
def profile_scope(
    model: torch.nn.Module | None = None,
    device: torch.device | None = None,
    tensorboard_options: TensorBoardOptions | None = None,
    *,
    should_install_scope_hooks: bool = True,
):
    """上下文管理器：按需为 model 安装 scope hooks，并在进入和退出时控制 torch.profiler。

    参数:
        model: 可选，需要挂载 module scope hooks 的 PyTorch 模型；传 None 时仅开启 Profiler 不挂钩子
        device: 计算设备
        tensorboard_options: 可选。传入 TensorBoardOptions 结构体对象；
                             若指定则在 trace 就绪时自动保存为 TensorBoard 格式文件；
                             若为 None（默认）则不向磁盘写入任何 log 文件。
        should_install_scope_hooks: 是否安装 module 级 record_function 钩子（默认 True）；
                                    统计 Host 侧 CUDA Runtime launch 次数或对比 CUDA Graph 时可置 False 避免额外 CPU 事件。
    """
    from torch.profiler import (
        ProfilerActivity,
        profile,
        tensorboard_trace_handler,
    )

    is_cuda = (device is not None and device.type == "cuda") or (
        device is None and torch.cuda.is_available()
    )
    activities = [ProfilerActivity.CPU]
    if is_cuda:
        activities.append(ProfilerActivity.CUDA)

    on_trace_ready = None
    if tensorboard_options is not None:
        os.makedirs(str(tensorboard_options.log_dir), exist_ok=True)
        on_trace_ready = tensorboard_trace_handler(str(tensorboard_options.log_dir))

    handles = (
        install_scope_hooks(model)
        if model is not None and should_install_scope_hooks
        else []
    )
    try:
        with profile(
            activities=activities,
            on_trace_ready=on_trace_ready,
            record_shapes=tensorboard_options.record_shapes
            if tensorboard_options is not None
            else False,
            profile_memory=tensorboard_options.profile_memory
            if tensorboard_options is not None
            else False,
            with_stack=tensorboard_options.with_stack
            if tensorboard_options is not None
            else False,
        ) as prof:
            yield ProfileCollector(prof)
    finally:
        for h in handles:
            h.remove()
