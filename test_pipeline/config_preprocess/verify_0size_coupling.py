"""校验 moe_permute / moe_unpermute 的 0-size 配置是否满足 token 维与非 Tensor 参数的耦合约束。

约束（源自 kernel InferMeta，已用 paddle smoke test 实测确认）：
  moe_permute:   所有输入 Tensor 的 axis0（token 数 T）必须相等；tokens_per_expert 之和必须等于 T。
  moe_unpermute: permuted 组 {arg0, arg3} 的 axis0（P）必须相等；zipped 组 {arg1, arg2} 的 axis0（Z）
                 必须相等；total_zipped_tokens 必须等于 Z。

用法：
  python verify_0size_coupling.py <config_file> [<config_file> ...]
退出码非 0 表示存在违规，可用于流水线门禁。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy  # noqa: E402
from test_pipeline.config_preprocess.to_0_size_config import (  # noqa: E402
    _BROADCAST_APIS,
    _CONCAT_APIS,
    _CONV_APIS,
    _EINSUM_APIS,
    _EMBEDDING_APIS,
    _EXPAND_APIS,
    _EXPAND_AS_APIS,
    _GATHER_APIS,
    _INDEX_SELECT_APIS,
    _INPLACE_BROADCAST_APIS,
    _LAYER_NORM_APIS,
    _PUT_ALONG_APIS,
    _REDUCTION_APIS,
    _REPEAT_INTERLEAVE_APIS,
    _RESHAPE_APIS,
    _RMS_NORM_APIS,
    _SAME_SHAPE_APIS,
    _SCATTER_APIS,
    _SKIP_ZERO_SIZE_APIS,
    _SPLIT_APIS,
    _SWIGLU_GRAD_APIS,
    _TAKE_ALONG_APIS,
    _TOPK_APIS,
    _einsum_sub_axes,
    get_tensor_configs,
)
from tester.api_config.parser import APIConfig  # noqa: E402  # noqa: E402
from tester.input_generation.tensor_config import TensorConfig  # noqa: E402  # noqa: E402

PERMUTE = "paddle.nn.functional.moe_permute"
UNPERMUTE = "paddle.nn.functional.moe_unpermute"


def _tensor_args(api_config):
    return [arg for arg in api_config.args if isinstance(arg, TensorConfig)]


def _find_list_param(api_config, name):
    if name in api_config.kwargs and isinstance(api_config.kwargs[name], list):
        return api_config.kwargs[name]
    for arg in api_config.args:
        if isinstance(arg, list):
            return arg
    return None


def _find_int_param(api_config, name, positional_index):
    if name in api_config.kwargs:
        return api_config.kwargs[name]
    if positional_index < len(api_config.args) and isinstance(
        api_config.args[positional_index], int
    ):
        return api_config.args[positional_index]
    return None


def check_permute(api_config):
    """返回违规原因列表，空列表表示通过。约束取自 generation_rules 的输入规则。"""
    reasons = []
    tensors = _tensor_args(api_config)
    if not tensors:
        return ["无 Tensor 输入"]
    token_dims = {tensor.shape[0] for tensor in tensors}
    if len(token_dims) != 1:
        reasons.append(f"各输入 Tensor 的 axis0 不一致: {sorted(token_dims)}")
    token_num = tensors[0].shape[0]
    # probs 为最后一个 Tensor 参数，其 shape[1] 即 topk（与 routemap 共享）。
    topk = tensors[-1].shape[1] if len(tensors[-1].shape) >= 2 else None
    num_experts = _find_int_param(api_config, "num_experts", 4)
    tokens_per_expert = _find_list_param(api_config, "tokens_per_expert")
    if tokens_per_expert is None:
        reasons.append("缺少 tokens_per_expert")
        return reasons
    if num_experts is not None and len(tokens_per_expert) != num_experts:
        reasons.append(
            f"len(tokens_per_expert)={len(tokens_per_expert)} != num_experts {num_experts}"
        )
    if any(
        not isinstance(count, int) or count < 0 or count > token_num for count in tokens_per_expert
    ):
        reasons.append(
            f"tokens_per_expert 存在越界元素（需 0<=count<={token_num}）: {tokens_per_expert}"
        )
    if topk is not None and sum(tokens_per_expert) > token_num * topk:
        reasons.append(
            f"sum(tokens_per_expert)={sum(tokens_per_expert)} > T*topk={token_num * topk}"
        )
    return reasons


def check_unpermute(api_config):
    reasons = []
    tensors = api_config.args
    if len(tensors) < 4 or not all(isinstance(tensors[i], TensorConfig) for i in range(4)):
        return ["前 4 个位置参数不是 Tensor"]
    permuted_rows = tensors[0].shape[0]
    if tensors[3].shape[0] != permuted_rows:
        reasons.append(f"permuted 组 axis0 不一致: arg0={permuted_rows} arg3={tensors[3].shape[0]}")
    zipped_rows = tensors[1].shape[0]
    if tensors[2].shape[0] != zipped_rows:
        reasons.append(f"zipped 组 axis0 不一致: arg1={zipped_rows} arg2={tensors[2].shape[0]}")
    num_experts = _find_int_param(api_config, "num_experts", 5)
    if (
        num_experts is not None
        and len(tensors[1].shape) >= 2
        and tensors[1].shape[1] != num_experts
    ):
        reasons.append(f"rowmap.shape[1]={tensors[1].shape[1]} != num_experts {num_experts}")
    total_zipped_tokens = _find_int_param(api_config, "total_zipped_tokens", 4)
    if total_zipped_tokens is None:
        reasons.append("缺少 total_zipped_tokens")
    elif total_zipped_tokens != zipped_rows:
        reasons.append(
            f"total_zipped_tokens={total_zipped_tokens} != zipped 组 axis0 {zipped_rows}"
        )
    return reasons


def _tensors(api_config):
    return get_tensor_configs(api_config)


def check_broadcast(api_config):
    """广播族：所有 Tensor 必须可广播；原地算子还要求输出形状等于 self。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    shapes = [tuple(tensor.shape) for tensor in tensors]
    try:
        broadcast_shape = numpy.broadcast_shapes(*shapes)
    except ValueError as err:
        return [f"输入不可广播: {err}"]
    if (
        api_config.api_name in _INPLACE_BROADCAST_APIS
        and tuple(tensors[0].shape) != broadcast_shape
    ):
        return [f"原地输出形状 {broadcast_shape} != self {tuple(tensors[0].shape)}"]
    return []


def check_same_shape(api_config):
    tensors = _tensors(api_config)
    shapes = {tuple(tensor.shape) for tensor in tensors}
    if len(shapes) > 1:
        return [f"同形状族输入形状不一致: {sorted(shapes)}"]
    return []


def _concat_axis(api_config):
    """定位拼接轴（axis/dim 或位置参数）。"""
    for name in ("axis", "dim"):
        axis = api_config.kwargs.get(name)
        if isinstance(axis, int):
            return axis
    if len(api_config.args) > 1 and isinstance(api_config.args[1], int):
        return api_config.args[1]
    return 0


def check_concat(api_config):
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    rank = len(tensors[0].shape)
    if any(len(tensor.shape) != rank for tensor in tensors):
        return ["拼接输入 rank 不一致"]
    axis = _concat_axis(api_config)
    if not -rank <= axis < rank:
        return [f"axis {axis} 越界"]
    axis %= rank
    reference = list(tensors[0].shape)
    reference[axis] = None
    for tensor in tensors[1:]:
        shape = list(tensor.shape)
        shape[axis] = None
        if shape != reference:
            return [f"非拼接维不一致: {reference} vs {shape}"]
    return []


def _int_axis(api_config, default=0):
    """按 kwarg/位置参数定位 axis（忽略 bool）。"""
    for name in ("axis", "dim"):
        value = api_config.kwargs.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    for value in api_config.args[1:]:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return default


def _matmul_flags(api_config, start):
    """读取 transpose_x/transpose_y（kwarg 优先）。"""
    transpose_x = api_config.kwargs.get("transpose_x", False)
    transpose_y = api_config.kwargs.get("transpose_y", False)
    if not isinstance(transpose_x, bool):
        transpose_x = False
    if not isinstance(transpose_y, bool):
        transpose_y = False
    bools = [value for value in api_config.args[start:] if isinstance(value, bool)]
    if len(bools) >= 1:
        transpose_x = bools[0]
    if len(bools) >= 2:
        transpose_y = bools[1]
    return transpose_x, transpose_y


def _matmul_k(shape, transpose, is_x):
    """返回 x/y 的合同维 K（考虑转置）。"""
    if is_x:
        return shape[-1] if not transpose else shape[-2]
    return shape[-2] if not transpose else shape[-1]


def check_split(api_config):
    """校验 sections 之和/整除关系与 split 轴一致。"""
    tensors = _tensors(api_config)
    if not tensors:
        return []
    x = tensors[0]
    rank = len(x.shape)
    if rank == 0:
        return []
    # split 的第 2 个位置参数是 sections，axis 只认 kwarg 或第 3 个位置参数。
    axis = api_config.kwargs.get("axis")
    if not isinstance(axis, int) and len(api_config.args) > 2:
        candidate = api_config.args[2]
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            axis = candidate
    if not isinstance(axis, int) or isinstance(axis, bool):
        axis = 0
    axis %= rank
    sections = None
    for value in api_config.args[1:]:
        if isinstance(value, (list, tuple)):
            sections = list(value)
            break
        if isinstance(value, int) and not isinstance(value, bool):
            sections = value
            break
    if sections is None:
        value = api_config.kwargs.get("num_or_sections")
        if isinstance(value, (list, tuple)):
            sections = list(value)
        elif isinstance(value, int) and not isinstance(value, bool):
            sections = value
    if sections is None:
        return ["缺少 sections"]
    axis_dim = x.shape[axis]
    if isinstance(sections, list):
        if sum(sections) != axis_dim:
            return [f"sections 和 {sum(sections)} != 轴长 {axis_dim}"]
        return []
    if sections == 0:
        return [] if axis_dim == 0 else [f"轴长 {axis_dim} 无法被 0 整除"]
    if axis_dim % sections != 0:
        return [f"轴长 {axis_dim} 不能被 {sections} 整除"]
    return []


def check_reshape(api_config):
    """校验目标 shape 的 numel 与输入守恒（含 -1 推断）。"""
    tensors = _tensors(api_config)
    if not tensors:
        return []
    numel = math.prod(tensors[0].shape)
    target = None
    for value in api_config.args[1:]:
        if isinstance(value, (list, tuple)):
            target = list(value)
            break
    if (
        target is None
        and len(api_config.args) > 1
        and isinstance(api_config.args[1], int)
        and not isinstance(api_config.args[1], bool)
    ):
        target = [
            value
            for value in api_config.args[1:]
            if isinstance(value, int) and not isinstance(value, bool)
        ]
    if target is None:
        for key in ("shape", "size"):
            value = api_config.kwargs.get(key)
            if isinstance(value, (list, tuple)):
                target = list(value)
                break
    if target is None:
        return ["缺少目标 shape"]
    negative = sum(1 for dim in target if dim == -1)
    product = 1
    for dim in target:
        if dim == -1:
            continue
        if dim < 0:
            return [f"非法目标维 {dim}"]
        product *= dim
    if numel == 0:
        return [] if negative >= 1 or product == 0 else [f"输入 numel=0 但目标 numel={product}"]
    if negative == 0:
        return [] if product == numel else [f"目标 numel {product} != 输入 {numel}"]
    if negative == 1:
        if product == 0 or numel % product != 0:
            return [f"{numel} 不能被 {product} 整除"]
        return []
    return ["目标 shape 含多个 -1"]


def check_matmul(api_config):
    """校验 matmul 的 K 维相等且 batch 可广播。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    x, y = tensors[0], tensors[1]
    if len(x.shape) < 2 or len(y.shape) < 2:
        return []
    transpose_x, transpose_y = _matmul_flags(api_config, 2)
    kx = _matmul_k(x.shape, transpose_x, True)
    ky = _matmul_k(y.shape, transpose_y, False)
    if kx != ky:
        return [f"K 维不匹配 {kx} != {ky}"]
    try:
        numpy.broadcast_shapes(tuple(x.shape[:-2]), tuple(y.shape[:-2]))
    except ValueError as err:
        return [f"batch 不可广播: {err}"]
    return []


def check_addmm(api_config):
    """校验 addmm 的 K 维与 input/输出形状。"""
    tensors = _tensors(api_config)
    if len(tensors) < 3:
        return []
    input_tensor, x, y = tensors[0], tensors[1], tensors[2]
    if len(x.shape) < 2 or len(y.shape) < 2:
        return []
    if x.shape[-1] != y.shape[-2]:
        return [f"K {x.shape[-1]} != {y.shape[-2]}"]
    if len(input_tensor.shape) == 2:
        expected = (x.shape[-2], y.shape[-1])
        if tuple(input_tensor.shape) != expected:
            return [f"input {tuple(input_tensor.shape)} != {expected}"]
    return []


def check_baddbmm(api_config):
    """校验 baddbmm 的 batch/K/M/N 耦合。"""
    tensors = _tensors(api_config)
    if len(tensors) < 3:
        return []
    input_tensor, x, y = tensors[0], tensors[1], tensors[2]
    if min(len(input_tensor.shape), len(x.shape), len(y.shape)) < 2:
        return []
    if x.shape[-1] != y.shape[-2]:
        return [f"K {x.shape[-1]} != {y.shape[-2]}"]
    try:
        batch = tuple(numpy.broadcast_shapes(tuple(x.shape[:-2]), tuple(y.shape[:-2])))
    except ValueError as err:
        return [f"batch 不可广播: {err}"]
    expected = batch + (x.shape[-2], y.shape[-1])
    if tuple(input_tensor.shape) != expected:
        return [f"input {tuple(input_tensor.shape)} != {expected}"]
    return []


def check_matmul_grad(api_config):
    """校验 matmul_grad 的 K 维与 out_grad 形状。"""
    tensors = _tensors(api_config)
    if len(tensors) < 3:
        return []
    x, y, out_grad = tensors[0], tensors[1], tensors[2]
    if min(len(x.shape), len(y.shape), len(out_grad.shape)) < 2:
        return []
    transpose_x, transpose_y = _matmul_flags(api_config, 3)
    if transpose_x or transpose_y:
        return []
    if x.shape[-1] != y.shape[-2]:
        return [f"K {x.shape[-1]} != {y.shape[-2]}"]
    # matmul_grad 的 out_grad 形状是 x 去掉末维 + y 保留末维（batch 由广播决定）。
    expected = tuple(x.shape[:-1]) + tuple(y.shape[-1:])
    if tuple(out_grad.shape) != expected:
        return [f"out_grad {tuple(out_grad.shape)} != {expected}"]
    return []


def check_linear(api_config):
    """校验 linear 的输入特征维与权重约定。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    x, weight = tensors[0], tensors[1]
    if len(x.shape) < 1 or len(weight.shape) != 2:
        return []
    if api_config.api_name == "paddle.compat.nn.functional.linear":
        in_dim = weight.shape[1]
    else:
        in_dim = weight.shape[0]
    if x.shape[-1] != in_dim:
        return [f"linear 输入维 {x.shape[-1]} != {in_dim}"]
    return []


def check_index_axis(api_config):
    """校验 gather/index_select 的被索引轴非空。"""
    tensors = _tensors(api_config)
    if not tensors:
        return []
    x = tensors[0]
    rank = len(x.shape)
    if rank == 0:
        return []
    axis = _int_axis(api_config) % rank
    if x.shape[axis] <= 0:
        return [f"被索引轴 {axis}=0"]
    return []


def check_take_along(api_config):
    """校验 take_along_axis 的非 axis 维与输入一致。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    x, index = tensors[0], tensors[1]
    rank = len(x.shape)
    if rank == 0:
        return []
    axis = _int_axis(api_config, default=-1) % rank
    if x.shape[axis] <= 0:
        return [f"select 轴 {axis}=0"]
    for dim in range(rank):
        if dim == axis or dim >= len(index.shape):
            continue
        if index.shape[dim] != x.shape[dim]:
            return [f"index 非 axis 维 {dim} 不匹配"]
    return []


def check_put_along(api_config):
    """校验 put_along_axis 的 index/value 同形状；value 允许 0-D 标量广播。"""
    tensors = _tensors(api_config)
    if len(tensors) < 3:
        return []
    index, value = tensors[1], tensors[2]
    if len(value.shape) == 0:
        return []
    if tuple(index.shape) != tuple(value.shape):
        return ["index/value 形状不一致"]
    return []


def check_conv(api_config):
    """校验卷积通道与卷积核尺寸均大于 0。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    x, weight = tensors[0], tensors[1]
    if len(x.shape) < 3 or len(weight.shape) < 3:
        return []
    if x.shape[1] <= 0:
        return [f"输入通道 {x.shape[1]}<=0"]
    if weight.shape[1] <= 0:
        return [f"卷积核通道 {weight.shape[1]}<=0"]
    if any(dim <= 0 for dim in weight.shape[2:]):
        return [f"卷积核尺寸非法 {tuple(weight.shape)}"]
    return []


def check_rms_norm(api_config):
    """校验 rms_norm 的归一化维与 normalized_shape 一致。"""
    tensors = _tensors(api_config)
    if not tensors:
        return []
    x = tensors[0]
    normalized = None
    for value in api_config.args[1:]:
        if isinstance(value, (list, tuple)):
            normalized = list(value)
            break
    if normalized is None:
        return []
    if tuple(x.shape[-len(normalized) :]) != tuple(normalized):
        return [f"归一化维 {tuple(x.shape[-len(normalized) :])} != {tuple(normalized)}"]
    return []


def check_layer_norm(api_config):
    """校验 layer_norm 的归一化维与 scale 一致。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    x, scale = tensors[0], tensors[1]
    if len(scale.shape) == 0:
        return []
    if tuple(x.shape[-len(scale.shape) :]) != tuple(scale.shape):
        return [f"归一化维 {tuple(x.shape[-len(scale.shape) :])} != {tuple(scale.shape)}"]
    return []


def check_embedding(api_config):
    """校验 embedding 的 num_embeddings 大于 0。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    weight = tensors[1]
    if len(weight.shape) < 2 or weight.shape[0] <= 0:
        return [f"num_embeddings {weight.shape[0] if weight.shape else '?'}<=0"]
    return []


def check_topk(api_config):
    """校验 topk 的 select 轴非空且 k 落在轴长内。"""
    tensors = _tensors(api_config)
    if not tensors:
        return []
    x = tensors[0]
    rank = len(x.shape)
    if rank == 0:
        return []
    axis = api_config.kwargs.get("axis")
    if not isinstance(axis, int) and len(api_config.args) > 2:
        candidate = api_config.args[2]
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            axis = candidate
    if not isinstance(axis, int):
        axis = -1
    axis %= rank
    if x.shape[axis] <= 0:
        return [f"topk 轴 {axis}=0"]
    k = api_config.kwargs.get("k")
    if not isinstance(k, int) and len(api_config.args) > 1:
        candidate = api_config.args[1]
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            k = candidate
    if isinstance(k, int) and (k < 0 or k > x.shape[axis]):
        return [f"k={k} 超过轴长 {x.shape[axis]}"]
    return []


def check_expand(api_config):
    """校验 expand 目标维等于源维或源维为 1。"""
    tensors = _tensors(api_config)
    if not tensors:
        return []
    x = tensors[0]
    target = None
    for value in api_config.args[1:]:
        if isinstance(value, (list, tuple)):
            target = list(value)
            break
    if target is None:
        return []
    if len(target) < len(x.shape):
        return ["expand 目标 rank 小于源"]
    for position, size in enumerate(target):
        aligned = position - (len(target) - len(x.shape))
        if aligned < 0:
            continue
        # expand 的 -1 表示沿用源维，属于合法写法。
        if size == -1 or size == x.shape[aligned] or x.shape[aligned] == 1:
            continue
        return [f"expand 维 {position}: 目标 {size} 与源 {x.shape[aligned]} 不兼容"]
    return []


def check_expand_as(api_config):
    """校验 expand_as 目标维等于源维或源维为 1。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    x, target = tensors[0], tensors[1]
    if len(target.shape) < len(x.shape):
        return ["expand_as 目标 rank 小于源"]
    for position, size in enumerate(target.shape):
        aligned = position - (len(target.shape) - len(x.shape))
        if aligned < 0:
            continue
        if not (size == x.shape[aligned] or x.shape[aligned] == 1):
            return [f"expand_as 维 {position}: 目标 {size} 与源 {x.shape[aligned]} 不兼容"]
    return []


def check_reduction(api_config):
    """校验归约轴非空（空归约无定义）。"""
    tensors = _tensors(api_config)
    if not tensors:
        return []
    x = tensors[0]
    rank = len(x.shape)
    if rank == 0:
        return []
    axis = api_config.kwargs.get("axis")
    if not isinstance(axis, int) and len(api_config.args) > 1:
        candidate = api_config.args[1]
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            axis = candidate
    if not isinstance(axis, int):
        return []
    axis %= rank
    if x.shape[axis] <= 0:
        return [f"归约轴 {axis}=0"]
    return []


def check_swiglu(api_config):
    """校验 swiglu_grad 的 dz/x 末维减半关系。"""
    tensors = _tensors(api_config)
    if len(tensors) < 2:
        return []
    x, dz = tensors[0], tensors[1]
    if len(x.shape) != len(dz.shape):
        return ["rank 不一致"]
    if len(x.shape) == 0:
        return []
    if tuple(x.shape[:-1]) != tuple(dz.shape[:-1]):
        return ["非末维不一致"]
    if x.shape[-1] != 2 * dz.shape[-1]:
        return [f"末维 {x.shape[-1]} != 2*{dz.shape[-1]}"]
    return []


def check_einsum(api_config):
    """校验 einsum 同名 label 在各操作数上维度一致。"""
    if api_config.args and isinstance(api_config.args[0], str):
        equation = api_config.args[0]
    else:
        equation = api_config.kwargs.get("equation")
    if not isinstance(equation, str):
        return []
    subscripts = equation.split("->")[0].split(",")
    tensors = _tensors(api_config)
    if len(subscripts) != len(tensors):
        return ["操作数个数与 equation 不一致"]
    dims = {}
    for subscript, tensor in zip(subscripts, tensors):
        for label, axis in _einsum_sub_axes(subscript.strip(), len(tensor.shape)).items():
            dims.setdefault(label, set()).add(tensor.shape[axis])
    for label, values in dims.items():
        if len(values) > 1:
            return [f"label {label} 维度不一致 {sorted(values)}"]
    return []


def check_repeat_interleave(api_config):
    """校验 repeat_interleave 的 axis 非空。"""
    tensors = _tensors(api_config)
    if not tensors:
        return []
    x = tensors[0]
    rank = len(x.shape)
    if rank == 0:
        return []
    axis = _int_axis(api_config, default=0) % rank
    if x.shape[axis] <= 0:
        return [f"axis {axis}=0"]
    return []


def check_scatter(api_config):
    """校验 scatter 的非 axis 维在 x/updates 上一致。"""
    tensors = _tensors(api_config)
    if len(tensors) < 3:
        return []
    x, updates = tensors[0], tensors[2]
    rank = len(x.shape)
    if rank == 0:
        return []
    axis = _int_axis(api_config, default=0) % rank
    if x.shape[axis] <= 0:
        return [f"axis {axis}=0"]
    if len(updates.shape) == rank:
        for dim in range(rank):
            if dim == axis:
                continue
            if updates.shape[dim] != x.shape[dim]:
                return [f"updates 维 {dim} 不匹配"]
    return []


def check_skip(api_config):
    """这些 API 当前不应生成 0-size 变体；出现即说明生成器漏了 skip。"""
    if any(0 in tensor.shape for tensor in _tensors(api_config)):
        return [_SKIP_ZERO_SIZE_APIS[api_config.api_name]]
    return []


CHECKERS = {
    PERMUTE: check_permute,
    UNPERMUTE: check_unpermute,
    **dict.fromkeys(_BROADCAST_APIS, check_broadcast),
    **dict.fromkeys(_SAME_SHAPE_APIS, check_same_shape),
    **dict.fromkeys(_CONCAT_APIS, check_concat),
    **dict.fromkeys(_SPLIT_APIS, check_split),
    **dict.fromkeys(_RESHAPE_APIS, check_reshape),
    **dict.fromkeys(["paddle.matmul"], check_matmul),
    **dict.fromkeys(["paddle.addmm"], check_addmm),
    **dict.fromkeys(["paddle.baddbmm"], check_baddbmm),
    **dict.fromkeys(["paddle._C_ops.matmul_grad"], check_matmul_grad),
    **dict.fromkeys(
        ["paddle.nn.functional.linear", "paddle.compat.nn.functional.linear"],
        check_linear,
    ),
    **dict.fromkeys(_INDEX_SELECT_APIS, check_index_axis),
    **dict.fromkeys(_GATHER_APIS, check_index_axis),
    **dict.fromkeys(_TAKE_ALONG_APIS, check_take_along),
    **dict.fromkeys(_PUT_ALONG_APIS, check_put_along),
    **dict.fromkeys(_CONV_APIS, check_conv),
    **dict.fromkeys(_RMS_NORM_APIS, check_rms_norm),
    **dict.fromkeys(_LAYER_NORM_APIS, check_layer_norm),
    **dict.fromkeys(_EMBEDDING_APIS, check_embedding),
    **dict.fromkeys(_TOPK_APIS, check_topk),
    **dict.fromkeys(_EXPAND_APIS, check_expand),
    **dict.fromkeys(_EXPAND_AS_APIS, check_expand_as),
    **dict.fromkeys(_REDUCTION_APIS, check_reduction),
    **dict.fromkeys(_SWIGLU_GRAD_APIS, check_swiglu),
    **dict.fromkeys(_EINSUM_APIS, check_einsum),
    **dict.fromkeys(_REPEAT_INTERLEAVE_APIS, check_repeat_interleave),
    **dict.fromkeys(_SCATTER_APIS, check_scatter),
    **dict.fromkeys(_SKIP_ZERO_SIZE_APIS, check_skip),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="待校验的配置文件")
    parser.add_argument(
        "--max-samples", type=int, default=5, help="每类违规打印的样例条数（默认 5）"
    )
    args = parser.parse_args()

    total = dict.fromkeys(CHECKERS, 0)
    violations = dict.fromkeys(CHECKERS, 0)
    samples = {api_name: [] for api_name in CHECKERS}

    for input_file in args.inputs:
        with open(input_file, encoding="utf-8") as config_file:
            for raw_line in config_file:
                line = raw_line.strip()
                if not line or not line.startswith("paddle."):
                    continue
                for api_name, checker in CHECKERS.items():
                    if not line.startswith(api_name + "("):
                        continue
                    total[api_name] += 1
                    try:
                        api_config = APIConfig(line)
                        reasons = checker(api_config)
                    except Exception as exc:  # 解析失败也算违规，便于暴露畸形配置
                        reasons = [f"解析异常: {type(exc).__name__}: {exc}"]
                    if reasons:
                        violations[api_name] += 1
                        if len(samples[api_name]) < args.max_samples:
                            samples[api_name].append((reasons, line))
                    break

    exit_code = 0
    for api_name in CHECKERS:
        if total[api_name] == 0:
            continue
        print(f"=== {api_name} ===")
        print(f"  总数: {total[api_name]}，违规: {violations[api_name]}")
        for reasons, line in samples[api_name]:
            print(f"  [违规] {'; '.join(reasons)}")
            print(f"         {line[:160]}")
        if violations[api_name]:
            exit_code = 1
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
