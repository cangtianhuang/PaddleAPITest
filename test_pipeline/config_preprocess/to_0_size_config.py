from __future__ import annotations

import argparse
import copy
import heapq
import math
import os
import tempfile
from typing import NamedTuple

import numpy
import paddle
from tester.api_config.parser import APIConfig
from tester.input_generation.tensor_config import TensorConfig
from tqdm import tqdm


def is_0_size_tensor(tensor_config):
    return any(i == 0 for i in tensor_config.shape)


def is_0D_tensor(tensor_config):
    return len(tensor_config.shape) == 0


def get_tensor_configs(api_config):
    # 只展开参数容器，不改变 parser 对嵌套值的既有边界。
    tensor_configs = []
    for arg_config in api_config.args:
        if isinstance(arg_config, TensorConfig):
            tensor_configs.append(arg_config)
        elif isinstance(arg_config, (list, tuple)):
            for j in range(len(arg_config)):
                if isinstance(arg_config[j], TensorConfig):
                    tensor_configs.append(arg_config[j])

    for _key, arg_config in api_config.kwargs.items():
        if isinstance(arg_config, TensorConfig):
            tensor_configs.append(arg_config)
        elif isinstance(arg_config, (list, tuple)):
            for j in range(len(arg_config)):
                if isinstance(arg_config[j], TensorConfig):
                    tensor_configs.append(arg_config[j])
    return tensor_configs


def _matching_close(text, start, opening, closing):
    """返回嵌套括号的结束位置，字符串内容中的括号不参与配对。"""
    # 需要跳过字符串中的括号，否则 callable 或字符串参数会破坏定位。
    depth = 0
    quote = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in ('"', "'"):
            quote = char
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_top_level_calls(text):
    """将一行中连续的顶层 paddle.* 调用无损拆分。"""
    calls = []
    cursor = 0
    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text):
            break
        if not text.startswith("paddle.", cursor):
            raise ValueError("顶层调用结束后存在无法识别的内容")

        opening = text.find("(", cursor + len("paddle."))
        next_call = text.find("paddle.", cursor + len("paddle."))
        if opening < 0 or (next_call >= 0 and next_call < opening):
            raise ValueError("顶层 paddle.* 调用缺少左括号")
        closing = _matching_close(text, opening, "(", ")")
        if closing is None:
            raise ValueError("顶层 paddle.* 调用括号不匹配")
        calls.append(text[cursor : closing + 1])
        cursor = closing + 1
    return calls


def iter_api_configs(config_path):
    """逐行解析配置，并拆分粘连的顶层 API 调用。"""
    with open(config_path, encoding="utf-8") as config_file:
        for raw_line in config_file:
            config = raw_line.strip()
            if config and config.startswith("paddle."):
                for call in _split_top_level_calls(config):
                    yield APIConfig(call)


def _find_tensor_shape_spans(config):
    """记录规范化配置中每个 Tensor shape 列表的字符区间。"""
    # 偏移区间只覆盖 shape 列表，保留 Tensor 外层语法和 dtype 文本。
    spans = []
    search_from = 0
    marker = "Tensor("
    while True:
        tensor_start = config.find(marker, search_from)
        if tensor_start < 0:
            return spans
        shape_start = tensor_start + len(marker)
        size_prefix = "paddle.Size("
        if config.startswith(size_prefix, shape_start):
            shape_start += len(size_prefix)
        while shape_start < len(config) and config[shape_start].isspace():
            shape_start += 1
        if shape_start >= len(config) or config[shape_start] != "[":
            search_from = tensor_start + len(marker)
            continue
        shape_end = _matching_close(config, shape_start, "[", "]")
        if shape_end is None:
            return []
        spans.append((shape_start, shape_end + 1))
        search_from = shape_end + 1


def _selected_positions(tensor_configs, collapsed):
    """返回逐位置枚举的 Tensor 维度位置，collapsed 内的下标交由分档取样覆盖。"""
    return [
        (index, axis)
        for index, tensor in enumerate(tensor_configs)
        if index not in collapsed
        for axis in range(len(tensor.shape))
    ]


# 同质容器的逐位置枚举产出 O(N²) 文本，而这 N 个变体走的 kernel 分档完全相同。
# 阈值取 256 使历史基线（同质列表最大 216 元素）的输出保持不变。
HOMOGENEOUS_CONTAINER_LIMIT = 256


class FoldSpec(NamedTuple):
    """单个 API 的折叠规格。取样表只在推导它的那个 kernel 上成立，故按 API 隔离。"""

    # (容器长度, 置 0 元素个数)，用于命中 kernel 的输入个数分档边界。
    lengths: tuple[tuple[int, int], ...]


# concat 前向按有效输入数 M 分 4/8/16/32/64/128/default 七档，反向按原长度 N+1
# 分 <=4/8/16/32/64/else 六档；长度 10 还是 axis==0 直接拷贝与 functor 的边界。
# 反向前缀和可观察 0 宽分段的位置，因此每组样本都覆盖容器首尾。
_CONCAT_FOLD_SPEC = FoldSpec(
    lengths=(
        (2, 1),  # 反向 limit=3，kFixed4 档内最小可用长度（N=1 时输出全 0 会提前返回）
        (3, 1),  # 反向 limit=4，kFixed4 上边界
        (4, 1),  # 反向 limit=5，kFixed8 下边界
        (7, 1),  # 反向 limit=8，kFixed8 上边界
        (8, 1),  # 反向 limit=9，kFixed16 下边界
        (9, 1),  # 前后向直接拷贝旁路的上边界（axis==0 时）
        (10, 9),  # M=1，前向档 4 下边界；旁路下边界，functor 内只剩单个有效输入
        (10, 6),  # M=4，前向档 4 上边界
        (10, 5),  # M=5，前向档 8 下边界
        (10, 2),  # M=8，前向档 8 上边界
        (10, 1),  # M=9，前向档 16 下边界
        (15, 1),  # 反向 limit=16，kFixed16 上边界
        (16, 1),  # 反向 limit=17，kFixed32 下边界
        (17, 1),  # M=16，前向档 16 上边界
        (18, 1),  # M=17，前向档 32 下边界
        (31, 1),  # 反向 limit=32，kFixed32 上边界
        (32, 1),  # 反向 limit=33，kFixed64 下边界
        (33, 1),  # M=32，前向档 32 上边界
        (34, 1),  # M=33，前向档 64 下边界
        (63, 1),  # 反向 limit=64，kFixed64 上边界
        (64, 1),  # 反向 limit=65，kVariableLength 下边界
        (65, 1),  # M=64，前向档 64 上边界
        (66, 1),  # M=65，前向档 128 下边界
        (129, 1),  # M=128，前向档 128 上边界
        (130, 1),  # M=129，前向 default 档下边界；档内与任意更大的 M 等价
    )
)

# add_n 只有 in_num==2 的 Eigen 特化；一般路径会用最后一个 Tensor 覆盖 lod_length，
# 所以首尾位置都要覆盖。长度 10 是一般多输入路径的代表值，不对应新模板分档。
_ADD_N_FOLD_SPEC = FoldSpec(
    lengths=(
        (2, 1),  # in_num==2 特化，首尾分别命中 length_1==0 与 length_0==0 两个分支
        (2, 2),  # in_num==2 特化，两侧皆 0，三个分支都不进入
        (3, 1),  # in_num==2 分界的另一侧，转入一般路径
        (10, 1),  # 一般路径的多输入代表值，覆盖 in_data 剔除后个数大于 2 的情形
    )
)

# 折叠规格逐 API 注册。取样表是从具体 kernel 的分支反推的，跨 API 复用既会漏掉本算子
# 独有的分支，也会让本算子背上别人的边界，因此未注册的 API 一律不折叠、只告警。
_API_FOLD_SPECS = {
    "paddle.add_n": _ADD_N_FOLD_SPEC,
    "paddle.concat": _CONCAT_FOLD_SPEC,
}

# 记录被折叠的 API 及配置条数，供收尾汇总；语义与 apis_map 一致，为模块级状态。
folded_apis = {}

# 记录容器超限但未注册折叠规格的 API，收尾告警提示其输出仍是 O(N²)。
unfolded_apis = {}


def _zero_placements(length, zero_count):
    """返回容器首尾的置 0 下标；全置 0 时去重。"""
    head = frozenset(range(zero_count))
    tail = frozenset(range(length - zero_count, length))
    return (head,) if head == tail else (head, tail)


class TensorContainer(NamedTuple):
    """纯 Tensor 容器在扁平 Tensor 列表中的位置及其参数所有权。"""

    is_kwargs: bool
    key: int | str
    start: int
    count: int


def _oversized_containers(api_config, tensor_configs):
    """定位元素超限且 shape/dtype 相同的纯 Tensor 容器。"""
    oversized = []
    offset = 0
    for is_kwargs, items in (
        (False, enumerate(api_config.args)),
        (True, api_config.kwargs.items()),
    ):
        for key, arg_config in items:
            if isinstance(arg_config, TensorConfig):
                offset += 1
                continue
            if not isinstance(arg_config, (list, tuple)):
                continue

            tensor_count = sum(isinstance(item, TensorConfig) for item in arg_config)
            start = offset
            offset += tensor_count
            if tensor_count != len(arg_config) or tensor_count <= HOMOGENEOUS_CONTAINER_LIMIT:
                continue
            tensors = tensor_configs[start : start + tensor_count]
            first = tensors[0]
            if all(
                tensor.shape == first.shape and tensor.dtype == first.dtype for tensor in tensors
            ):
                oversized.append(TensorContainer(is_kwargs, key, start, tensor_count))
    return oversized


def _length_sampled_variants(api_config, container, spec):
    """按 kernel 输入个数分档的边界取样，替代超长同质容器的逐位置枚举。"""
    work_api_config = copy.deepcopy(api_config)
    owner = work_api_config.kwargs if container.is_kwargs else work_api_config.args
    values = owner[container.key]
    element = values[0]
    for axis in range(len(element.shape)):
        zero_element = copy.deepcopy(element)
        zero_element.shape[axis] = 0
        for length, zero_count in spec.lengths:
            for zeros in _zero_placements(length, zero_count):
                # 容器内元素签名一致，序列化只读取 shape 与 dtype，可共享同一对象。
                owner[container.key] = type(values)(
                    [zero_element if position in zeros else element for position in range(length)]
                )
                yield str(work_api_config)


def _replace_shape_spans(config, spans, replacements):
    """按位置替换 shape，避免为每个候选重新解析 APIConfig。"""
    # 按原始区间拼接，避免正则替换同形状 Tensor 时误伤其他位置。
    chunks = []
    cursor = 0
    for index, (start, end) in enumerate(spans):
        chunks.append(config[cursor:start])
        chunks.append(str(replacements.get(index, config[start:end])))
        cursor = end
    chunks.append(config[cursor:])
    return "".join(chunks)


def _object_variants(api_config, collapsed, excluded=frozenset()):
    """字符串定位失败时的兼容路径；0-D 标量不参与置 0。"""
    # 仅定位失败时使用对象回退，且整个配置生命周期只复制一次。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)
    skipped = collapsed | excluded
    eligible = [
        (index, tensor) for index, tensor in enumerate(work_tensors) if index not in skipped
    ]
    if not eligible:
        return
    for tensor_index, axis in _selected_positions(work_tensors, skipped):
        tensor = work_tensors[tensor_index]
        old_value = tensor.shape[axis]
        tensor.shape[axis] = 0
        try:
            yield str(work_api_config)
        finally:
            tensor.shape[axis] = old_value
    eligible_tensors = [tensor for _index, tensor in eligible]
    same_rank = all(
        len(tensor.shape) == len(eligible_tensors[0].shape) for tensor in eligible_tensors
    )
    if same_rank:
        for axis in range(len(eligible_tensors[0].shape)):
            old_values = [tensor.shape[axis] for tensor in eligible_tensors]
            try:
                for tensor in eligible_tensors:
                    tensor.shape[axis] = 0
                yield str(work_api_config)
            finally:
                for tensor, old_value in zip(eligible_tensors, old_values, strict=True):
                    tensor.shape[axis] = old_value

    # 单输入或严格同形状时，整体置 0 / 只留末维仍满足跨输入契约，补足空 tensor 覆盖。
    shape_equal_here = all(
        tuple(tensor.shape) == tuple(eligible_tensors[0].shape) for tensor in eligible_tensors
    )
    if len(eligible_tensors) == 1 or shape_equal_here:
        old_shapes = [list(tensor.shape) for tensor in eligible_tensors]
        try:
            for tensor in eligible_tensors:
                tensor.shape[:] = [0] * len(tensor.shape)
            yield str(work_api_config)
        finally:
            for tensor, old_shape in zip(eligible_tensors, old_shapes, strict=True):
                tensor.shape[:] = old_shape
        if all(len(tensor.shape) >= 2 for tensor in eligible_tensors):
            try:
                for tensor in eligible_tensors:
                    for axis in range(len(tensor.shape) - 1):
                        tensor.shape[axis] = 0
                yield str(work_api_config)
            finally:
                for tensor, old_shape in zip(eligible_tensors, old_shapes, strict=True):
                    tensor.shape[:] = old_shape
        # rank>=3 时补“只保留某一维”的多轴空组合，覆盖 [N,0,0]/[0,N,0] 等路径。
        rank = len(eligible_tensors[0].shape)
        if same_rank and rank >= 3:
            for keep_axis in range(rank - 1):
                try:
                    for tensor, original in zip(eligible_tensors, old_shapes, strict=True):
                        tensor.shape[:] = [
                            original[keep_axis] if dim == keep_axis else 0
                            for dim in range(len(tensor.shape))
                        ]
                    yield str(work_api_config)
                finally:
                    for tensor, old_shape in zip(eligible_tensors, old_shapes, strict=True):
                        tensor.shape[:] = old_shape


def _position_variants(
    api_config,
    tensor_configs,
    canonical_config,
    spans,
    shape_equal,
    collapsed,
    excluded=frozenset(),
):
    """按位置生成样本，共用字符串快速路径和对象回退路径的覆盖规则。"""
    if len(spans) != len(tensor_configs):
        yield from _object_variants(api_config, collapsed, excluded)
        return

    # skipped 同时包含容器折叠下标与 0-D 标量下标，只对剩余 Tensor 生成。
    skipped = collapsed | excluded
    eligible = [
        (index, tensor) for index, tensor in enumerate(tensor_configs) if index not in skipped
    ]
    if not eligible:
        return
    for tensor_index, axis in _selected_positions(tensor_configs, skipped):
        shape = list(tensor_configs[tensor_index].shape)
        shape[axis] = 0
        yield _replace_shape_spans(canonical_config, spans, {tensor_index: shape})

    eligible_tensors = [tensor for _index, tensor in eligible]
    if shape_equal and len(eligible_tensors) >= 2:
        for axis in range(len(eligible_tensors[0].shape)):
            replacements = {
                index: [*tensor.shape[:axis], 0, *tensor.shape[axis + 1 :]]
                for index, tensor in eligible
            }
            yield _replace_shape_spans(canonical_config, spans, replacements)

    # 单输入或严格同形状时，整体置 0 / 只留末维不会破坏跨输入形状契约。
    if len(eligible_tensors) == 1 or shape_equal:
        yield _replace_shape_spans(
            canonical_config,
            spans,
            {index: [0] * len(tensor.shape) for index, tensor in eligible},
        )
        if all(len(tensor.shape) >= 2 for tensor in eligible_tensors):
            yield _replace_shape_spans(
                canonical_config,
                spans,
                {
                    index: [0] * (len(tensor.shape) - 1) + [tensor.shape[-1]]
                    for index, tensor in eligible
                },
            )
        # rank>=3 时补“只保留某一维”的多轴空组合，覆盖 [N,0,0]/[0,N,0] 等路径。
        rank = len(eligible_tensors[0].shape)
        if all(len(tensor.shape) == rank for tensor in eligible_tensors) and rank >= 3:
            for keep_axis in range(rank - 1):
                yield _replace_shape_spans(
                    canonical_config,
                    spans,
                    {
                        index: [
                            tensor.shape[keep_axis] if dim == keep_axis else 0
                            for dim in range(len(tensor.shape))
                        ]
                        for index, tensor in eligible
                    },
                )


# moe_permute/moe_unpermute 的 token 维与非 Tensor 参数强耦合：permute 的 tokens_per_expert
# 之和必须等于 token 数，unpermute 的 total_zipped_tokens 必须等于 zipped 组的行数。逐位置置 0
# 无法感知这层耦合，会产出自相矛盾的配置（unpermute 直接维度报错，permute 语义失真）。且实测
# 这两个算子的特征维置 0 一律被 kernel 拒绝（hidden 维与 topk 都要求 > 0），故只发 token 维变体。
def _zero_len_list_param(work_api_config, name):
    """将命名 list 参数（位置或 kwarg）整体置 0，保留长度。"""
    if name in work_api_config.kwargs and isinstance(work_api_config.kwargs[name], list):
        work_api_config.kwargs[name] = [0] * len(work_api_config.kwargs[name])
        return
    for index, value in enumerate(work_api_config.args):
        if isinstance(value, list):
            work_api_config.args[index] = [0] * len(value)
            return


def _set_int_param(work_api_config, name, value, positional_index):
    """将命名标量参数（kwarg 优先，否则按固定位置）设为 value。"""
    if name in work_api_config.kwargs:
        work_api_config.kwargs[name] = value
        return
    if positional_index < len(work_api_config.args) and isinstance(
        work_api_config.args[positional_index], int
    ):
        work_api_config.args[positional_index] = value


def _find_tokens_per_expert(api_config):
    """返回 (owner, key) 指向 tokens_per_expert 列表（kwarg 优先，否则位置）；找不到返回 (None, None)。"""
    if "tokens_per_expert" in api_config.kwargs and isinstance(
        api_config.kwargs["tokens_per_expert"], list
    ):
        return api_config.kwargs, "tokens_per_expert"
    for index, value in enumerate(api_config.args):
        if isinstance(value, list):
            return api_config.args, index
    return None, None


def _moe_permute_variants(api_config):
    tensor_indices = [
        index for index, value in enumerate(api_config.args) if isinstance(value, TensorConfig)
    ]
    if not tensor_indices:
        return

    # 位置 1：token 数置 0——所有 Tensor 的 axis0 归零，tokens_per_expert 同步整体置 0。
    work_api_config = copy.deepcopy(api_config)
    for index in tensor_indices:
        work_api_config.args[index].shape[0] = 0
    _zero_len_list_param(work_api_config, "tokens_per_expert")
    yield str(work_api_config)

    # 位置 2：空专家——单个 tokens_per_expert[i] 置 0（T 与所有 Tensor 不变）。sum 只会变
    # 小仍合法，输入规则会按新分布重造 routemap，TE 参考的一致性校验天然通过。
    # 专家之间仅差在前缀偏移，首/尾两个位置已覆盖 offset 全移与不移两种边界，故只取首尾。
    owner, key = _find_tokens_per_expert(api_config)
    if owner is not None:
        counts = owner[key]
        for expert_index in sorted({0, len(counts) - 1}) if counts else ():
            if counts[expert_index] == 0:
                continue
            variant = copy.deepcopy(api_config)
            variant_owner, variant_key = _find_tokens_per_expert(variant)
            if variant_owner is None:
                continue
            new_counts = list(variant_owner[variant_key])
            new_counts[expert_index] = 0
            variant_owner[variant_key] = new_counts
            yield str(variant)


# unpermute 有两个独立 token 维：permuted 组 {arg0, arg3} 与 zipped 组 {arg1, arg2}。实测只置
# 其一或同时置 0 均被 kernel 接受，故三种边界都发；zipped 组置 0 时联动 total_zipped_tokens。
_UNPERMUTE_PERMUTED_GROUP = (0, 3)
_UNPERMUTE_ZIPPED_GROUP = (1, 2)


def _moe_unpermute_variants(api_config):
    if len(api_config.args) < 4 or not all(
        isinstance(api_config.args[index], TensorConfig) for index in range(4)
    ):
        return
    zipped_rows = api_config.args[_UNPERMUTE_ZIPPED_GROUP[0]].shape[0]

    def build(zero_groups, total_zipped_tokens):
        work_api_config = copy.deepcopy(api_config)
        for group in zero_groups:
            for index in group:
                work_api_config.args[index].shape[0] = 0
        # total_zipped_tokens 的位置形固定紧跟在 4 个 Tensor 之后。
        _set_int_param(work_api_config, "total_zipped_tokens", total_zipped_tokens, 4)
        return str(work_api_config)

    yield build((_UNPERMUTE_PERMUTED_GROUP,), zipped_rows)  # 仅 permuted 组置 0
    yield build((_UNPERMUTE_ZIPPED_GROUP,), 0)  # 仅 zipped 组置 0
    yield build((_UNPERMUTE_PERMUTED_GROUP, _UNPERMUTE_ZIPPED_GROUP), 0)  # 两组同置 0


# 逐 API 注册耦合生成器；未注册的 API 一律走下方通用逐位置枚举，行为字节不变。
_COUPLED_API_SPECS = {
    "paddle.nn.functional.moe_permute": _moe_permute_variants,
    "paddle.nn.functional.moe_unpermute": _moe_unpermute_variants,
}


# ---------------------------------------------------------------------------
# 通用 0-size 契约耦合
#
# 历史 debugB（多个 1M 模型）里 0size 变体的绝大多数 config_input 都来自
# “逐位置只置 0 一个 Tensor、其它耦合输入不同步”。下面按算子契约生成合法变体，
# 同时尽量保留多样的置 0 位置（batch / 序列 / 特征 / 合同维），因为 0size 的目的
# 是探测 kernel 对空输入是否鲁棒，覆盖越全越好：
#   - 广播族：置 0 后把其它输入右对齐的同维同步为 0（原本为 1 的保留）；
#   - 同形状族：所有输入同一维一起置 0，并补“整体置 0 / 只留末维”两种空 tensor；
#   - 拼接族：拼接轴可单独置 0，非拼接轴必须所有输入一起置 0；
#   - matmul / linear / addmm / baddbmm / matmul_grad：只在 K/batch 同步、或只缩 M/N
#     的方向上置 0（M/N 单边置 0 合法，K 必须双侧同步）；
#   - reshape / view：输入 numel 与目标 shape 同时归零（保留 -1 或把目标维置 0）；
#   - split：非 split 轴直接置 0；split 轴置 0 时 sections 同步全 0（int 段天然整除 0）；
#   - gather / index_select / gather_nd / take_along_axis：清空 index（或同步非索引轴），
#     不把被索引轴清零，避免索引域为空；
#   - conv / norm / interpolate：只清 batch 与前导维，不动通道/卷积核/归一化维；
#   - embedding：清空 ids，不动 weight.num_embeddings；
#   - topk / expand / expand_as / reduction：只清合法维；
#   - 真正无法安全推导或语料本身签名非法的 API 才 skip。
# 命中不了上述契约的 API 仍走原来的逐位置枚举，行为保持兼容。
# ---------------------------------------------------------------------------

# 广播族：二元 elementwise，以及 a/b 同形状但 weight/mask 可广播的 lerp/where 等。
_BROADCAST_APIS = {
    "paddle.Tensor.__add__",
    "paddle.Tensor.__and__",
    "paddle.Tensor.__eq__",
    "paddle.Tensor.__ge__",
    "paddle.Tensor.__gt__",
    "paddle.Tensor.__le__",
    "paddle.Tensor.__lt__",
    "paddle.Tensor.__mul__",
    "paddle.Tensor.__ne__",
    "paddle.Tensor.__or__",
    "paddle.Tensor.__sub__",
    "paddle.Tensor.__truediv__",
    "paddle.Tensor.add",
    "paddle.Tensor.subtract",
    "paddle.Tensor.multiply",
    "paddle.Tensor.divide",
    "paddle.Tensor.masked_fill",
    "paddle.Tensor.add_",
    "paddle.Tensor.multiply_",
    "paddle.Tensor.subtract_",
    "paddle.Tensor.divide_",
    "paddle.Tensor.masked_fill_",
    "paddle.add",
    "paddle.subtract",
    "paddle.multiply",
    "paddle.divide",
    "paddle._C_ops.add",
    "paddle.lerp",
    "paddle.logaddexp",
    "paddle.maximum",
    "paddle.minimum",
    "paddle.where",
}

# 原地算子要求输出形状等于 self，置 0 其它输入时必须同步 self 的对应维。
_INPLACE_BROADCAST_APIS = {
    "paddle.Tensor.add_",
    "paddle.Tensor.multiply_",
    "paddle.Tensor.subtract_",
    "paddle.Tensor.divide_",
    "paddle.Tensor.masked_fill_",
}

# 所有输入必须同形状的容器算子。
_SAME_SHAPE_APIS = {
    "paddle.add_n",
    # BCE 要求 X 与 Label 除最后一维外形状完全一致，不能按广播保留 1 维。
    "paddle.nn.functional.binary_cross_entropy_with_logits",
    "paddle.stack",
}

# 拼接族：只有拼接轴可以单边缩短，非拼接轴必须所有输入一致。
_CONCAT_APIS = {
    "paddle.cat",
    "paddle.concat",
}

# reshape/view 的目标 shape 必须与输入 numel 守恒。
_RESHAPE_APIS = {
    "paddle.reshape",
    "paddle.Tensor.reshape",
    "paddle.Tensor.view",
}

# split 的 sections 之和必须等于 split 轴长度。
_SPLIT_APIS = {
    "paddle.split",
    "paddle.Tensor.split",
}

# 索引族：索引值必须落在被索引轴的范围里；清空 index 天然合法。
_INDEX_SELECT_APIS = {
    "paddle.index_select",
}
_GATHER_APIS = {
    "paddle.gather",
}
_GATHER_ND_APIS = {
    "paddle.gather_nd",
}
_TAKE_ALONG_APIS = {
    "paddle.take_along_axis",
}
_PUT_ALONG_APIS = {
    "paddle.put_along_axis",
    "paddle.Tensor.put_along_axis",
    "paddle.Tensor.put_along_axis_",
}

# 卷积：通道数、卷积核和空间尺寸都可能被 kernel 要求 >0，只清 batch。
_CONV_APIS = {
    "paddle.nn.functional.conv1d",
    "paddle.nn.functional.conv2d",
    "paddle.nn.functional.conv3d",
    "paddle._C_ops.conv2d",
}

# 归一化：只清归一化维之前的前导（batch）维，归一化维必须与 Scale 一致。
_RMS_NORM_APIS = {
    "paddle.nn.functional.rms_norm",
}
_LAYER_NORM_APIS = {
    "paddle.nn.functional.layer_norm",
    "paddle._C_ops.layer_norm",
}

# embedding：num_embeddings 必须 >0，清空 ids 得到空输出。
_EMBEDDING_APIS = {
    "paddle.nn.functional.embedding",
}

# topk：k 必须 >=1 且不超过轴长；只清非 select 轴。
_TOPK_APIS = {
    "paddle.topk",
    "paddle.Tensor.topk",
}

# expand/expand_as：目标维必须等于源维或源维为 1；同时把源维与目标维置 0 最稳。
_EXPAND_APIS = {
    "paddle.Tensor.expand",
}
_EXPAND_AS_APIS = {
    "paddle.Tensor.expand_as",
}

# 归约：归约轴为 0 时无定义；只清非归约轴。
_REDUCTION_APIS = {
    "paddle.max",
    "paddle.min",
    "paddle.Tensor.max",
    "paddle.Tensor.min",
    "paddle.quantile",
}

# swiglu_grad 的 dz 与 x 除末维外形状一致，末维满足 x = 2 * dz。
_SWIGLU_GRAD_APIS = {
    "paddle._C_ops.swiglu_grad",
}

# getitem 的索引若是 Tensor，清空索引得到空结果（#747 已放行 0-size 索引）。
_GETITEM_APIS = {
    "paddle.Tensor.__getitem__",
}

# interpolate：只清 batch，通道/长度维不动。
_INTERPOLATE_APIS = {
    "paddle.nn.functional.interpolate",
}

# fused_linear_param_grad_add 的 x/dout 与 weight/dweight 形状分别耦合。
_FUSED_LINEAR_GRAD_APIS = {
    "paddle._C_ops.fused_linear_param_grad_add",
}

# repeat_interleave：只清非 axis 维，避免 repeats 与轴长不匹配。
_REPEAT_INTERLEAVE_APIS = {
    "paddle.repeat_interleave",
}

# scatter：只清非 axis 维，并同步 updates 的对应维。
_SCATTER_APIS = {
    "paddle.scatter",
}

# einsum：同一 label 的维度必须一致；按 label 在所有出现它的操作数上同步置 0。
_EINSUM_APIS = {
    "paddle.einsum",
}

# 真正无法安全推导或语料本身签名非法的 API：不生成 0-size 变体。
_SKIP_ZERO_SIZE_APIS = {
    "paddle.Tensor.__nonzero__": "只接受单元素 Tensor",
    "paddle.Tensor.__setitem__": "value/index 需与目标切片形状耦合",
    "paddle.Tensor.item": "只接受单元素 Tensor",
    "paddle._C_ops._run_custom_op": "自定义算子存在未建模的跨输入行数耦合",
    "paddle.incubate.nn.functional.fused_act_dequant": "X 的行列数都要求 >0",
    "paddle.full": "device 序号可能超出可见卡数",
}

skipped_zero_size_apis = {}


def _all_zero_variant(api_config):
    """所有 Tensor 的全部维度置 0，得到 numel==0 的空 tensor。"""
    work_api_config = copy.deepcopy(api_config)
    for tensor in get_tensor_configs(work_api_config):
        tensor.shape[:] = [0] * len(tensor.shape)
    return str(work_api_config)


def _leading_zero_variant(api_config):
    """保留末维、清空其余前导维，覆盖空 batch 但特征维非空的路径。"""
    work_api_config = copy.deepcopy(api_config)
    for tensor in get_tensor_configs(work_api_config):
        for axis in range(max(len(tensor.shape) - 1, 0)):
            tensor.shape[axis] = 0
    return str(work_api_config)


def _find_stateful_axis(api_config, default=0, names=("axis", "dim")):
    """按 kwarg → 位置参数的顺序定位 axis/dim。"""
    for name in names:
        value = api_config.kwargs.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    for value in api_config.args[1:]:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return default


def _normalize_axis(axis, rank):
    if not isinstance(axis, int) or isinstance(axis, bool):
        return None
    if not -rank <= axis < rank:
        return None
    return axis % rank


def _find_list_arg(api_config, start=1):
    """返回 (owner, key, value) 指向第一个 list/tuple 参数。"""
    for index in range(start, len(api_config.args)):
        value = api_config.args[index]
        if isinstance(value, (list, tuple)):
            return api_config.args, index, value
    for key, value in api_config.kwargs.items():
        if isinstance(value, (list, tuple)):
            return api_config.kwargs, key, value
    return None, None, None


def _build_broadcast_variant(api_config, tensor_index, axis):
    """按广播契约同步置 0：其它输入右对齐的同维若 >1 也置 0。"""
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)
    rank = len(work_tensors[tensor_index].shape)
    must_zero = {tensor_index}
    if api_config.api_name in _INPLACE_BROADCAST_APIS:
        must_zero.add(0)
    for index, tensor in enumerate(work_tensors):
        aligned_axis = axis - (rank - len(tensor.shape))
        if aligned_axis < 0:
            continue
        if index in must_zero or tensor.shape[aligned_axis] not in (0, 1):
            tensor.shape[aligned_axis] = 0
    work_tensors[tensor_index].shape[axis] = 0
    return str(work_api_config)


def _broadcast_variants(api_config):
    """按广播契约逐位置置 0，并补充整体/前导维为空。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    for tensor_index, axis in _selected_positions(tensor_configs, frozenset()):
        yield _build_broadcast_variant(api_config, tensor_index, axis)
    # 全部输入整体置 0：广播关系天然成立，覆盖 numel==0 的极端路径。
    yield _all_zero_variant(api_config)
    # 只保留末维：末维不变，广播关系不变，覆盖空 batch / 空序列。
    if all(len(tensor.shape) >= 2 for tensor in tensor_configs):
        yield _leading_zero_variant(api_config)


# concat/stack/add_n 要求所有输入 dtype 一致，trace 的隐式提升需要在这里补平。
def _unify_container_dtype(api_config):
    """容器的所有输入 dtype 必须一致；trace 隐式提升造成的混用按首个 dtype 归一。"""
    work_api_config = copy.deepcopy(api_config)
    tensors = get_tensor_configs(work_api_config)
    if len(tensors) < 2:
        return work_api_config
    # 首个 Tensor 的 dtype 作为容器基准，其余输入跟随。
    dtype = tensors[0].dtype
    if any(tensor.dtype != dtype for tensor in tensors):
        for tensor in tensors:
            tensor.dtype = dtype
    return work_api_config


def _same_shape_variants(api_config):
    """同形状族所有输入同轴置 0，并补充空 tensor。"""
    api_config = _unify_container_dtype(api_config)
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    rank = len(tensor_configs[0].shape)
    if any(len(tensor.shape) != rank for tensor in tensor_configs):
        return
    # 同形状族（stack/add_n/BCE）要求每个维度都一致；形状不一致的 base 本身非法。
    if any(tuple(tensor.shape) != tuple(tensor_configs[0].shape) for tensor in tensor_configs):
        return
    for axis in range(rank):
        work_api_config = copy.deepcopy(api_config)
        for tensor in get_tensor_configs(work_api_config):
            tensor.shape[axis] = 0
        yield str(work_api_config)
    yield _all_zero_variant(api_config)
    if rank >= 2:
        yield _leading_zero_variant(api_config)
    if rank >= 3:
        # 只保留某一维，覆盖 [N,0,0]/[0,N,0] 等多轴空组合（末维已由 leading 覆盖）。
        for keep_axis in range(rank - 1):
            work_api_config = copy.deepcopy(api_config)
            for tensor in get_tensor_configs(work_api_config):
                kept = tensor.shape[keep_axis]
                tensor.shape[:] = [
                    kept if dim == keep_axis else 0 for dim in range(len(tensor.shape))
                ]
            yield str(work_api_config)


def _concat_variants(api_config):
    """拼接轴可单边置 0，非拼接轴所有输入同步。"""
    api_config = _unify_container_dtype(api_config)
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    rank = len(tensor_configs[0].shape)
    if any(len(tensor.shape) != rank for tensor in tensor_configs):
        return
    axis = _normalize_axis(_find_stateful_axis(api_config, names=("axis", "dim")), rank)
    if axis is None:
        return
    for tensor_index, dim in _selected_positions(tensor_configs, frozenset()):
        work_api_config = copy.deepcopy(api_config)
        work_tensors = get_tensor_configs(work_api_config)
        if dim == axis:
            # 拼接轴只缩短单个输入是合法配置。
            work_tensors[tensor_index].shape[dim] = 0
        else:
            for tensor in work_tensors:
                tensor.shape[dim] = 0
        yield str(work_api_config)
    # 所有输入在拼接轴同时置 0：输出拼接轴为 0。
    work_api_config = copy.deepcopy(api_config)
    for tensor in get_tensor_configs(work_api_config):
        tensor.shape[axis] = 0
    yield str(work_api_config)
    # 所有输入清掉非拼接轴：拼接轴保留，非拼接维必须一致，一起置 0 合法。
    if rank >= 2:
        work_api_config = copy.deepcopy(api_config)
        for tensor in get_tensor_configs(work_api_config):
            for dim in range(rank):
                if dim != axis:
                    tensor.shape[dim] = 0
        yield str(work_api_config)
    yield _all_zero_variant(api_config)


def _matmul_effective_axes(shape, transpose):
    """返回矩阵有效形状里两个轴的下标：非转置 (row, col)，转置 (col, row)。"""
    if transpose:
        return len(shape) - 1, len(shape) - 2
    return len(shape) - 2, len(shape) - 1


def _matmul_batch_axis(rank, from_right):
    """右对齐 batch 维：from_right=0 表示倒数第一个 batch 维。"""
    index = rank - 2 - 1 - from_right
    return index if index >= 0 else None


def _matmul_flags(api_config, positional_start):
    """读取 transpose_x / transpose_y（kwarg 优先，否则位置 bool）。"""
    transpose_x = api_config.kwargs.get("transpose_x", False)
    transpose_y = api_config.kwargs.get("transpose_y", False)
    if not isinstance(transpose_x, bool):
        transpose_x = False
    if not isinstance(transpose_y, bool):
        transpose_y = False
    bools = [value for value in api_config.args[positional_start:] if isinstance(value, bool)]
    if len(bools) >= 1:
        transpose_x = bools[0]
    if len(bools) >= 2:
        transpose_y = bools[1]
    return transpose_x, transpose_y


def _matmul_variants(api_config):
    """matmul：K/batch 双侧同步，M/N 单边缩。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    x, y = tensor_configs[0], tensor_configs[1]
    if len(x.shape) < 2 or len(y.shape) < 2:
        return
    transpose_x, transpose_y = _matmul_flags(api_config, 2)
    x_row, x_col = _matmul_effective_axes(x.shape, transpose_x)
    y_row, y_col = _matmul_effective_axes(y.shape, transpose_y)
    # K 维必须双侧同步：x 的 col 与 y 的 row。
    max_batch = max(len(x.shape) - 2, len(y.shape) - 2)
    for from_right in range(max_batch):
        work_api_config = copy.deepcopy(api_config)
        work_x, work_y = get_tensor_configs(work_api_config)[:2]
        x_axis = _matmul_batch_axis(len(work_x.shape), from_right)
        y_axis = _matmul_batch_axis(len(work_y.shape), from_right)
        if x_axis is not None:
            work_x.shape[x_axis] = 0
        if y_axis is not None:
            work_y.shape[y_axis] = 0
        yield str(work_api_config)
    # 单边缩 M / N：输出对应维为 0，合法。
    work_api_config = copy.deepcopy(api_config)
    get_tensor_configs(work_api_config)[0].shape[x_row] = 0
    yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    get_tensor_configs(work_api_config)[1].shape[y_col] = 0
    yield str(work_api_config)
    # K 双侧置 0：输出形状不变，得到全 0 结果。
    work_api_config = copy.deepcopy(api_config)
    work_x, work_y = get_tensor_configs(work_api_config)[:2]
    work_x.shape[x_col] = 0
    work_y.shape[y_row] = 0
    yield str(work_api_config)
    yield _all_zero_variant(api_config)


def _linear_variants(api_config, torch_convention):
    """linear：batch/N/K 三个方向的安全置 0。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    x, weight = tensor_configs[0], tensor_configs[1]
    if len(x.shape) < 2 or len(weight.shape) != 2:
        return
    # paddle.linear 的 weight 是 [in, out]；compat 版沿用 torch 的 [out, in]。
    if torch_convention:
        out_axis, in_axis = 0, 1
    else:
        out_axis, in_axis = 1, 0
    out_size = weight.shape[out_axis]
    # 前导 batch 维置 0。
    for axis in range(len(x.shape) - 1):
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[axis] = 0
        yield str(work_api_config)
    if len(x.shape) - 1 >= 1:
        work_api_config = copy.deepcopy(api_config)
        work_x = get_tensor_configs(work_api_config)[0]
        for axis in range(len(work_x.shape) - 1):
            work_x.shape[axis] = 0
        yield str(work_api_config)
    # 输出特征维置 0：weight 与 bias 的 out 维同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)
    work_tensors[1].shape[out_axis] = 0
    if len(work_tensors) > 2:
        bias = work_tensors[2]
        if len(bias.shape) >= 1 and bias.shape[0] == out_size:
            bias.shape[0] = 0
    yield str(work_api_config)
    # 合同维 K 双侧置 0：输出形状不变。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)
    work_tensors[0].shape[-1] = 0
    work_tensors[1].shape[in_axis] = 0
    yield str(work_api_config)
    yield _all_zero_variant(api_config)


def _addmm_variants(api_config):
    """addmm：K 双侧，M/N 与 input 同步。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 3:
        return
    input_tensor, x, y = tensor_configs[0], tensor_configs[1], tensor_configs[2]
    if len(x.shape) != 2 or len(y.shape) != 2:
        return
    # K 双侧置 0 不改变输出形状，input 无需同步，任何 rank 都安全。
    work_api_config = copy.deepcopy(api_config)
    work_x, work_y = get_tensor_configs(work_api_config)[1:3]
    work_x.shape[1] = 0
    work_y.shape[0] = 0
    yield str(work_api_config)
    if len(input_tensor.shape) != 2:
        return
    # M 置 0：input 行与 x 行同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)
    work_tensors[0].shape[0] = 0
    work_tensors[1].shape[0] = 0
    yield str(work_api_config)
    # N 置 0：input 列与 y 列同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)
    work_tensors[0].shape[1] = 0
    work_tensors[2].shape[1] = 0
    yield str(work_api_config)
    yield _all_zero_variant(api_config)


def _baddbmm_variants(api_config):
    """baddbmm：batch/M/N/K 与 input 同步。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 3:
        return
    input_tensor, x, y = tensor_configs[0], tensor_configs[1], tensor_configs[2]
    if min(len(input_tensor.shape), len(x.shape), len(y.shape)) < 2:
        return
    # batch 维三者同步置 0。
    max_batch = min(len(input_tensor.shape), len(x.shape), len(y.shape)) - 2
    for from_right in range(max_batch):
        work_api_config = copy.deepcopy(api_config)
        work_tensors = get_tensor_configs(work_api_config)[:3]
        for tensor in work_tensors:
            axis = _matmul_batch_axis(len(tensor.shape), from_right)
            if axis is not None:
                tensor.shape[axis] = 0
        yield str(work_api_config)
    # M：input 与 x 的行同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)[:3]
    work_tensors[0].shape[-2] = 0
    work_tensors[1].shape[-2] = 0
    yield str(work_api_config)
    # N：input 与 y 的列同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)[:3]
    work_tensors[0].shape[-1] = 0
    work_tensors[2].shape[-1] = 0
    yield str(work_api_config)
    # K：x 列与 y 行同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)[:3]
    work_tensors[1].shape[-1] = 0
    work_tensors[2].shape[-2] = 0
    yield str(work_api_config)
    yield _all_zero_variant(api_config)


def _matmul_grad_variants(api_config):
    """matmul_grad：K/batch 同步，M/N 与 out_grad 同步。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 3:
        return
    x, y, out_grad = tensor_configs[0], tensor_configs[1], tensor_configs[2]
    if min(len(x.shape), len(y.shape), len(out_grad.shape)) < 2:
        return
    transpose_x, transpose_y = _matmul_flags(api_config, 3)
    if transpose_x or transpose_y:
        # 转置时 M/N 落在不同轴上，推导复杂，暂不生成避免误伤。
        return
    # batch 维三者同步置 0。
    max_batch = max(len(x.shape), len(y.shape), len(out_grad.shape)) - 2
    for from_right in range(max_batch):
        work_api_config = copy.deepcopy(api_config)
        work_tensors = get_tensor_configs(work_api_config)[:3]
        for tensor in work_tensors:
            axis = _matmul_batch_axis(len(tensor.shape), from_right)
            if axis is not None:
                tensor.shape[axis] = 0
        yield str(work_api_config)
    # M：x 行与 out_grad 行同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)[:3]
    work_tensors[0].shape[-2] = 0
    work_tensors[2].shape[-2] = 0
    yield str(work_api_config)
    # N：y 列与 out_grad 列同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)[:3]
    work_tensors[1].shape[-1] = 0
    work_tensors[2].shape[-1] = 0
    yield str(work_api_config)
    # K：x 列与 y 行同步。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)[:3]
    work_tensors[0].shape[-1] = 0
    work_tensors[1].shape[-2] = 0
    yield str(work_api_config)
    yield _all_zero_variant(api_config)


def _find_reshape_target(api_config):
    """定位 reshape/view 的目标 shape：返回 (owner, key, is_list)。"""
    for index in range(1, len(api_config.args)):
        if isinstance(api_config.args[index], (list, tuple)):
            return api_config.args, index, True
    for key in ("shape", "size"):
        if isinstance(api_config.kwargs.get(key), (list, tuple)):
            return api_config.kwargs, key, True
    # Tensor.view(x, -1, 13696) 的 shape 是若干位置 int。
    positions = [
        index
        for index in range(1, len(api_config.args))
        if isinstance(api_config.args[index], int) and not isinstance(api_config.args[index], bool)
    ]
    if positions and positions[0] == 1 and len(positions) == len(api_config.args) - 1:
        return api_config.args, positions, False
    return None, None, None


def _reshape_variants(api_config):
    """reshape/view：输入与目标 numel 同时归零。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    owner, key, is_list = _find_reshape_target(api_config)
    if owner is None:
        return
    target = list(owner[key]) if is_list else [api_config.args[index] for index in key]
    if not target:
        return
    has_infer = -1 in target

    def build(input_axes, mode):
        work_api_config = copy.deepcopy(api_config)
        work_tensor = get_tensor_configs(work_api_config)[0]
        for axis in input_axes:
            work_tensor.shape[axis] = 0
        work_owner, work_key, work_is_list = _find_reshape_target(work_api_config)
        if work_is_list:
            new_target = list(work_owner[work_key])
            if mode == "first":
                new_target[0] = 0
            elif mode == "last" and len(new_target) > 1:
                new_target[-1] = 0
            work_owner[work_key] = new_target
        else:
            positions = list(work_key)
            if mode == "first":
                work_owner[positions[0]] = 0
            elif mode == "last" and len(positions) > 1:
                work_owner[positions[-1]] = 0
        return str(work_api_config)

    for axis in range(len(tensor_configs[0].shape)):
        if has_infer:
            yield build([axis], "keep")
        else:
            yield build([axis], "first")
            if len(target) > 1:
                yield build([axis], "last")
    all_axes = list(range(len(tensor_configs[0].shape)))
    if has_infer:
        yield build(all_axes, "keep")
    else:
        yield build(all_axes, "first")


def _find_split_sections(api_config):
    """返回 (owner, key, is_list)。"""
    for index in range(1, len(api_config.args)):
        value = api_config.args[index]
        if isinstance(value, (list, tuple)):
            return api_config.args, index, True
        if isinstance(value, int) and not isinstance(value, bool):
            return api_config.args, index, False
    value = api_config.kwargs.get("num_or_sections")
    if isinstance(value, (list, tuple)):
        return api_config.kwargs, "num_or_sections", True
    if isinstance(value, int) and not isinstance(value, bool):
        return api_config.kwargs, "num_or_sections", False
    return None, None, None


def _split_variants(api_config):
    """split：非 split 轴直接置 0，split 轴同步 sections。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    x = tensor_configs[0]
    rank = len(x.shape)
    # split 的第 2 个位置参数是 sections，不能当成 axis；axis 只认 kwarg 或第 3 个位置参数。
    axis = api_config.kwargs.get("axis")
    if not isinstance(axis, int) and len(api_config.args) > 2:
        candidate = api_config.args[2]
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            axis = candidate
    if not isinstance(axis, int) or isinstance(axis, bool):
        axis = 0
    axis = _normalize_axis(axis, rank)
    if axis is None:
        return
    # 非 split 轴直接置 0：输出张量在该维为 0，sections 约束不受影响。
    for dim in range(rank):
        if dim == axis:
            continue
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[dim] = 0
        yield str(work_api_config)
    # split 轴置 0：list 段需要同步全 0，int 段天然整除 0。
    owner, key, is_list = _find_split_sections(api_config)
    if owner is None:
        return
    work_api_config = copy.deepcopy(api_config)
    get_tensor_configs(work_api_config)[0].shape[axis] = 0
    if is_list:
        work_owner, work_key, _ = _find_split_sections(work_api_config)
        if work_owner is not None:
            work_owner[work_key] = [0] * len(work_owner[work_key])
    yield str(work_api_config)


def _gather_variants(api_config):
    """gather：清空 index，保持被索引轴非空。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    index = tensor_configs[1]
    # 清空 index 的任意一维都得到空结果，索引域保持非空。
    for axis in range(len(index.shape)):
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[1].shape[axis] = 0
        yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    get_tensor_configs(work_api_config)[1].shape[:] = [0] * len(index.shape)
    yield str(work_api_config)


def _gather_nd_output_numel(x_config, index_config):
    """估算 gather_nd 输出元素数：index.shape[:-1] + x.shape[index_depth:]。"""
    index_shape = index_config.shape or []
    depth = index_shape[-1] if index_shape else 0
    numel = 1
    for dim in index_shape[:-1]:
        numel *= dim
    for dim in (x_config.shape or [])[depth:]:
        numel *= dim
    return numel


# 输出超过该元素数的 0size 变体不生成：bf16 下 2^31 元素已是数 GiB，
# 而 index 坐标宽度(depth)为 0 时输出会膨胀到 index.shape[:-1] + x.shape。
_GATHER_ND_MAX_OUTPUT_NUMEL = 1 << 31


def _gather_nd_variants(api_config):
    """gather_nd：只清 index 前导维。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    x_config, index = tensor_configs[0], tensor_configs[1]
    # 最后一维是坐标宽度；为 0 时 kernel 会把所有 x 维拼进输出，直接放大到
    # 不可分配（实测 index=[1,1024,7,0] 需 896GiB），不要生成这种变体。
    if index.shape and index.shape[-1] == 0:
        return
    # 只清 index 的前导维；最后一维是坐标宽度，清 0 会导致坐标非法。
    for axis in range(max(len(index.shape) - 1, 0)):
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[1].shape[axis] = 0
        work_tensors = get_tensor_configs(work_api_config)
        if _gather_nd_output_numel(work_tensors[0], work_tensors[1]) > _GATHER_ND_MAX_OUTPUT_NUMEL:
            continue
        yield str(work_api_config)


def _index_select_variants(api_config):
    """index_select：清空 index 或清源的非索引轴。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    x, index = tensor_configs[0], tensor_configs[1]
    rank = len(x.shape)
    axis = _normalize_axis(_find_stateful_axis(api_config), rank)
    if axis is None:
        return
    # 清空 index：非空源轴 + 空索引合法。
    if len(index.shape) >= 1:
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[1].shape[0] = 0
        yield str(work_api_config)
    # 清源的非 index 轴：索引只约束 axis，其它维为 0 合法。
    for dim in range(rank):
        if dim == axis:
            continue
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[dim] = 0
        yield str(work_api_config)


def _take_along_axis_variants(api_config):
    """take_along_axis：非 axis 维在 input/index 同步。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    x, index = tensor_configs[0], tensor_configs[1]
    rank = len(x.shape)
    axis = _normalize_axis(_find_stateful_axis(api_config), rank)
    if axis is None:
        return
    # index 与 input 的非 axis 维必须一致，同步置 0。
    for dim in range(rank):
        if dim == axis:
            continue
        work_api_config = copy.deepcopy(api_config)
        work_tensors = get_tensor_configs(work_api_config)
        work_tensors[0].shape[dim] = 0
        if dim < len(work_tensors[1].shape):
            work_tensors[1].shape[dim] = 0
        yield str(work_api_config)


def _put_along_axis_variants(api_config):
    """put_along_axis：非 axis 维在 index/value 同步。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 3:
        return
    index, value = tensor_configs[1], tensor_configs[2]
    rank = len(index.shape)
    axis = _normalize_axis(_find_stateful_axis(api_config), rank)
    if axis is None:
        return
    # index/value 同形状，非 axis 维同步置 0；self 不动，索引域保持非空。
    for dim in range(rank):
        if dim == axis:
            continue
        work_api_config = copy.deepcopy(api_config)
        work_tensors = get_tensor_configs(work_api_config)
        work_tensors[1].shape[dim] = 0
        if dim < len(work_tensors[2].shape):
            work_tensors[2].shape[dim] = 0
        yield str(work_api_config)


def _conv_variants(api_config):
    """卷积只清 batch，通道/卷积核保持 >0。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    x = tensor_configs[0]
    if len(x.shape) < 3:
        return
    # 只清 batch；通道、卷积核与空间尺寸保持 >0。
    work_api_config = copy.deepcopy(api_config)
    get_tensor_configs(work_api_config)[0].shape[0] = 0
    yield str(work_api_config)


def _rms_norm_variants(api_config):
    """rms_norm 只清归一化维之前的前导维。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    x = tensor_configs[0]
    _owner, _key, normalized_shape = _find_list_arg(api_config, start=1)
    if not isinstance(normalized_shape, (list, tuple)):
        return
    leading = len(x.shape) - len(normalized_shape)
    if leading <= 0:
        return
    for axis in range(leading):
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[axis] = 0
        yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    work_x = get_tensor_configs(work_api_config)[0]
    for axis in range(leading):
        work_x.shape[axis] = 0
    yield str(work_api_config)


def _layer_norm_variants(api_config):
    """layer_norm 只清归一化维之前的前导维。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    x, scale = tensor_configs[0], tensor_configs[1]
    leading = len(x.shape) - len(scale.shape)
    if leading <= 0:
        return
    for axis in range(leading):
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[axis] = 0
        yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    work_x = get_tensor_configs(work_api_config)[0]
    for axis in range(leading):
        work_x.shape[axis] = 0
    yield str(work_api_config)


def _embedding_variants(api_config):
    """embedding 清空 ids，weight.num_embeddings 不变。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    ids = tensor_configs[0]
    for axis in range(len(ids.shape)):
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[axis] = 0
        yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    get_tensor_configs(work_api_config)[0].shape[:] = [0] * len(ids.shape)
    yield str(work_api_config)


def _topk_variants(api_config):
    """topk 只清非 select 轴。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    x = tensor_configs[0]
    rank = len(x.shape)
    if rank <= 1:
        return
    # topk 的位置参数是 (x, k, axis)；k 在前，不能复用通用的“首个 int 即 axis”。
    axis = api_config.kwargs.get("axis")
    if not isinstance(axis, int) and len(api_config.args) > 2:
        candidate = api_config.args[2]
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            axis = candidate
    if not isinstance(axis, int) or isinstance(axis, bool):
        axis = -1
    axis = _normalize_axis(axis, rank)
    if axis is None:
        return
    for dim in range(rank):
        if dim == axis:
            continue
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[dim] = 0
        yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    work_x = get_tensor_configs(work_api_config)[0]
    for dim in range(rank):
        if dim != axis:
            work_x.shape[dim] = 0
    yield str(work_api_config)


def _expand_variants(api_config):
    """expand 目标维与源对齐维同时置 0。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    x = tensor_configs[0]
    owner, key, target = _find_list_arg(api_config, start=1)
    if not isinstance(target, (list, tuple)):
        return
    target = list(target)
    x_rank = len(x.shape)
    target_rank = len(target)
    if target_rank < x_rank:
        return
    # 目标维与源对齐维同时置 0：源维为 0 或 1 时扩张合法。
    for position in range(target_rank):
        work_api_config = copy.deepcopy(api_config)
        work_owner, work_key, work_target = _find_list_arg(work_api_config, start=1)
        new_target = list(work_target)
        new_target[position] = 0
        work_owner[work_key] = new_target
        aligned = position - (target_rank - x_rank)
        if aligned >= 0:
            get_tensor_configs(work_api_config)[0].shape[aligned] = 0
        yield str(work_api_config)


def _expand_as_variants(api_config):
    """expand_as 目标张量与源对齐维同时置 0。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    x, target = tensor_configs[0], tensor_configs[1]
    x_rank, target_rank = len(x.shape), len(target.shape)
    if target_rank < x_rank:
        return
    # 目标张量与源张量对齐维同时置 0。
    for position in range(target_rank):
        work_api_config = copy.deepcopy(api_config)
        work_x, work_target = get_tensor_configs(work_api_config)[:2]
        work_target.shape[position] = 0
        aligned = position - (target_rank - x_rank)
        if aligned >= 0:
            work_x.shape[aligned] = 0
        yield str(work_api_config)


def _reduction_variants(api_config):
    """归约只清非归约轴。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    x = tensor_configs[0]
    rank = len(x.shape)
    axis = api_config.kwargs.get("axis")
    if not isinstance(axis, int) and len(api_config.args) > 1:
        candidate = api_config.args[1]
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            axis = candidate
    if not isinstance(axis, int) or isinstance(axis, bool):
        # axis 缺省表示全归约，空归约无定义，直接跳过。
        return
    axis = _normalize_axis(axis, rank)
    if axis is None:
        return
    # 只清非归约轴：归约轴必须非空。
    for dim in range(rank):
        if dim == axis:
            continue
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[dim] = 0
        yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    work_x = get_tensor_configs(work_api_config)[0]
    for dim in range(rank):
        if dim != axis:
            work_x.shape[dim] = 0
    yield str(work_api_config)


def _swiglu_grad_variants(api_config):
    """swiglu_grad 的 dz 与 x 同轴置 0。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) != 2:
        return
    x, dz = tensor_configs[0], tensor_configs[1]
    if len(x.shape) != len(dz.shape) or not x.shape:
        return
    # dz 与 x 除末维外同形状：同一轴一起置 0；末维同时置 0 也满足 x=2*dz。
    for axis in range(len(x.shape)):
        work_api_config = copy.deepcopy(api_config)
        work_x, work_dz = get_tensor_configs(work_api_config)[:2]
        work_x.shape[axis] = 0
        work_dz.shape[axis] = 0
        yield str(work_api_config)
    yield _all_zero_variant(api_config)


def _getitem_variants(api_config):
    """getitem 清空 Tensor 索引（TensorConfig）。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 2:
        return
    index = tensor_configs[1]
    for axis in range(len(index.shape)):
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[1].shape[axis] = 0
        yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    get_tensor_configs(work_api_config)[1].shape[:] = [0] * len(index.shape)
    yield str(work_api_config)


def _interpolate_variants(api_config):
    """interpolate 只清 batch。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    x = tensor_configs[0]
    if len(x.shape) < 3:
        return
    # 只清 batch，通道/长度维保持 >0。
    work_api_config = copy.deepcopy(api_config)
    get_tensor_configs(work_api_config)[0].shape[0] = 0
    yield str(work_api_config)


def _fused_linear_grad_variants(api_config):
    """fused_linear_grad 只清 M 维：K=0 会 SIGFPE，N=0 会触发 CUBLAS 错误。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 3:
        return
    x, dout, weight = tensor_configs[0], tensor_configs[1], tensor_configs[2]
    if len(x.shape) != 2 or len(dout.shape) != 2 or len(weight.shape) != 2:
        return
    # 契约：x[M,K]、dout[M,N]、weight[K,N]。实测仅 M=0 被 kernel 接受：
    # K=0 触发 SIGFPE，N=0 触发 CUBLAS error(7)，因此只发 M 维空 batch。
    work_api_config = copy.deepcopy(api_config)
    work_tensors = get_tensor_configs(work_api_config)
    work_tensors[0].shape[0] = 0
    work_tensors[1].shape[0] = 0
    yield str(work_api_config)


def _repeat_interleave_variants(api_config):
    """repeat_interleave 只清非 axis 维。"""
    tensor_configs = get_tensor_configs(api_config)
    if not tensor_configs:
        return
    x = tensor_configs[0]
    rank = len(x.shape)
    if rank <= 1:
        return
    axis = _normalize_axis(_find_stateful_axis(api_config, default=0), rank)
    if axis is None:
        return
    # 只清非 axis 维，repeats 与轴长的耦合不破坏。
    for dim in range(rank):
        if dim == axis:
            continue
        work_api_config = copy.deepcopy(api_config)
        get_tensor_configs(work_api_config)[0].shape[dim] = 0
        yield str(work_api_config)


def _scatter_variants(api_config):
    """scatter 非 axis 维在 x/updates 同步。"""
    tensor_configs = get_tensor_configs(api_config)
    if len(tensor_configs) < 3:
        return
    x, updates = tensor_configs[0], tensor_configs[2]
    rank = len(x.shape)
    axis = _normalize_axis(_find_stateful_axis(api_config, default=0), rank)
    if axis is None:
        return
    if len(updates.shape) != rank:
        return
    # 非 axis 维在 x 与 updates 上同步置 0；被索引轴保持非空。
    for dim in range(rank):
        if dim == axis:
            continue
        work_api_config = copy.deepcopy(api_config)
        work_tensors = get_tensor_configs(work_api_config)
        work_tensors[0].shape[dim] = 0
        work_tensors[2].shape[dim] = 0
        yield str(work_api_config)


def _einsum_sub_axes(subscript, rank):
    """把 einsum 单个操作数的下标映射为 {label: axis}；忽略 ... 展开的维。"""
    result = {}
    if "..." not in subscript:
        for axis, label in enumerate(subscript):
            if label.isalpha():
                result[label] = axis
        return result
    prefix, suffix = subscript.split("...")
    for axis, label in enumerate(prefix):
        if label.isalpha():
            result[label] = axis
    lead = rank - len(prefix) - len(suffix)
    for offset, label in enumerate(suffix):
        if label.isalpha():
            result[label] = lead + len(prefix) + offset
    return result


def _einsum_variants(api_config):
    """einsum 按 label 在所有出现它的操作数上置 0。"""
    eq = api_config.args[0] if api_config.args and isinstance(api_config.args[0], str) else None
    if eq is None:
        eq = api_config.kwargs.get("equation")
    if not isinstance(eq, str):
        return
    left = eq.split("->")[0]
    subscripts = left.split(",")
    tensor_configs = get_tensor_configs(api_config)
    if len(subscripts) != len(tensor_configs):
        return
    # label -> [(操作数下标, axis)]；同一 label 必须在所有出现它的操作数上同步置 0。
    label_axes = {}
    for operand_index, (subscript, tensor) in enumerate(zip(subscripts, tensor_configs)):
        for label, axis in _einsum_sub_axes(subscript.strip(), len(tensor.shape)).items():
            label_axes.setdefault(label, []).append((operand_index, axis))
    for positions in label_axes.values():
        work_api_config = copy.deepcopy(api_config)
        work_tensors = get_tensor_configs(work_api_config)
        for operand_index, axis in positions:
            work_tensors[operand_index].shape[axis] = 0
        yield str(work_api_config)


# 创建算子：无 Tensor 输入，但 0-size shape 能覆盖分配/初始化 kernel 的空输入路径。
_SHAPE_CREATION_APIS = {
    "paddle.empty",
    "paddle.zeros",
    "paddle.ones",
    "paddle.full",
    "paddle._C_ops.uniform",
    "paddle._C_ops.gaussian",
}
_ARANGE_APIS = {
    "paddle.arange",
}
_EYE_APIS = {
    "paddle.eye",
}
_CREATION_APIS = _SHAPE_CREATION_APIS | _ARANGE_APIS | _EYE_APIS


def _find_shape_positions(api_config):
    """返回 (owner, key, is_list) 指向创建算子的 shape 参数。"""
    for index, value in enumerate(api_config.args):
        if (
            isinstance(value, (list, tuple))
            and value
            and all(isinstance(dim, int) and not isinstance(dim, bool) for dim in value)
        ):
            return api_config.args, index, True
    positions = [
        index
        for index, value in enumerate(api_config.args)
        if isinstance(value, int) and not isinstance(value, bool)
    ]
    if positions and positions == list(range(len(positions))):
        return api_config.args, positions, False
    return None, None, None


def _shape_creation_variants(api_config):
    """empty/zeros/ones/full/uniform/gaussian：逐维置 0，并补整体置 0。"""
    owner, key, is_list = _find_shape_positions(api_config)
    if owner is None:
        return
    shape = list(owner[key]) if is_list else [owner[index] for index in key]
    if not shape:
        return
    # 逐维置 0 覆盖单维空；整体置 0 覆盖 numel==0 的分配路径。
    for axis in range(len(shape)):
        work_api_config = copy.deepcopy(api_config)
        work_owner, work_key, work_is_list = _find_shape_positions(work_api_config)
        if work_is_list:
            new_shape = list(work_owner[work_key])
            new_shape[axis] = 0
            work_owner[work_key] = new_shape
        else:
            work_owner[work_key[axis]] = 0
        yield str(work_api_config)
    work_api_config = copy.deepcopy(api_config)
    work_owner, work_key, work_is_list = _find_shape_positions(work_api_config)
    if work_is_list:
        work_owner[work_key] = [0] * len(work_owner[work_key])
    else:
        for index in work_key:
            work_owner[index] = 0
    yield str(work_api_config)


def _arange_variants(api_config):
    """arange：把 end 收到 start，得到空区间。"""
    # start==end 不依赖 shape 参数，直接得到 0 长度的一维 Tensor。
    args = api_config.args
    if (
        len(args) >= 2
        and isinstance(args[0], int)
        and not isinstance(args[0], bool)
        and isinstance(args[1], int)
        and not isinstance(args[1], bool)
    ):
        work_api_config = copy.deepcopy(api_config)
        work_api_config.args[1] = work_api_config.args[0]
        yield str(work_api_config)
    elif len(args) == 1 and isinstance(args[0], int) and not isinstance(args[0], bool):
        work_api_config = copy.deepcopy(api_config)
        work_api_config.args[0] = 0
        yield str(work_api_config)


def _eye_variants(api_config):
    """eye：num_rows/num_columns 同时置 0。"""
    # 行列同时清零，覆盖空二维矩阵的初始化 kernel。
    args = api_config.args
    if not args or not isinstance(args[0], int) or isinstance(args[0], bool):
        return
    work_api_config = copy.deepcopy(api_config)
    work_api_config.args[0] = 0
    if (
        len(work_api_config.args) > 1
        and isinstance(work_api_config.args[1], int)
        and not isinstance(work_api_config.args[1], bool)
    ):
        work_api_config.args[1] = 0
    yield str(work_api_config)


def _creation_variants(api_config):
    """按 API 分派创建算子的 0-size 生成器。"""
    if api_config.api_name in _SHAPE_CREATION_APIS:
        yield from _shape_creation_variants(api_config)
    elif api_config.api_name in _ARANGE_APIS:
        yield from _arange_variants(api_config)
    elif api_config.api_name in _EYE_APIS:
        yield from _eye_variants(api_config)


_COUPLED_API_SPECS.update(
    {
        **dict.fromkeys(_BROADCAST_APIS, _broadcast_variants),
        **dict.fromkeys(_SAME_SHAPE_APIS, _same_shape_variants),
        **dict.fromkeys(_CONCAT_APIS, _concat_variants),
        **dict.fromkeys(_SPLIT_APIS, _split_variants),
        **dict.fromkeys(_INDEX_SELECT_APIS, _index_select_variants),
        **dict.fromkeys(_GATHER_APIS, _gather_variants),
        **dict.fromkeys(_GATHER_ND_APIS, _gather_nd_variants),
        **dict.fromkeys(_TAKE_ALONG_APIS, _take_along_axis_variants),
        **dict.fromkeys(_PUT_ALONG_APIS, _put_along_axis_variants),
        **dict.fromkeys(_CONV_APIS, _conv_variants),
        **dict.fromkeys(_RMS_NORM_APIS, _rms_norm_variants),
        **dict.fromkeys(_LAYER_NORM_APIS, _layer_norm_variants),
        **dict.fromkeys(_EMBEDDING_APIS, _embedding_variants),
        **dict.fromkeys(_TOPK_APIS, _topk_variants),
        **dict.fromkeys(_EXPAND_APIS, _expand_variants),
        **dict.fromkeys(_EXPAND_AS_APIS, _expand_as_variants),
        **dict.fromkeys(_REDUCTION_APIS, _reduction_variants),
        **dict.fromkeys(_SWIGLU_GRAD_APIS, _swiglu_grad_variants),
        **dict.fromkeys(_GETITEM_APIS, _getitem_variants),
        **dict.fromkeys(_INTERPOLATE_APIS, _interpolate_variants),
        **dict.fromkeys(_FUSED_LINEAR_GRAD_APIS, _fused_linear_grad_variants),
        **dict.fromkeys(_REPEAT_INTERLEAVE_APIS, _repeat_interleave_variants),
        **dict.fromkeys(_SCATTER_APIS, _scatter_variants),
        **dict.fromkeys(_EINSUM_APIS, _einsum_variants),
        **dict.fromkeys(["paddle.matmul"], _matmul_variants),
        **dict.fromkeys(["paddle.addmm"], _addmm_variants),
        **dict.fromkeys(["paddle.baddbmm"], _baddbmm_variants),
        **dict.fromkeys(["paddle._C_ops.matmul_grad"], _matmul_grad_variants),
        **dict.fromkeys(
            ["paddle.nn.functional.linear"],
            lambda config: _linear_variants(config, torch_convention=False),
        ),
        **dict.fromkeys(
            ["paddle.compat.nn.functional.linear"],
            lambda config: _linear_variants(config, torch_convention=True),
        ),
        **dict.fromkeys(_RESHAPE_APIS, _reshape_variants),
    }
)


def to_0_size_config(api_config):
    # 同一 API/shape/dtype 最多保留少量重复样本，这是原有稳定性探测协议。
    if api_config.api_name not in apis_map:
        apis_map[api_config.api_name] = {}

    key = zero_size_key(api_config)

    if key not in apis_map[api_config.api_name]:
        apis_map[api_config.api_name][key] = 1
    else:
        apis_map[api_config.api_name][key] += 1

    if apis_map[api_config.api_name][key] > 5:
        return []

    tensor_configs = get_tensor_configs(api_config)

    # 创建算子没有 Tensor 输入，必须在 len==0 提前返回之前处理。
    # 按 shape 参数单独生成空 tensor 变体。
    if api_config.api_name in _CREATION_APIS:
        seen = set()
        for variant in _creation_variants(api_config):
            if variant in seen:
                continue
            seen.add(variant)
            yield variant
        return

    if len(tensor_configs) == 0:
        return []

    if any(is_0_size_tensor(tensor_config) for tensor_config in tensor_configs):
        return []
    # 0-D 标量单独记录，避免整条配置被丢弃。
    zero_d_indices = frozenset(
        index for index, tensor_config in enumerate(tensor_configs) if is_0D_tensor(tensor_config)
    )
    # 0-D 标量没有可置 0 的维：全是标量时无变体；否则跳过标量，其余 Tensor 正常生成。
    non_scalar = [
        tensor_config
        for index, tensor_config in enumerate(tensor_configs)
        if index not in zero_d_indices
    ]
    if not non_scalar:
        return []
    shape_len = len(non_scalar[0].shape)
    shape_equal = all(len(tensor_config.shape) == shape_len for tensor_config in non_scalar)

    # 无安全耦合规则的 API 暂不产出 0-size 变体，避免制造必然非法的配置。
    if api_config.api_name in _SKIP_ZERO_SIZE_APIS:
        skipped_zero_size_apis[api_config.api_name] = (
            skipped_zero_size_apis.get(api_config.api_name, 0) + 1
        )
        return

    # 已知跨输入契约的 API 交由专用生成器；同一配置内先去重，避免轴线重叠产生重复样本。
    coupled_variants = _COUPLED_API_SPECS.get(api_config.api_name)
    if coupled_variants is not None:
        seen = set()
        for variant in coupled_variants(api_config):
            if variant in seen:
                continue
            seen.add(variant)
            yield variant
        return

    # 正常路径复用 parser 的规范格式，保证与历史输出兼容。
    canonical_config = str(api_config)
    # 运行时 callable 的 repr 不能被 parser 重新执行，此时保留原始可解析文本。
    runtime_repr_markers = ("<function ", "<method ", "<built-in ", "<slot wrapper ", " at 0x")
    canonical_reusable = not any(marker in canonical_config for marker in runtime_repr_markers)
    if not canonical_reusable:
        canonical_config = api_config.config

    # 重新序列化不可用时无法做容器截断，此时保持逐位置枚举，不牺牲覆盖。
    oversized = _oversized_containers(api_config, tensor_configs) if canonical_reusable else []
    spec = _API_FOLD_SPECS.get(api_config.api_name)
    if oversized and spec is None:
        # 取样表是从具体 kernel 的分支反推的，套用到未核对的 API 上可能漏分支，
        # 因此未注册规格时不折叠，只记账告警，输出规模仍是 O(N²)。
        unfolded_apis[api_config.api_name] = unfolded_apis.get(api_config.api_name, 0) + 1
        oversized = []
    # 折叠时保留容器的首、末两个元素：全规模下各留一条位置样本，作为不依赖 kernel
    # 分支推导的兜底，覆盖「位置在大规模下仍有影响」这种取样表可能读漏的情况。
    collapsed = frozenset(
        index
        for container in oversized
        for index in range(container.start + 1, container.start + container.count - 1)
    )
    if oversized:
        folded_apis[api_config.api_name] = folded_apis.get(api_config.api_name, 0) + 1

    spans = _find_tensor_shape_spans(canonical_config)
    seen = set()
    for variant in _position_variants(
        api_config,
        tensor_configs,
        canonical_config,
        spans,
        shape_equal,
        collapsed,
        zero_d_indices,
    ):
        if variant in seen:
            continue
        seen.add(variant)
        yield variant

    for container in oversized:
        for variant in _length_sampled_variants(api_config, container, spec):
            if variant in seen:
                continue
            seen.add(variant)
            yield variant


apis_map = {}


def dump_item_str(item):
    type_mapping = {
        numpy.int16: int,
        numpy.int32: int,
        numpy.int64: int,
        numpy.float16: float,
        numpy.float32: float,
        numpy.float64: float,
        numpy.integer: int,
        numpy.floating: float,
        numpy.bool_: bool,
        numpy.complexfloating: complex,
        numpy.str_: str,
        numpy.bytes_: bytes,
        # numpy.unicode_: str,
    }
    for numpy_type, builtin_type in type_mapping.items():
        if isinstance(item, numpy_type):
            item = builtin_type(item)
            break

    if isinstance(item, TensorConfig):
        return "Tensor(" + str(len(item.shape)) + ")"
    elif isinstance(item, paddle.base.core.DataType):
        return "Dtype(" + str(item)[7:] + ")"
    elif isinstance(item, paddle.base.core.VarDesc.VarType):
        return "VarType(" + str(item)[7:] + ")"
    elif isinstance(item, list):
        result = "list["
        for sub_item in item:
            tmp = dump_item_str(sub_item)
            if tmp == "":
                return ""
            result = result + tmp + ","
        result = result + "]"
        return result
    elif isinstance(item, tuple):
        result = "tuple("
        for sub_item in item:
            tmp = dump_item_str(sub_item)
            if tmp == "":
                return ""
            result = result + tmp + ","
        result = result + ")"
        return result
    elif isinstance(item, slice):
        return "slice(" + str(item.start) + "," + str(item.stop) + "," + str(item.step) + ")"
    elif isinstance(item, complex):
        return "complex(" + dump_item_str(item.real) + "," + dump_item_str(item.imag) + ")"
    elif item is None:
        return "None"
    elif isinstance(item, (paddle.base.Variable, paddle.base.libpaddle.pir.Value)):
        return ""
    elif item == math.inf:
        return "math.inf"
    elif item == -math.inf:
        return "-math.inf"
    elif item == math.nan:
        return "math.nan"
    elif item == -math.nan:
        return "-math.nan"
    elif isinstance(item, (bool, int, float)):
        return str(item)
    elif isinstance(item, str):
        return '"' + item + '"'
    elif isinstance(item, type):
        return "type(" + str(item)[str(item).index("'") + 1 : str(item).rindex("'")] + ")"
    # elif callable(item):
    #     name = getattr(item, "__name__", None) or getattr(item, "__qualname__", None)
    #     if name:
    #         return "callable(" + name + ")"
    #     return "callable(unknown)"
    else:
        return str(item)


def config_key(api_config):
    result = ""
    for arg in api_config.args:
        result = result + dump_item_str(arg) + ", "

    for key, value in api_config.kwargs.items():
        result = result + key + "=" + dump_item_str(value) + ", "

    return result


# rank-only 键会把不同 shape/dtype 折叠成同一结构，0size 覆盖会被上限误删。
def _shape_aware_item(item):
    """0size 去重键：Tensor 保留 shape/dtype，避免只按 rank 折叠导致覆盖丢失。"""
    if isinstance(item, TensorConfig):
        return "Tensor(" + ",".join(str(dim) for dim in item.shape) + f",{item.dtype})"
    if isinstance(item, list):
        return "list[" + ",".join(_shape_aware_item(sub) for sub in item) + "]"
    if isinstance(item, tuple):
        return "tuple(" + ",".join(_shape_aware_item(sub) for sub in item) + ")"
    return dump_item_str(item)


def zero_size_key(api_config):
    """按 shape/dtype 生成 0size 去重键；与 big tensor 的 rank-only 键隔离。"""
    # 只服务 0size，避免改变 big tensor 既有的 rank-only 去重行为。
    result = ""
    for arg in api_config.args:
        result = result + _shape_aware_item(arg) + ", "
    for key, value in api_config.kwargs.items():
        result = result + key + "=" + _shape_aware_item(value) + ", "
    return result


CHUNK_BYTES = 64 * 1024 * 1024


def _flush_chunk(lines, chunk_dir, chunk_index):
    """将有限大小的去重块排序落盘，避免长配置常驻内存。"""
    # 块边界按字节计算，避免单条超长配置突破内存预算。
    if not lines:
        return None
    path = os.path.join(chunk_dir, f"chunk_{chunk_index:06d}.txt")
    with open(path, "w", encoding="utf-8") as output_file:
        for line in sorted(lines):
            output_file.write(line + "\n")
    return path


def _merge_chunks(chunk_paths, output_path):
    """归并已排序分块并再次去重，输出顺序与 dedup_config 保持一致。"""
    # 归并输入均已排序，因此只需比较相邻行即可完成全局去重。
    streams = [open(path, encoding="utf-8") for path in chunk_paths]
    count = 0
    previous = None
    try:
        with open(output_path, "w", encoding="utf-8") as output_file:
            for line in heapq.merge(*(stream for stream in streams)):
                if line == previous:
                    continue
                output_file.write(line)
                previous = line
                count += 1
    finally:
        for stream in streams:
            stream.close()
    return count


def to_big_tensor_config(api_config):
    if api_config.api_name not in apis_map:
        apis_map[api_config.api_name] = {}

    key = config_key(api_config)

    if key not in apis_map[api_config.api_name]:
        apis_map[api_config.api_name][key] = 1
    else:
        apis_map[api_config.api_name][key] += 1

    if apis_map[api_config.api_name][key] > 5:
        return []

    tensor_configs = get_tensor_configs(api_config)

    result = []

    if len(tensor_configs) == 0:
        return []

    shape_len = len(tensor_configs[0].shape)
    shape_equal = True
    for tensor_config in tensor_configs:
        if is_0_size_tensor(tensor_config) or is_0D_tensor(tensor_config):
            return []
        if tensor_config.dtype in ["complex64", "complex128"]:
            return []
        if shape_len != len(tensor_config.shape):
            shape_equal = False

    for i in range(len(tensor_configs)):
        for j in range(len(tensor_configs[i].shape)):
            tmp_api_config = copy.deepcopy(api_config)
            tmp_tensor_configs = get_tensor_configs(tmp_api_config)
            if tmp_tensor_configs[i].dtype in [
                "float8",
                "float16",
                "bfloat16",
                "int16",
                "uint16",
                "int8",
                "uint8",
            ]:
                base_size = 4294967296
            elif tmp_tensor_configs[i].dtype in ["float64"]:
                base_size = 4294967296
                for k in range(len(tmp_tensor_configs)):
                    if tmp_tensor_configs[k].dtype in ["float64"]:
                        tmp_tensor_configs[k].dtype = "float16"
            else:
                base_size = 2281701378
            tmp_tensor_configs[i].shape[j] = (
                int(base_size / (tmp_tensor_configs[i].numel() / tmp_tensor_configs[i].shape[j]))
                + 1
            )
            config_str = str(tmp_api_config)
            if len(config_str) < 1000:
                result.append(config_str)

    if shape_equal:
        for j in range(shape_len):
            tmp_api_config = copy.deepcopy(api_config)
            tmp_tensor_configs = get_tensor_configs(tmp_api_config)
            for i in range(len(tensor_configs)):
                if tmp_tensor_configs[i].dtype in [
                    "float8",
                    "float16",
                    "bfloat16",
                    "int16",
                    "uint16",
                    "int8",
                    "uint8",
                ]:
                    base_size = 4294967296
                elif tmp_tensor_configs[i].dtype in ["float64"]:
                    base_size = 4294967296
                    tmp_tensor_configs[i].dtype = "float16"
                else:
                    base_size = 2281701378
                tmp_tensor_configs[i].shape[j] = (
                    int(
                        base_size / (tmp_tensor_configs[0].numel() / tmp_tensor_configs[0].shape[j])
                    )
                    + 1
                )
            config_str = str(tmp_api_config)
            if len(config_str) < 1000:
                result.append(config_str)
    return result


def is_zero_size_variant(config_text):
    """判断变体是否真的含空输入：创建算子空 shape，或任一 Tensor 含 0 维。"""
    try:
        api_config = APIConfig(config_text)
    except Exception:
        # 解析失败时保留，交给后续流程报明确的解析错误。
        return True
    if api_config.api_name in _CREATION_APIS:
        return True
    # 普通算子只认 Tensor 的 0 维；创建算子的空 shape 已在上方放行。
    return any(0 in tensor.shape for tensor in get_tensor_configs(api_config))


def parse_args():
    parser = argparse.ArgumentParser(
        description="将 API 配置转换为 0-size tensor 变体，用于边界测试。",
    )
    parser.add_argument(
        "-i", "--inputs", nargs="+", required=True, help="输入配置文件路径（可指定多个）"
    )
    parser.add_argument(
        "-o",
        "--output",
        default="api_config_0_size.txt",
        help="输出文件路径（默认：当前目录下 api_config_0_size.txt）",
    )
    parser.add_argument(
        "--strict-zero-dim",
        action="store_true",
        help="只保留真正含空输入的变体（创建算子空 shape 或 Tensor 含 0 维）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    output_dir = os.path.dirname(args.output) or "."
    with tempfile.TemporaryDirectory(prefix=".0size_chunks.", dir=output_dir) as chunk_dir:
        # 临时块位于输出目录，保证大文件处理不依赖系统 /tmp 空间。
        chunk_paths = []
        chunk_lines = set()
        chunk_bytes = 0
        chunk_index = 0
        for input_file in args.inputs:
            print(f"处理: {input_file}")
            for api_config in tqdm(iter_api_configs(input_file)):
                # 逐个变体进入有限大小的块集合，避免累计完整输出。
                for variant in to_0_size_config(api_config):
                    if args.strict_zero_dim and not is_zero_size_variant(variant):
                        continue
                    if variant in chunk_lines:
                        continue
                    chunk_lines.add(variant)
                    chunk_bytes += len(variant) + 1
                    if chunk_bytes >= CHUNK_BYTES:
                        path = _flush_chunk(chunk_lines, chunk_dir, chunk_index)
                        chunk_paths.append(path)
                        chunk_index += 1
                        chunk_lines.clear()
                        chunk_bytes = 0
        path = _flush_chunk(chunk_lines, chunk_dir, chunk_index)
        if path is not None:
            chunk_paths.append(path)
        unique_count = _merge_chunks(chunk_paths, args.output)

    print(f"输出: {args.output}，共 {unique_count} 行")
    if skipped_zero_size_apis:
        print("[提示] 下列 API 暂不生成 0-size 变体（缺少安全的契约耦合规则）:")
        for api_name, count in sorted(skipped_zero_size_apis.items()):
            print(f"  {api_name}: {count} 条（{_SKIP_ZERO_SIZE_APIS.get(api_name, '')}）")
    if folded_apis:
        print(f"超长同质容器折叠为分档取样（阈值 {HOMOGENEOUS_CONTAINER_LIMIT} 元素）:")
        for api_name, count in sorted(folded_apis.items()):
            print(f"  {api_name}: {count} 条")
    if unfolded_apis:
        print("[告警] 下列 API 的同质容器超限但未注册折叠规格，输出规模仍是 O(N²)；")
        print("       需先核对其 kernel 按输入个数的分支，再补进 _API_FOLD_SPECS:")
        for api_name, count in sorted(unfolded_apis.items()):
            print(f"  {api_name}: {count} 条")
