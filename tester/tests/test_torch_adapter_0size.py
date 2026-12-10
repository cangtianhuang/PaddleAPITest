"""0size 相关 torch 适配规则的单测：Place 设备转换与 gather_nd 空索引。"""

from __future__ import annotations

import unittest

import paddle
import torch
from tester.paddle_to_torch.rules import (
    ConversionEnvironment,
    GatherNdRule,
    TensorToRule,
)


def _run_core(rule, paddle_api, namespace):
    """执行规则生成的核心代码，返回命名空间里的 result。"""
    result = rule.apply(paddle_api)
    exec("\n".join(result.code.core), namespace)
    return namespace.get("result")


class _Recorder:
    """记录 x.to(...) 收到的参数。"""

    def __init__(self):
        self.args = ()
        self.kwargs = {}

    def to(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        return self


# Tensor.to 的 Place/设备号统一落到当前 worker 的逻辑 0 卡，避免物理卡号越界。
class TensorToPlaceTest(unittest.TestCase):
    def test_cuda_place_is_converted_to_logical_zero(self):
        recorder = _Recorder()
        namespace = {
            "torch": torch,
            "x": recorder,
            "args": (paddle.CUDAPlace(3),),
            "kwargs": {},
        }
        rule = TensorToRule(ConversionEnvironment(implementation=None))
        rule.read_mapping({"Rule": "TensorToRule"})
        _run_core(rule, "paddle.Tensor.to", namespace)
        self.assertEqual(recorder.args[0], torch.device("cuda:0"))

    def test_cpu_place_is_converted_to_torch_device(self):
        recorder = _Recorder()
        namespace = {
            "torch": torch,
            "x": recorder,
            "args": (paddle.CPUPlace(),),
            "kwargs": {},
        }
        rule = TensorToRule(ConversionEnvironment(implementation=None))
        rule.read_mapping({"Rule": "TensorToRule"})
        _run_core(rule, "paddle.Tensor.to", namespace)
        self.assertEqual(recorder.args[0], torch.device("cpu"))

    def test_cuda_string_is_normalized_to_logical_zero(self):
        recorder = _Recorder()
        namespace = {"torch": torch, "x": recorder, "args": ("cuda:3",), "kwargs": {}}
        rule = TensorToRule(ConversionEnvironment(implementation=None))
        rule.read_mapping({"Rule": "TensorToRule"})
        _run_core(rule, "paddle.Tensor.to", namespace)
        self.assertEqual(recorder.args[0], "cuda:0")


# gather_nd 空 index 在 Paddle 合法，torch 侧不能走 stack([])。
class GatherNdEmptyIndexTest(unittest.TestCase):
    def test_empty_index_returns_empty_tensor(self):
        namespace = {
            "torch": torch,
            "x": torch.zeros(3, 8),
            "index": torch.empty((0, 1), dtype=torch.int64),
        }
        rule = GatherNdRule(ConversionEnvironment(implementation=None))
        rule.read_mapping({"Rule": "GatherNdRule"})
        result = _run_core(rule, "paddle.gather_nd", namespace)
        self.assertEqual(tuple(result.shape), (0, 8))
        self.assertEqual(result.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
