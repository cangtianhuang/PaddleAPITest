"""设备号与 Place 归一化的回归测试。

配置从 trace 回放时可能带出 ``cuda:3``/``Place(gpu:3)`` 这类超出 worker
可见卡范围的物理卡号；设备号不参与算子语义，必须统一落到逻辑 0 卡，
并且 Torch 侧要把 Paddle 的 Place 句柄转成 torch.device。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import paddle  # noqa: E402
import torch  # noqa: E402
from tester.api_config.parser import APIConfig  # noqa: E402
from tester.paddle_to_torch.rules import ConversionEnvironment, TensorToRule  # noqa: E402


def _run_tensor_to(x, *args, **kwargs):
    rule = TensorToRule(ConversionEnvironment(implementation=None))
    rule.read_mapping({})
    result = rule.apply("paddle.Tensor.to")
    namespace = {"torch": torch, "x": x, "args": list(args), "kwargs": kwargs}
    exec(result.code.core_compiled, namespace, namespace)
    return namespace["result"]


def test_creation_device_is_normalized_to_logical_zero():
    config = APIConfig('paddle.full(tuple(4, 8,), 1, dtype=Dtype("int32"), device="cuda:3", )')
    assert config.kwargs["device"] == "cuda:0"


def test_place_argument_is_normalized_to_logical_zero():
    config = APIConfig('paddle.Tensor.to(Tensor([1, 2],"int32"), Place(gpu:3), )')
    place = config.args[1]
    assert isinstance(place, paddle.CUDAPlace)
    assert place.get_device_id() == 0


def test_tensor_to_converts_paddle_place_to_torch_device():
    if not torch.cuda.is_available():
        return
    x = torch.ones(2, 3)
    result = _run_tensor_to(x, paddle.CUDAPlace(0))
    assert result.device.type == "cuda"
    assert result.device.index == 0


def test_tensor_to_keeps_dtype_string_semantics():
    x = torch.ones(2, 3)
    result = _run_tensor_to(x, "int32")
    assert result.dtype == torch.int32
