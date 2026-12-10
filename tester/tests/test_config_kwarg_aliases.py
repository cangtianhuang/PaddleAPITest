"""Paddle 参数别名在参数绑定层的回归测试。

Paddle 的 ``@param_one_alias``/``@param_two_alias`` 会被 ``inspect.signature`` 展开，
绑定层只看到 ``axis``；直接调用 Paddle 却接受 ``dim``/``dims``。这里验证
``bind_input_parameters`` 能把这些别名归一化为规范参数名。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import paddle  # noqa: E402
from tester.api_config.parameter_binding import bind_input_parameters  # noqa: E402
from tester.api_config.parser import APIConfig  # noqa: E402


def _bind(line: str):
    config = APIConfig(line)
    return bind_input_parameters(
        config.api_name, config.args, config.kwargs, api=eval(config.api_name)
    )


def test_cumsum_dim_alias_is_normalized_by_binding():
    for line, expected_axis in (
        ('paddle.cumsum(Tensor([2, 3],"float32"), dim=1, )', 1),
        ('paddle.Tensor.cumsum(Tensor([2, 3],"float32"), dim=0, )', 0),
    ):
        result = _bind(line)
        assert result.arguments["axis"] == expected_axis, line
        assert "dim" not in result.arguments, line


def test_input_alias_is_normalized_by_binding():
    result = _bind('paddle.cumsum(input=Tensor([2, 3],"float32"), dim=-1, )')
    assert result.arguments["axis"] == -1
    assert "input" not in result.arguments and "dim" not in result.arguments


def test_flip_dims_alias_is_normalized_by_binding():
    for line, expected_axis in (
        ('paddle.flip(Tensor([2, 3],"float32"), dims=list[0,1], )', [0, 1]),
        ('paddle.Tensor.flip(Tensor([2, 3],"float32"), dims=list[1,], )', [1]),
    ):
        result = _bind(line)
        assert result.arguments["axis"] == expected_axis, line
        assert "dims" not in result.arguments, line


def test_pybind_aliases_are_normalized():
    for line, expected_axis in (
        ('paddle.sum(Tensor([2, 3],"float32"), dim=1, )', 1),
        ('paddle.mean(Tensor([2, 3],"float32"), dim=1, )', 1),
        ('paddle.prod(Tensor([2, 3],"float32"), dim=1, )', 1),
        ('paddle.var(Tensor([2, 3],"float32"), dim=1, )', 1),
    ):
        result = _bind(line)
        assert result.arguments["axis"] == expected_axis, line
        assert "dim" not in result.arguments, line


def test_alias_conflict_raises():
    config = APIConfig('paddle.cumsum(Tensor([2, 3],"float32"), axis=0, dim=1, )')
    try:
        bind_input_parameters(
            config.api_name, config.args, config.kwargs, api=eval(config.api_name)
        )
    except TypeError as err:
        assert "alias" in str(err)
    else:
        raise AssertionError("axis 与 dim 同时出现时必须报错")
