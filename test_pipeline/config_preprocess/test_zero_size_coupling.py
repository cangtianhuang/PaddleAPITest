"""0-size 变体契约耦合的单测；用 `python -m unittest` 运行。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402
from test_pipeline.config_preprocess.to_0_size_config import (  # noqa: E402
    _SKIP_ZERO_SIZE_APIS,
    get_tensor_configs,
    to_0_size_config,
)
from test_pipeline.config_preprocess.verify_0size_coupling import CHECKERS  # noqa: E402
from tester.api_config.parser import APIConfig  # noqa: E402


def variants(line: str) -> list[str]:
    return [str(APIConfig(item)) for item in to_0_size_config(APIConfig(line))]


class ZeroSizeCouplingTest(unittest.TestCase):
    def test_broadcast_operands_are_coupled(self):
        out = variants(
            'paddle.Tensor.__add__(Tensor([4, 8],"float32"), Tensor([1, 8],"float32"), )'
        )
        self.assertTrue(out)
        for item in out:
            shapes = [tuple(t.shape) for t in get_tensor_configs(APIConfig(item))]
            numpy.broadcast_shapes(*shapes)  # 不抛异常即合法

    def test_same_shape_operands_are_coupled(self):
        out = variants(
            'paddle.stack(list[Tensor([4, 8],"float32"), Tensor([4, 8],"float32")], axis=0, )'
        )
        self.assertTrue(out)
        for item in out:
            shapes = {tuple(t.shape) for t in get_tensor_configs(APIConfig(item))}
            self.assertEqual(len(shapes), 1, item)

    def test_bce_requires_same_shape(self):
        out = variants(
            "paddle.nn.functional.binary_cross_entropy_with_logits("
            'Tensor([1, 4, 7],"float32"), Tensor([1, 4, 7],"float32"), reduction="none", )'
        )
        self.assertTrue(out)
        for item in out:
            shapes = {tuple(t.shape) for t in get_tensor_configs(APIConfig(item))}
            self.assertEqual(len(shapes), 1, item)

    def test_concat_non_axis_dims_are_coupled(self):
        out = variants(
            'paddle.concat(list[Tensor([4, 8],"float32"), Tensor([4, 8],"float32")], axis=0, )'
        )
        self.assertTrue(out)
        for item in out:
            shapes = [list(t.shape) for t in get_tensor_configs(APIConfig(item))]
            self.assertEqual({tuple(shape[1:]) for shape in shapes}.__len__(), 1, item)

    def test_unsafe_apis_are_skipped(self):
        for api, line in {
            "paddle.reshape": 'paddle.reshape(Tensor([4, 8],"float32"), list[32], )',
            "paddle.split": 'paddle.split(Tensor([8, 8],"float32"), list[4, 4], axis=0, )',
            "paddle.topk": 'paddle.topk(Tensor([4, 8],"float32"), k=2, axis=-1, )',
            "paddle.matmul": 'paddle.matmul(Tensor([4, 8],"float32"), Tensor([8, 4],"float32"), )',
        }.items():
            self.assertIn(api, _SKIP_ZERO_SIZE_APIS)
            self.assertEqual(variants(line), [], api)

    def test_verifier_accepts_generated_variants(self):
        lines = [
            'paddle.Tensor.__add__(Tensor([4, 8],"float32"), Tensor([1, 8],"float32"), )',
            'paddle.stack(list[Tensor([4, 8],"float32"), Tensor([4, 8],"float32")], axis=0, )',
            'paddle.concat(list[Tensor([4, 8],"float32"), Tensor([4, 8],"float32")], axis=0, )',
            'paddle.where(Tensor([4],"bool"), Tensor([4],"float32"), Tensor([4],"float32"), )',
        ]
        for line in lines:
            api = APIConfig(line).api_name
            checker = CHECKERS[api]
            for item in variants(line):
                self.assertEqual(checker(APIConfig(item)), [], item)


if __name__ == "__main__":
    unittest.main()
