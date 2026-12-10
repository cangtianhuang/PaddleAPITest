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

    def test_concat_non_axis_dims_are_coupled(self):
        out = variants(
            'paddle.concat(list[Tensor([4, 8],"float32"), Tensor([4, 8],"float32")], axis=0, )'
        )
        self.assertTrue(out)
        for item in out:
            shapes = [list(t.shape) for t in get_tensor_configs(APIConfig(item))]
            self.assertEqual({tuple(shape[1:]) for shape in shapes}.__len__(), 1, item)

    def test_contract_apis_generate_instead_of_skip(self):
        # 这些 API 过去被整体 skip；现在应按契约产出合法 0-size 变体。
        for api, line in {
            "paddle.reshape": 'paddle.reshape(Tensor([4, 8],"float32"), list[32], )',
            "paddle.split": 'paddle.split(Tensor([8, 8],"float32"), list[4, 4], axis=0, )',
            "paddle.topk": 'paddle.topk(Tensor([4, 8],"float32"), k=2, axis=-1, )',
            "paddle.matmul": 'paddle.matmul(Tensor([4, 8],"float32"), Tensor([8, 4],"float32"), )',
        }.items():
            self.assertNotIn(api, _SKIP_ZERO_SIZE_APIS)
            self.assertTrue(variants(line), api)

    def test_reshape_keeps_numel_conserved(self):
        out = variants('paddle.reshape(Tensor([4, 8],"float32"), list[32], )')
        self.assertTrue(out)
        for item in out:
            self.assertEqual(CHECKERS["paddle.reshape"](APIConfig(item)), [], item)

    def test_split_keeps_sections_sum(self):
        out = variants('paddle.split(Tensor([8, 8],"float32"), list[4, 4], axis=0, )')
        self.assertTrue(out)
        for item in out:
            self.assertEqual(CHECKERS["paddle.split"](APIConfig(item)), [], item)

    def test_matmul_syncs_k_and_batch(self):
        out = variants('paddle.matmul(Tensor([2, 4, 8],"float32"), Tensor([2, 8, 5],"float32"), )')
        self.assertTrue(out)
        for item in out:
            self.assertEqual(CHECKERS["paddle.matmul"](APIConfig(item)), [], item)

    def test_index_generation_keeps_indexed_axis_nonempty(self):
        out = variants(
            'paddle.index_select(Tensor([4, 8],"float32"), Tensor([2],"int64"), axis=1, )'
        )
        self.assertTrue(out)
        for item in out:
            self.assertEqual(CHECKERS["paddle.index_select"](APIConfig(item)), [], item)

    def test_topk_keeps_k_valid(self):
        out = variants('paddle.topk(Tensor([4, 8],"float32"), k=2, axis=-1, )')
        self.assertTrue(out)
        for item in out:
            self.assertEqual(CHECKERS["paddle.topk"](APIConfig(item)), [], item)

    def test_torch_keyword_aliases_are_normalized(self):
        # sum/flip/cumsum 由 parameter_binding 统一处理，这里只断言容器的 dim -> axis。
        for line in (
            'paddle.cat(tuple(Tensor([2, 3],"float32"),Tensor([2, 4],"float32"),), dim=1, )',
            'paddle.concat(list[Tensor([2, 3],"float32"),Tensor([2, 4],"float32"),], dim=0, )',
            'paddle.stack(list[Tensor([2, 3],"float32"),Tensor([2, 3],"float32"),], dim=0, )',
        ):
            kwargs = APIConfig(line).kwargs
            self.assertIn("axis", kwargs, line)
            self.assertNotIn("dim", kwargs, line)

    def test_fused_linear_grad_only_emits_m_zero(self):
        line = (
            "paddle._C_ops.fused_linear_param_grad_add("
            'Tensor([4, 8],"bfloat16"), Tensor([4, 5],"bfloat16"), '
            'Tensor([8, 5],"float32"), None, True, False, )'
        )
        out = variants(line)
        self.assertTrue(out)
        for item in out:
            tensors = get_tensor_configs(APIConfig(item))
            self.assertIn(0, tensors[0].shape, item)
            self.assertEqual(tensors[1].shape[0], 0, item)
            self.assertEqual(list(tensors[2].shape), [8, 5], item)

    # 创建算子没有 Tensor 输入，空 shape 由 list/变长 int 参数表达。
    def test_creation_ops_generate_empty_shapes(self):
        out = variants('paddle.zeros(list[4, 8], dtype="float32", )')
        shapes = {tuple(APIConfig(item).args[0]) for item in out}
        for expected in {(0, 8), (4, 0), (0, 0)}:
            self.assertIn(expected, shapes, out)
        self.assertTrue(variants('paddle.arange(0, 8, dtype="int64", )'))
        self.assertTrue(variants('paddle.eye(4, dtype="float32", )'))

    def test_rank3_single_tensor_covers_multi_axis_patterns(self):
        out = variants('paddle.square(Tensor([2, 3, 4],"float32"), )')
        shapes = {tuple(t.shape) for item in out for t in get_tensor_configs(APIConfig(item))}
        for expected in {
            (0, 3, 4),
            (2, 0, 4),
            (2, 3, 0),
            (0, 0, 4),
            (2, 0, 0),
            (0, 3, 0),
            (0, 0, 0),
        }:
            self.assertIn(expected, shapes, out)

    def test_dedup_key_keeps_shape_diversity(self):
        # rank-only 去重键会在第 6 个同 rank 配置时触发上限；shape 感知键不会。
        for width in range(5, 12):
            line = f'paddle.square(Tensor([2, {width}],"float32"), )'
            out = variants(line)
            self.assertTrue(out, line)
            shapes = {tuple(t.shape) for item in out for t in get_tensor_configs(APIConfig(item))}
            self.assertIn((0, width), shapes, out)

    # 0-D 标量不应导致整条配置被跳过。
    def test_zero_dim_scalar_is_skipped_not_aborted(self):
        out = variants('paddle.Tensor.__add__(Tensor([4, 8],"float32"), Tensor([],"float32"), )')
        self.assertTrue(out)
        for item in out:
            tensors = get_tensor_configs(APIConfig(item))
            self.assertEqual(list(tensors[1].shape), [], item)
            self.assertTrue(any(0 in tensor.shape for tensor in tensors), item)
        # 全部是 0-D 时没有可置 0 的维。
        self.assertEqual(
            variants('paddle.Tensor.__add__(Tensor([],"float32"), Tensor([],"float32"), )'),
            [],
        )

    def test_zero_dim_scalar_on_generic_path(self):
        out = variants('paddle.Tensor.scale_(Tensor([4, 8],"float32"), Tensor([],"float32"), )')
        self.assertTrue(out)
        for item in out:
            tensors = get_tensor_configs(APIConfig(item))
            self.assertEqual(list(tensors[1].shape), [], item)
            self.assertIn(0, tensors[0].shape, item)

    def test_mixed_dtype_container_is_unified(self):
        out = variants(
            'paddle.concat(list[Tensor([4, 8],"float32"),Tensor([4, 8],"bfloat16"),], axis=0, )'
        )
        self.assertTrue(out)
        for item in out:
            dtypes = {tensor.dtype for tensor in get_tensor_configs(APIConfig(item))}
            self.assertEqual(len(dtypes), 1, item)

    def test_bce_requires_same_shape(self):
        out = variants(
            "paddle.nn.functional.binary_cross_entropy_with_logits("
            'Tensor([1, 4, 7],"float32"), Tensor([1, 4, 7],"float32"), reduction="none", )'
        )
        self.assertTrue(out)
        for item in out:
            shapes = {tuple(t.shape) for t in get_tensor_configs(APIConfig(item))}
            self.assertEqual(len(shapes), 1, item)

    def test_verifier_accepts_generated_variants(self):
        lines = [
            'paddle.Tensor.__add__(Tensor([4, 8],"float32"), Tensor([1, 8],"float32"), )',
            'paddle.stack(list[Tensor([4, 8],"float32"), Tensor([4, 8],"float32")], axis=0, )',
            'paddle.concat(list[Tensor([4, 8],"float32"), Tensor([4, 8],"float32")], axis=0, )',
            'paddle.where(Tensor([4],"bool"), Tensor([4],"float32"), Tensor([4],"float32"), )',
            'paddle.reshape(Tensor([4, 8],"float32"), list[-1,], )',
            'paddle.split(Tensor([8, 8],"float32"), list[4, 4], axis=0, )',
            'paddle.matmul(Tensor([2, 4, 8],"float32"), Tensor([2, 8, 5],"float32"), )',
            'paddle.nn.functional.linear(Tensor([2, 4, 8],"float32"), Tensor([8, 5],"float32"), )',
            'paddle.index_select(Tensor([4, 8],"float32"), Tensor([2],"int64"), axis=1, )',
            'paddle.gather(Tensor([4, 8],"float32"), Tensor([2],"int64"), axis=1, )',
            'paddle.nn.functional.embedding(Tensor([2, 3],"int64"), Tensor([10, 8],"float32"), )',
            'paddle.Tensor.expand(Tensor([1, 1, 1],"float32"), list[1, 4, 8], )',
        ]
        for line in lines:
            api = APIConfig(line).api_name
            checker = CHECKERS[api]
            for item in variants(line):
                self.assertEqual(checker(APIConfig(item)), [], item)


if __name__ == "__main__":
    unittest.main()
