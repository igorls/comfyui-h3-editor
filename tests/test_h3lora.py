"""Needs torch and ComfyUI on the path. Run inside the container. See README."""

import os
import tempfile
import unittest

try:
    import torch
    from safetensors.torch import save_file

    import comfy.ldm.minimax.model as minimax_model
    import comfy.model_patcher
    import comfy.ops
    import comfy.patcher_extension
    from comfy.quant_ops import QuantizedTensor

    from h3_editor import h3lora
    from h3_editor import hyperflow
except ImportError:
    torch = None


class _DummyBase(torch.nn.Module if torch is not None else object):
    def __init__(self, dm):
        super().__init__()
        self.diffusion_model = dm


def _inject(patcher):
    for items in patcher.injections.values():
        for item in items:
            item.inject(patcher)


def _eject(patcher):
    for items in patcher.injections.values():
        for item in items:
            item.eject(patcher)


@unittest.skipIf(torch is None, "needs torch and ComfyUI")
class LoraFileTest(unittest.TestCase):
    def test_keys_load_with_or_without_the_diffusion_model_prefix(self):
        tensors = {"diffusion_model.blocks.3.mlp.fc1.lora_A.weight": torch.zeros(1, 4),
                   "blocks.3.mlp.fc1.lora_B.weight": torch.zeros(4, 1),
                   "diffusion_model.blocks.3.mlp.fc1.alpha": torch.tensor(1.0)}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "l.safetensors")
            save_file(tensors, path)
            lora = h3lora.read_lora(path)
        self.assertEqual(sorted(lora), ["blocks.3.mlp.fc1.alpha", "blocks.3.mlp.fc1.lora_A.weight",
                                        "blocks.3.mlp.fc1.lora_B.weight"])
        self.assertEqual(h3lora.module_names(lora), ["blocks.3.mlp.fc1"])


@unittest.skipIf(torch is None, "needs torch and ComfyUI")
class StackedLoraTest(unittest.TestCase):
    def test_several_loras_on_one_layer_add_up(self):
        torch.manual_seed(0)
        linear = torch.nn.Linear(6, 5)
        x = torch.randn(3, 6)
        parts = [(torch.randn(5, 2), torch.randn(2, 6), 0.5), (torch.randn(5, 1), torch.randn(1, 6), -1.5)]
        adapter = h3lora.StackedLoRA("diffusion_model.l.weight", parts)
        self.assertIsInstance(adapter, comfy.weight_adapter.WeightAdapterBase)
        self.assertNotIsInstance(adapter, comfy.weight_adapter.LoRAAdapter)
        out = adapter.bypass_forward(linear.forward, x)
        expected = linear(x) + sum(scale * (x @ down.T @ up.T) for up, down, scale in parts)
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))

    def test_sigma_windows_filter_entries_per_step(self):
        torch.manual_seed(2)
        linear = torch.nn.Linear(6, 5)
        x = torch.randn(3, 6)
        state = {"sigma": None}
        up_full, down_full = torch.randn(5, 1), torch.randn(1, 6)
        up_late, down_late = torch.randn(5, 1), torch.randn(1, 6)
        adapter = h3lora.StackedLoRA(
            "diffusion_model.l.weight",
            [(up_full, down_full, 1.0, (1.0, 0.0)), (up_late, down_late, 1.5, (0.68, 0.0))],
            state=state,
        )

        state["sigma"] = 0.92
        early = adapter.bypass_forward(linear.forward, x)
        self.assertTrue(torch.allclose(early, linear(x) + (x @ down_full.T @ up_full.T), atol=1e-5))

        state["sigma"] = 0.675
        late = adapter.bypass_forward(linear.forward, x)
        expected_late = linear(x) + (x @ down_full.T @ up_full.T) + 1.5 * (x @ down_late.T @ up_late.T)
        self.assertTrue(torch.allclose(late, expected_late, atol=1e-5))


class _Adaln(torch.nn.Module if torch is not None else object):
    """The shape of ComfyUI's AdalnProj on a pruned base: an 8-wide curve input, no silu."""

    def __init__(self):
        super().__init__()
        self.expand, self.modalities, self.hidden, self.apply_silu = 2, 1, 3, False
        self.linear = torch.nn.Linear(8, 6)


@unittest.skipIf(torch is None, "needs torch and ComfyUI")
class AdalnTest(unittest.TestCase):
    def test_the_update_comes_from_the_grid_row_matching_the_curve_point(self):
        torch.manual_seed(1)
        base = _Adaln()
        grid = h3lora.silu_grid("cpu")
        table = torch.randn(grid.shape[0], 8)
        a, b = torch.randn(4, grid.shape[1]), torch.randn(6, 4)
        rows = torch.tensor([10, 700])
        t_emb = table[rows]
        chunks = h3lora.adaln_forward(base, [(a, b)], table)(t_emb)
        plain = base.linear(t_emb)
        expected = plain + (b @ (a @ grid[rows].T)).T
        self.assertTrue(torch.allclose(torch.cat(chunks, dim=-1), expected.view(2, 6), atol=1e-3))


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "needs CUDA INT8 kernels and ComfyUI")
class Int8FusedFc2BypassTest(unittest.TestCase):
    def test_small_rank1_fc2_lora_survives_at_runtime_instead_of_rounding_to_zero_in_int8(self):
        torch.manual_seed(4)
        device = torch.device("cuda")
        ops = comfy.ops.manual_cast

        class _TinyDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [torch.nn.ModuleDict({"mlp": minimax_model.MLP(256, 512, dtype=torch.bfloat16, device=device, operations=ops)})]
                    + [torch.nn.Identity() for _ in range(49)]
                )

            def forward(self, x, timestep, **kwargs):
                wrappers = comfy.patcher_extension.get_all_wrappers(
                    comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, kwargs.get("transformer_options", {})
                )
                return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                    self._forward, self, wrappers
                ).execute(x, timestep, **kwargs)

            def _forward(self, x, timestep, **kwargs):
                return self.blocks[0]["mlp"](x)

        dm = _TinyDM()
        # Realistic H3 weight scale (~0.02 -> INT8 step ~0.0008, half-step ~0.0004).
        w1 = QuantizedTensor.from_float(
            torch.randn(1024, 256, device=device, dtype=torch.bfloat16) * 0.02,
            "TensorWiseINT8Layout", is_weight=True, per_channel=True, convrot=True,
        )
        w2 = QuantizedTensor.from_float(
            torch.randn(256, 512, device=device, dtype=torch.bfloat16) * 0.02,
            "TensorWiseINT8Layout", is_weight=True, per_channel=True, convrot=True,
        )
        dm.blocks[0]["mlp"].fc1.weight = torch.nn.Parameter(w1, requires_grad=False)
        dm.blocks[0]["mlp"].fc2.weight = torch.nn.Parameter(w2, requires_grad=False)

        patcher = comfy.model_patcher.ModelPatcher(_DummyBase(dm), device, torch.device("cpu"))
        # Rank-1 delta dw = 1.5 * 0.014 * 0.014 = 0.000294 < half an INT8 step (~0.0004), matching MMH3-RealismSlider-V1.
        gen = torch.Generator().manual_seed(7)
        down = (torch.rand((1, 512), generator=gen) * 2 - 1).to(torch.bfloat16) * 0.014
        up = (torch.rand((256, 1), generator=gen) * 2 - 1).to(torch.bfloat16) * 0.014
        with tempfile.TemporaryDirectory() as folder:
            lora_path = os.path.join(folder, "tiny_fc2.safetensors")
            save_file({
                "blocks.0.mlp.fc2.lora_A.weight": down,
                "blocks.0.mlp.fc2.lora_B.weight": up,
            }, lora_path)
            merged = h3lora.apply(patcher, lora_path, "tiny_fc2", 1.5, mode="merge")
            gated = h3lora.apply(patcher, lora_path, "tiny_fc2", 1.5, mode="auto", start_sigma=0.68, end_sigma=0.0)

        # In merge mode, re-quantizing into INT8 wipes out sub-step rank-1 updates; auto keeps 0 merge patches.
        self.assertEqual(len(merged.patches), 1)
        self.assertEqual(len(gated.patches), 0)
        self.assertIsNone(patcher.get_attachment(h3lora.STACK))

        x = torch.randn(1, 16, 256, device=device, dtype=torch.bfloat16)
        base_out = dm(x, torch.tensor([500.0], device=device)).clone()
        opts = {"patches_replace": {}, "wrappers": gated.wrappers}

        _inject(gated)
        try:
            # At sigma=0.95 (> 0.68), the fused INT8 kernel runs untouched and matches base bit-for-bit.
            early_out = dm(x, torch.tensor([950.0], device=device), transformer_options=opts).clone()
            self.assertTrue(torch.equal(early_out, base_out))

            # At sigma=0.50 (<= 0.68), the bf16 runtime bypass fires cleanly.
            late_out = dm(x, torch.tensor([500.0], device=device), transformer_options=opts).clone()
        finally:
            _eject(gated)

        after_eject = dm(x, torch.tensor([500.0], device=device)).clone()
        self.assertTrue(torch.equal(after_eject, base_out))

        h = dm.blocks[0]["mlp"].fc1(x)
        gate, hidden = h.chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate) * hidden
        expected_delta = 1.5 * torch.nn.functional.linear(
            torch.nn.functional.linear(act, down.to(device)), up.to(device)
        )
        cos = torch.nn.functional.cosine_similarity(
            (late_out - base_out).float().flatten(), expected_delta.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.94)
        expected_out = (base_out.float() + expected_delta.float()).to(torch.bfloat16)
        self.assertTrue(torch.allclose(late_out, expected_out, atol=1e-3))


@unittest.skipIf(torch is None, "needs torch and ComfyUI")
class FactorizedHyperFlowAttachmentTest(unittest.TestCase):
    def test_lowrank_and_split_qkv_layers_attach_at_runtime_including_trainer_keys(self):
        import test_hyperflow
        DIMS, tiny_checkpoint = test_hyperflow.DIMS, test_hyperflow.tiny_checkpoint

        with tempfile.TemporaryDirectory() as folder:
            ckpt = os.path.join(folder, "hf_tiny.safetensors")
            tiny_checkpoint(ckpt)
            patcher = hyperflow.load(ckpt)

            hidden = DIMS["hidden_size"]
            ffn = DIMS["ffn_hidden_size"]
            lora_path = os.path.join(folder, "factorized_lora.safetensors")
            save_file({
                # SplitQKV of LowRankLinears in block 1 (trainer lora_unet_ key format):
                "lora_unet_blocks_1_attn_qkv_proj.lora_down.weight": torch.full((2, hidden), 0.1, dtype=torch.float32),
                "lora_unet_blocks_1_attn_qkv_proj.lora_up.weight": torch.full((hidden * 3, 2), 0.1, dtype=torch.float32),
                # LowRankLinear mlp.fc2 in block 2 (mirrors fl2va blocks.46.mlp.fc2):
                "diffusion_model.blocks.2.mlp.fc2.lora_A.weight": torch.full((1, ffn), 0.2, dtype=torch.float32),
                "diffusion_model.blocks.2.mlp.fc2.lora_B.weight": torch.full((hidden, 1), 0.2, dtype=torch.float32),
            }, lora_path)

            patched = h3lora.apply(patcher, lora_path, "factorized_lora", 1.5, mode="auto")

        stack = patched.get_attachment(h3lora.STACK)
        self.assertEqual(len(stack), 1)
        self.assertEqual(sorted(stack[0]["bypass"]), [
            "diffusion_model.blocks.1.attn.qkv_proj.weight",
            "diffusion_model.blocks.2.mlp.fc2.weight",
        ])

        dm = patched.model.diffusion_model
        qkv = dm.blocks[1].attn.qkv_proj
        fc2 = dm.blocks[2].mlp.fc2
        x_qkv = torch.randn(2, 4, hidden, dtype=torch.bfloat16)
        x_fc2 = torch.randn(2, 4, ffn, dtype=torch.bfloat16)
        base_qkv = qkv(x_qkv).clone()
        base_fc2 = fc2(x_fc2).clone()

        _inject(patched)
        try:
            out_qkv = qkv(x_qkv).clone()
            out_fc2 = fc2(x_fc2).clone()
        finally:
            _eject(patched)

        down_q = torch.full((2, hidden), 0.1, dtype=torch.bfloat16)
        up_q = torch.full((hidden * 3, 2), 0.1, dtype=torch.bfloat16)
        exp_qkv = base_qkv + 1.5 * torch.nn.functional.linear(torch.nn.functional.linear(x_qkv, down_q), up_q)
        self.assertTrue(torch.allclose(out_qkv, exp_qkv, atol=2e-2))

        down_f = torch.full((1, ffn), 0.2, dtype=torch.bfloat16)
        up_f = torch.full((hidden, 1), 0.2, dtype=torch.bfloat16)
        exp_fc2 = base_fc2 + 1.5 * torch.nn.functional.linear(torch.nn.functional.linear(x_fc2, down_f), up_f)
        self.assertTrue(torch.allclose(out_fc2, exp_fc2, atol=2e-2))


@unittest.skipIf(torch is None, "needs torch and ComfyUI")
class PrunedBaseAdalnTest(unittest.TestCase):
    """adaLN parts on a pruned base, whose projections take an 8-wide point of the time curve."""

    LAYER = "blocks.0.adaln_proj.linear"
    KEY = "diffusion_model.blocks.0.adaln_proj.linear.weight"

    def setUp(self):
        import test_hyperflow

        torch.manual_seed(5)
        grid = h3lora.silu_grid("cpu")
        dims = dict(test_hyperflow.DIMS, time_embed_dim=8)
        dm = minimax_model.MiniMaxH3Model(**dims, adaln_curve_grid=grid.shape[0], dtype=torch.float32,
                                          operations=comfy.ops.manual_cast)
        with torch.no_grad():
            for parameter in dm.parameters():
                parameter.normal_(std=0.05)
            dm.adaln_t_table.normal_()
        self.dm, self.grid = dm, grid
        self.rows = dm.blocks[0].adaln_proj.linear.out_features
        cpu = torch.device("cpu")
        self.patcher = comfy.model_patcher.ModelPatcher(_DummyBase(dm), cpu, cpu)

    def applied(self, tensors, strength=1.0):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "lora.safetensors")
            save_file(tensors, path)
            return h3lora.apply(self.patcher, path, "lora", strength)

    def test_a_lora_trained_on_a_pruned_base_loads_its_adaln_like_any_layer(self):
        down, up = torch.randn(4, 8) * 0.1, torch.randn(self.rows, 4) * 0.1
        patched = self.applied({self.LAYER + ".lora_A.weight": down, self.LAYER + ".lora_B.weight": up}, 1.5)
        entry = patched.get_attachment(h3lora.STACK)[0]
        self.assertEqual(entry["adaln"], {})
        self.assertEqual(list(entry["bypass"]), [self.KEY])

        proj = self.dm.blocks[0].adaln_proj
        point = self.dm.adaln_t_table[torch.tensor([10, 700])]
        plain = torch.cat(proj(point), dim=-1).clone()
        _inject(patched)
        try:
            out = torch.cat(proj(point), dim=-1).clone()
        finally:
            _eject(patched)
        expected = plain + (1.5 * (up @ (down @ point.T)).T).reshape(plain.shape)
        self.assertTrue(torch.allclose(out, expected, atol=1e-4))
        self.assertTrue(torch.equal(torch.cat(proj(point), dim=-1), plain))

    def test_a_lora_trained_on_a_full_h3_takes_its_adaln_from_the_grid(self):
        down, up = torch.randn(4, self.grid.shape[1]) * 0.1, torch.randn(self.rows, 4) * 0.1
        patched = self.applied({self.LAYER + ".lora_A.weight": down, self.LAYER + ".lora_B.weight": up})
        entry = patched.get_attachment(h3lora.STACK)[0]
        self.assertEqual(list(entry["adaln"]), [self.LAYER])
        self.assertEqual(entry["bypass"], {})

    def test_layers_sized_for_another_model_are_left_out_instead_of_failing_the_render(self):
        hidden = self.dm.hidden_size
        patched = self.applied({
            self.LAYER + ".lora_A.weight": torch.randn(4, 5), self.LAYER + ".lora_B.weight": torch.randn(self.rows, 4),
            "blocks.1.attn.qkv_proj.lora_A.weight": torch.randn(2, hidden + 1),
            "blocks.1.attn.qkv_proj.lora_B.weight": torch.randn(hidden * 3, 2),
            "blocks.2.attn.qkv_proj.lora_A.weight": torch.randn(2, hidden),
            "blocks.2.attn.qkv_proj.lora_B.weight": torch.randn(hidden * 3, 2),
        })
        entry = patched.get_attachment(h3lora.STACK)[0]
        self.assertEqual(entry["adaln"], {})
        self.assertEqual(list(entry["bypass"]), ["diffusion_model.blocks.2.attn.qkv_proj.weight"])
        self.assertEqual(len(patched.patches), 0)


class StackedLoraCompatAndConfigKeyTest(unittest.TestCase):
    """Runs without torch/ComfyUI: verifies WeightAdapterBase inheritance and .config/.bias handling."""

    def _load_stubbed_h3lora(self):
        import importlib
        import importlib.util
        import pathlib
        import sys
        import types
        from unittest import mock

        class _WeightAdapterBase:
            def bypass_forward(self, org_forward, x, *args, **kwargs):
                return org_forward(x, *args, **kwargs) + self.h(x, None)

        class _LoRAAdapter(_WeightAdapterBase):
            def __init__(self, loaded_keys, weights):
                self.loaded_keys = loaded_keys
                self.weights = weights

        class _FakeTensor:
            def __init__(self, shape):
                self.shape = tuple(shape)
                self.ndim = len(self.shape)

            def to(self, **_kwargs):
                return self

        class _PatcherInjection:
            def __init__(self, inject, eject):
                self.inject = inject
                self.eject = eject

        torch_mod = types.ModuleType("torch")
        torch_nn = types.ModuleType("torch.nn")
        torch_nn_f = types.ModuleType("torch.nn.functional")
        torch_nn_f.linear = lambda x, w: x
        torch_nn_f.silu = lambda x: x
        torch_mod.nn = torch_nn
        torch_mod.float32 = "float32"

        comfy_mod = types.ModuleType("comfy")
        comfy_lora = types.ModuleType("comfy.lora")
        comfy_mm = types.ModuleType("comfy.model_management")
        comfy_mm.get_torch_device = lambda: "cpu"
        comfy_ops = types.ModuleType("comfy.ops")
        comfy_pe = types.ModuleType("comfy.patcher_extension")
        comfy_pe.PatcherInjection = _PatcherInjection
        comfy_pe.WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model")
        comfy_utils = types.ModuleType("comfy.utils")
        comfy_utils.load_torch_file = lambda _path, safe_load=True: {}
        comfy_utils.get_attr = lambda obj, path: object()
        class _BypassForwardHook:
            def __init__(self, module, adapter, multiplier=1.0):
                self.module = module
                self.adapter = adapter
                self.multiplier = multiplier

            def inject(self):
                pass

            def eject(self):
                pass

        comfy_wa = types.ModuleType("comfy.weight_adapter")
        comfy_wa.WeightAdapterBase = _WeightAdapterBase
        comfy_wa.LoRAAdapter = _LoRAAdapter
        comfy_wa.BypassForwardHook = _BypassForwardHook

        comfy_mod.lora = comfy_lora
        comfy_mod.model_management = comfy_mm
        comfy_mod.ops = comfy_ops
        comfy_mod.patcher_extension = comfy_pe
        comfy_mod.utils = comfy_utils
        comfy_mod.weight_adapter = comfy_wa

        repo_root = pathlib.Path(__file__).resolve().parents[1]
        stubs = {
            "policy": importlib.import_module("h3_editor.policy"),
            "torch": torch_mod,
            "torch.nn": torch_nn,
            "torch.nn.functional": torch_nn_f,
            "comfy": comfy_mod,
            "comfy.lora": comfy_lora,
            "comfy.model_management": comfy_mm,
            "comfy.ops": comfy_ops,
            "comfy.patcher_extension": comfy_pe,
            "comfy.utils": comfy_utils,
            "comfy.weight_adapter": comfy_wa,
        }
        with mock.patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("_h3lora_stub_test", repo_root / "h3_editor" / "h3lora.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        return mod, _WeightAdapterBase, _LoRAAdapter, _FakeTensor, comfy_lora, comfy_utils

    def test_stacked_lora_avoids_third_party_lora_adapter_tuple_indexing(self):
        mod, WeightAdapterBase, LoRAAdapter, FakeTensor, _, _ = self._load_stubbed_h3lora()
        self.assertTrue(issubclass(mod.StackedLoRA, WeightAdapterBase))
        self.assertFalse(issubclass(mod.StackedLoRA, LoRAAdapter))

        adapter = mod.StackedLoRA(
            "diffusion_model.blocks.0.attn.qkv_proj.weight",
            [(FakeTensor((6, 2)), FakeTensor((2, 4)), 0.85)],
        )
        self.assertEqual(len(adapter.weights), 2)
        self.assertIsInstance(adapter, WeightAdapterBase)
        self.assertNotIsInstance(adapter, LoRAAdapter)

        # Simulate Minimax-H3-Temporal-Latent-Upscaler's _h3_fast_bypass_forward monkey-patch.
        dispatched = []
        adapter.add_to = lambda out, _x, _sigma: (dispatched.append(out), out)[1]

        def simulated_fast_bypass_forward(hook, x, *args, **kwargs):
            adp = hook.adapter
            if (
                isinstance(adp, LoRAAdapter)
                and not getattr(adp, "is_conv", False)
                and adp.weights is not None
                and adp.weights[3] is None
                and adp.weights[4] is None
            ):
                raise AssertionError("fast bypass path must not match StackedLoRA")
            return adp.bypass_forward(hook.original_forward, x, *args, **kwargs)

        hook = type("Hook", (), {"adapter": adapter, "original_forward": lambda _self, x: x})()
        result = simulated_fast_bypass_forward(hook, "out")
        self.assertEqual(result, "out")
        self.assertEqual(dispatched, ["out"])

    def test_module_from_patch_key_parses_weights_biases_and_plain_names(self):
        mod, _, _, _, _, _ = self._load_stubbed_h3lora()
        self.assertEqual(
            mod._module_from_patch_key("diffusion_model.blocks.0.attn.qkv_proj.weight"),
            "blocks.0.attn.qkv_proj",
        )
        self.assertEqual(
            mod._module_from_patch_key("diffusion_model.blocks.0.attn.qkv_proj.bias"),
            "blocks.0.attn.qkv_proj",
        )
        self.assertEqual(
            mod._module_from_patch_key("blocks.0.attn.comfy_attention.config"),
            "blocks.0.attn.comfy_attention.config",
        )

    def test_apply_ignores_config_keys_and_merges_only_bias_diffs(self):
        mod, _, LoRAAdapter, FakeTensor, comfy_lora, comfy_utils = self._load_stubbed_h3lora()

        weight_key = "diffusion_model.blocks.0.attn.qkv_proj.weight"
        bias_key = "diffusion_model.blocks.0.attn.qkv_proj.bias"
        lora_tensors = {
            "blocks.0.attn.qkv_proj.lora_A.weight": FakeTensor((2, 4)),
            "blocks.0.attn.qkv_proj.lora_B.weight": FakeTensor((6, 2)),
            "blocks.0.attn.qkv_proj.diff_b": FakeTensor((6,)),
            "blocks.0.attn.comfy_attention.config": FakeTensor((1,)),
            "blocks.10.attn.comfy_attention.config": FakeTensor((1,)),
            "token_refiner.blocks.0.attn.comfy_attention.config": FakeTensor((1,)),
        }
        comfy_utils.load_torch_file = lambda _path, safe_load=True: dict(lora_tensors)
        load_calls = []

        def fake_load_lora(_lora, to_load, log_missing=True):
            load_calls.append(dict(to_load))
            return {
                weight_key: LoRAAdapter(
                    set(),
                    (FakeTensor((6, 2)), FakeTensor((2, 4)), None, None, None, None),
                ),
                bias_key: ("diff", (FakeTensor((6,)),)),
                "blocks.0.attn.comfy_attention.config": ("config", (FakeTensor((1,)),)),
                "blocks.10.attn.comfy_attention.config": ("config", (FakeTensor((1,)),)),
                "token_refiner.blocks.0.attn.comfy_attention.config": ("config", (FakeTensor((1,)),)),
            }

        comfy_lora.load_lora = fake_load_lora

        class _FakeDM:
            def __init__(self):
                self.blocks = [object()] * 50

            def parameters(self):
                return iter(())

            def named_modules(self):
                return iter(())

        class _FakeModel:
            def __init__(self):
                self.diffusion_model = _FakeDM()

            def state_dict(self):
                return {weight_key: FakeTensor((6, 4))}

        class _FakePatcher:
            def __init__(self):
                self.model = _FakeModel()
                self.patches = {}
                self.attachments = {}
                self.injections = {}

            def clone(self):
                return self

            def add_patches(self, patches, strength):
                self.patches.update({k: (v, strength) for k, v in patches.items()})

            def get_attachment(self, key):
                return self.attachments.get(key)

            def set_attachments(self, key, value):
                self.attachments[key] = value

            def get_model_object(self, _path):
                return object()

            def set_injections(self, key, value):
                self.injections[key] = value

            def remove_injections(self, key):
                self.injections.pop(key, None)

            def remove_wrappers_with_key(self, *_args):
                pass

        patcher = _FakePatcher()
        with self.assertLogs(level="INFO") as logs:
            mod.apply(patcher, "fake.safetensors", "fake_lora", 0.85, mode="auto")

        joined = "\n".join(logs.output)
        self.assertNotIn("mfy_attention", joined)
        self.assertNotIn("ocks.0.attn.comfy_attention", joined)
        self.assertNotIn("omfy_attention", joined)
        self.assertNotIn("this model does not have", joined)
        # Only the bias diff is merged; the weight stays in bypass (not double-applied).
        self.assertEqual(list(patcher.patches.keys()), [bias_key])
        self.assertEqual(list(patcher.attachments[mod.STACK][0]["bypass"].keys()), [weight_key])
        self.assertEqual(len(load_calls), 1)
        self.assertIn("1 at run time, 1 merged", joined)


if __name__ == "__main__":
    unittest.main()
