"""CPU regressions for the merger and Gradio handlers."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

import anima_merger as merger
import merge_core as core
import lora_tools as lt
from amutil import check_outputs, read_header, read_lineage, lineage_metadata

with patch.dict(sys.modules, {"gradio": SimpleNamespace(Error=ValueError)}):
    import app


class MergerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        runtime = tempfile.TemporaryDirectory()
        self.addCleanup(runtime.cleanup)
        queue = patch.object(app, "_queue", app.TaskQueue(Path(runtime.name) / "queue.json", app.execute_ticket))
        queue.start()
        self.addCleanup(queue.stop)
        self.out = self.root / "result.safetensors"
        settings = patch.dict(app.SET, out_dir=tmp.name, lora_dir=tmp.name, models_dir=tmp.name)
        settings.start()
        self.addCleanup(settings.stop)

    def test_existing_file_and_duplicate_plan(self):
        with self.assertRaises(FileExistsError):
            check_outputs([self.out, self.out])
        self.out.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            merger.save_with_progress({"x": torch.zeros(1)}, str(self.out))
        self.assertEqual(self.out.read_bytes(), b"original")

    def test_nonfinite_and_roundtrip(self):
        for x in [float("nan"), 1e6, -float("inf")]:
            with self.assertRaises(ValueError):
                merger.save_with_progress({"x": torch.tensor([x]).half()}, str(self.out))
            self.assertFalse(self.out.exists())
            self.assertFalse(list(self.root.glob("*.part")))
        x = torch.eye(3).bfloat16()
        merger.save_with_progress({"x": x}, str(self.out))
        self.assertTrue(torch.equal(load_file(str(self.out))["x"], x))

    def test_lora_shape(self):
        path = self.root / "a.safetensors"
        save_file({"a.lora_up.weight": torch.ones(2, 1),
                   "a.lora_down.weight": torch.ones(1, 6)}, str(path))
        f, groups, _, _ = lt.group_lora(str(path))
        with self.assertRaises(ValueError):
            lt.lora_delta(f, groups["a"], (3, 4))
        self.assertEqual(lt.lora_delta(f, groups["a"], (2, 6, 1, 1))[0].shape, (2, 6, 1, 1))

    def test_architecture(self):
        keys = ["blocks.27.q_proj"]
        with self.assertRaises(SystemExit):
            lt.source_depth(keys, {})
        self.assertEqual(lt.source_depth(keys, {"anima_blocks": "40"}), 40)
        self.assertEqual(lt.source_depth(keys, {}, "40"), 40)
        with self.assertRaises(SystemExit):
            lt.source_depth(["blocks.39.q_proj"], {}, "28")

    def test_bias_follows_weight(self):
        base, adapter = self.root / "base.safetensors", self.root / "lora.safetensors"
        weights = {f"blocks.{i}.q.weight": torch.zeros(2, 2) for i in range(40)}
        weights.update({f"blocks.{i}.q.bias": torch.zeros(2) for i in range(40)})
        save_file(weights, str(base))
        save_file({"blocks.1.q.diff": torch.ones(2, 2),
                   "blocks.1.q.diff_b": torch.ones(2)}, str(adapter))
        lt.cmd_bake(SimpleNamespace(model=str(base), lora=[str(adapter) + ":2"], source_blocks="28",
                                    deep="L01:*:0,L02:*:0.5", m_inserted=0.25, cap=0,
                                    dry_run=False, out=str(self.out), save_dtype=None))
        result = load_file(str(self.out))
        for key in ("weight", "bias"):
            self.assertTrue((result["blocks.1.q." + key] == 0).all())
            self.assertTrue((result["blocks.2.q." + key] == 0.25).all())

    def test_dora_conversion(self):
        p = self.root / "adapter.safetensors"
        save_file({"blocks.1.q.dora_scale": torch.ones(1, 2)}, str(p))
        with self.assertRaises(SystemExit):
            lt.convert_one(str(p), str(self.out), 40, 0.5, "28")
        self.assertFalse(self.out.exists())

    def test_conversion_collision_before_first_write(self):
        paths = []
        for name in ("left", "right"):
            folder = self.root / name
            folder.mkdir()
            path = folder / "style.safetensors"
            save_file({"blocks.1.q.diff": torch.ones(2, 2)}, str(path))
            paths.append(str(path))
        with self.assertRaises(FileExistsError):
            lt.cmd_lora_convert(SimpleNamespace(lora=paths, to="40", source_blocks="28",
                                                 suffix="", out=None, out_dir=str(self.root), m_inserted=0))
        self.assertFalse(list(self.root.glob("*.safetensors")))

    def test_recipe(self):
        model = self.root / "base.safetensors"
        model.touch()
        step = "Style = extract tuned=base base=base"
        with self.assertRaises(ValueError):
            app.parse_recipe(step + "\nStyle = bake model=$Style lora=base")
        used = set()
        steps = app.parse_recipe(step + "\nFinal = bake model=base lora=$Style:0.7", used)
        self.assertEqual(used, {"Style"})
        self.assertIn(steps[0][2] + ":0.7", steps[1][1])

    def test_recipe_roundtrip(self):
        base = {f"blocks.{i}.q.weight": torch.eye(2) for i in range(40)}
        tuned = dict(base)
        tuned["blocks.27.q.weight"] = 3 * torch.eye(2)
        save_file(base, str(self.root / "base.safetensors"))
        save_file(tuned, str(self.root / "tuned.safetensors"))

        def execute(jobs, after):
            for args in jobs:
                with patch.object(sys, "argv", ["merger", *args]), patch.object(merger, "safe_print_setup"):
                    merger.main()
            after(True, [])
            return []

        recipe = ("Style = extract tuned=tuned base=base rank=2 dtype=fp32 device=cpu\n"
                  "Final = bake model=base lora=$Style:0.5")
        with patch.object(app, "plain", side_effect=execute):
            list(app.do_recipe(recipe, True))
        self.assertFalse((self.root / "Style.safetensors").exists())
        final = load_file(str(self.root / "Final.safetensors"))
        torch.testing.assert_close(final["blocks.27.q.weight"], 2 * torch.eye(2))
        torch.testing.assert_close(final["blocks.39.q.weight"], torch.eye(2))

    def test_auto_and_streaming_merge(self):
        files = [self.root / (name + ".safetensors") for name in "abc"]
        for file, values in zip(files, [(10., 10.), (2., 4.), (1., 2.)]):
            save_file({f"blocks.{i}.q.weight": torch.full((2, 2), v)
                       for i, v in enumerate(values)}, str(file))
        paths = list(map(str, files))
        state, _, rows, _, _ = list(app.preview_m(*paths, 1))[-1]
        self.assertAlmostEqual(state["m"], 1 / 15)
        self.assertEqual(rows, [[0, 10., 0.1], [1, 20., 0.05]])
        with self.assertRaises(ValueError):
            app.apply_recommendation(state, *paths, 2, True)
        m, blocks, *_ = app.apply_recommendation(state, *paths, 1, True)
        argv = ["merger", "merge", "--a", paths[0], "--b", paths[1], "--c", paths[2],
                "--out", str(self.out), "--m", m, "--block-m", blocks, "--save-dtype", "fp32"]
        with patch.object(sys, "argv", argv), patch.object(merger, "safe_print_setup"):
            merger.main()
        for value in load_file(str(self.out)).values():
            torch.testing.assert_close(value, torch.full((2, 2), 10.1))

    def test_adaptive_rank(self):
        singular = torch.tensor([4., 3., 0.])
        self.assertEqual(lt.energy_rank(singular, 25., 3, 0.6), 1)
        self.assertEqual(lt.energy_rank(singular, 25., 3, 0.95), 2)
        self.assertEqual(lt.energy_rank(singular, 25., 1, 0.95), 1)
        base, tuned = self.root / "base.safetensors", self.root / "tuned.safetensors"
        save_file({"blocks.0.q.weight": torch.eye(2)}, str(base))
        save_file({"blocks.0.q.weight": torch.diag(torch.tensor([5., 4.]))}, str(tuned))
        argv = ["merger", "extract", "--base", str(base), "--tuned", str(tuned),
                "--out", str(self.out), "--rank", "2", "--energy", "0.6", "--device", "cpu"]
        with patch.object(sys, "argv", argv), patch.object(merger, "safe_print_setup"):
            merger.main()
        result = load_file(str(self.out))
        _, meta = read_header(str(self.out))
        self.assertEqual(meta["ss_sd_model_name"], base.name)
        self.assertEqual([r["role"] for r in read_lineage(meta)[0]], ["tuned", "base"])
        self.assertEqual(result["diffusion_model.blocks.0.q.lora_down.weight"].shape, (1, 2))

    def test_late_stream_failure(self):
        specs = {k: torch.empty(1, device="meta") for k in ("a", "b")}
        def read(k):
            return torch.tensor([1. if k == "a" else float("inf")])
        with self.assertRaises(ValueError):
            merger.save_with_progress(specs, str(self.out), read_tensor=read)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob("*.part")))

    def test_disk_preflight(self):
        with patch.object(merger.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaises(OSError):
                merger.save_with_progress({"x": torch.zeros(1)}, str(self.out))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_streamed_adapter_sum(self):
        key = "blocks.0.q.weight"
        base = self.root / "base.safetensors"
        save_file({key: torch.eye(2)}, str(base))
        adapter = self.root / "adapter.safetensors"
        save_file({"blocks.0.q.diff": torch.ones(2, 2)}, str(adapter))
        lt.cmd_bake(SimpleNamespace(model=str(base), lora=[str(adapter) + ":1", str(adapter) + ":-0.25"],
                                    source_blocks="28", deep="", m_inserted=0, cap=0,
                                    dry_run=False, out=str(self.out), save_dtype="fp16"))
        weights = load_file(str(self.out))
        torch.testing.assert_close(weights[key], (torch.eye(2) + 0.75).half())

    def merge_inputs(self):
        names = [str(self.root / f"{name}.safetensors") for name in "abc"]
        generator = torch.Generator().manual_seed(7)
        for path in names:
            save_file({f"blocks.{i}.q.weight": torch.randn(4, 4, generator=generator)
                       for i in range(3)}, path)
        return ["merge", "--a", names[0], "--b", names[1], "--c", names[2]]

    def cli(self, args):
        with patch.object(sys, "argv", ["merger", *args]), patch.object(merger, "safe_print_setup"):
            merger.main()

    def test_consensus_votes(self):
        x = torch.tensor([[2., -4., 2., 0., -3.]])
        y = torch.tensor([[4., 1., -2., 5., -1.]])
        expected = torch.tensor([[3., -4., 0., 5., -2.]])
        for mode in merger.CONSENSUS:
            torch.testing.assert_close(merger.consensus_delta(x, y, mode, 1., None), expected)
        torch.testing.assert_close(merger.consensus_delta(x, y, "ties", .2, None),
                                   torch.tensor([[0., -4., 0., 5., 0.]]))

    def test_svd_delta_rank_and_seed(self):
        d = torch.diag(torch.tensor([4., 2., 1.]))
        torch.testing.assert_close(merger.svd_delta(d, 1, 0), torch.diag(torch.tensor([4., 0., 0.])))
        large = torch.randn(18, 12)
        state = torch.get_rng_state()
        out = merger.svd_delta(large, 2, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(out, merger.svd_delta(large, 2, 42))
        self.assertLessEqual(int(torch.linalg.matrix_rank(out)), 2)

    def test_grid_svd_reuses_decomposition(self):
        args = self.merge_inputs() + ["--mode", "svd_delta", "--svd-rank", "1"]
        with patch.object(core, "svd_delta", wraps=core.svd_delta) as svd:
            self.cli(args + ["--grid", "1", str(self.out), "--grid", ".5", str(self.root / "other")])
            self.assertEqual(svd.call_count, 3)
        with self.assertRaises(SystemExit):
            self.cli(args + ["--svd-rank", "0", "--out", str(self.root / "invalid")])

    def test_auto_modes_match_saved_weights(self):
        import json
        inputs = self.merge_inputs()
        original = load_file(inputs[2])
        for mode in ("ties", "dare_ties", "svd_delta", "topk", "dare", "ortho", "ortho_delta"):
            with self.subTest(mode=mode):
                args = inputs + ["--mode", mode, "--seed", "42"]
                with patch.object(merger, "log") as log:
                    self.cli(args + ["--recommend", "1", "--svd-rank", "2"])
                result = next(json.loads(call.args[0][7:]) for call in log.call_args_list
                              if str(call.args[0]).startswith("@@AUTO "))
                self.assertEqual(result["mode"], mode)
                if mode == "svd_delta":
                    self.assertLessEqual(result["svd_rank"], 2)
                    args += ["--svd-rank", str(result["svd_rank"])]
                elif mode in ("ties", "dare_ties", "topk", "dare"):
                    args += ["--density", str(result["density"])]
                out = str(self.root / (mode + ".safetensors"))
                self.cli(args + ["--m", str(result["m"]), "--block-m", result["block_m"],
                                 "--out", out, "--save-dtype", "fp32"])
                for key, value in load_file(out).items():
                    ratio = (value - original[key]).norm() / original[key].norm()
                    self.assertAlmostEqual(float(ratio), .01, places=5)

    def test_auto_ui_keeps_mode_and_checks_seed(self):
        paths = self.merge_inputs()[2::2]
        state = list(app.preview_m(*paths, 1, "dare_ties", 123, 32))[-1][0]
        applied = app.apply_recommendation(state, *paths, 1, True, "dare_ties", 123, 32)
        self.assertEqual(applied[2], "dare_ties")
        self.assertEqual(applied[-2], state["density"])
        with self.assertRaises(ValueError):
            app.apply_recommendation(state, *paths, 1, True, "dare_ties", 124, 32)

    def test_dare_zero_block_keeps_later_masks(self):
        args = self.merge_inputs() + ["--mode", "dare", "--seed", "27", "--density", ".5", "--m", "1"]
        other = str(self.root / "skipped.safetensors")
        self.cli(args + ["--out", str(self.out)])
        self.cli(args + ["--out", other, "--block-m", "0:0"])
        key = "blocks.1.q.weight"
        torch.testing.assert_close(load_file(str(self.out))[key], load_file(other)[key])

    def test_auto_rank_one_and_nonlinear_guard(self):
        paths = self.merge_inputs()[2::2]
        for path, value in zip(paths, [1., 3., 1.]):
            save_file({"blocks.0.q.weight": torch.full((8, 8), value)}, path)
        state = list(app.preview_m(*paths, 1, "svd_delta"))[-1][0]
        self.assertEqual(state["svd_rank"], 1)
        with self.assertRaises(SystemExit):
            merger.recommend_merge(None, None, 1, "normdir")

    def test_auto_session_reuses_full_precision_measurements(self):
        paths = self.merge_inputs()[2::2]
        state = list(app.preview_m(*paths, 1))[-1][0]
        with patch.object(app, "run_jobs", side_effect=AssertionError("cache miss")):
            cached = list(app.preview_m(*paths, 2, previous=state))[-1][0]
        self.assertAlmostEqual(cached["m"], state["m"] * 2)
        self.assertEqual(cached["signature"][0], 2)
        self.assertEqual(state["signature"][0], 1)
        with patch.object(app, "run_jobs", return_value=[]) as jobs:
            list(app.preview_m(*paths, 1, mode="ties", previous=state))
            Path(paths[0]).touch()
            list(app.preview_m(*paths, 1, previous=state))
            self.assertEqual(jobs.call_count, 2)

    def test_estimate_grid_without_loading_weights(self):
        other = self.root / "other.safetensors"
        args = self.merge_inputs() + ["--grid", "1", str(self.out), "--grid", ".5", str(other)]
        with patch.object(merger.Model, "get", side_effect=AssertionError("loaded weights")), \
                patch.object(merger, "check_capacity", wraps=merger.check_capacity) as check:
            self.cli(args + ["--estimate"])
        self.assertFalse(self.out.exists() or other.exists())
        sizes = check.call_args.args[1]
        self.cli(args)
        self.assertEqual(sizes, [self.out.stat().st_size, other.stat().st_size])

    def test_workspace_is_per_tensor_not_per_variant(self):
        specs = {"x": torch.empty(64, 32, dtype=torch.float16, device="meta")}
        ram, payload = merger.resource_estimate(specs, "add", 1)
        self.assertEqual(payload, 4096)
        self.assertEqual(merger.resource_estimate(specs, "add", 4), (ram, 4 * payload))
        self.assertGreater(merger.resource_estimate(specs, "ties", 1)[0], ram)

    def test_lineage_trainer_to_second_merge_and_report(self):
        import analysis
        args = self.merge_inputs()
        weights = load_file(args[4])
        save_file(weights, args[4], metadata={"ss_sd_model_name": r"C:\private\base.safetensors",
                  "ss_new_sd_model_hash": "a" * 64, "ss_epoch": "4", "ss_steps": "180",
                  "ss_datasets": "private captions", "ss_network_dim": "32"})
        first = str(self.root / "first.safetensors")
        self.cli(args + ["--out", first, "--m", ".4"])
        args[2], args[4] = first, args[6]
        self.cli(args + ["--out", str(self.out)])
        _, meta = read_header(str(self.out))
        rows, partial = read_lineage(meta)
        self.assertFalse(partial)
        self.assertEqual(rows[0]["M"], "0.4")
        source = next(r for r in rows if r.get("ss_epoch"))
        self.assertEqual(source["ss_sd_model_name"], "base.safetensors")
        self.assertEqual(source["via"], "first.safetensors")
        self.assertNotIn("private", meta["anima_lineage"])
        with patch.object(analysis.Report, "save", autospec=True) as saved:
            self.cli(["meta", "--files", str(self.out)])
        self.assertIn("a" * 64, str(saved.call_args.args[0].data["lineage"]))

    def test_lineage_limits_and_old_recipes(self):
        old = {"anima_merger": '{"mode":"merge","A":"/old/model.safetensors"}',
               "anima_lineage": "broken"}
        rows, partial = read_lineage({"anima_lineage": lineage_metadata([("B", "x", old)])})
        self.assertEqual(rows[-1]["file"], "model.safetensors")
        self.assertFalse(partial)
        many = [("B", str(i), {}) for i in range(80)]
        rows, partial = read_lineage({"anima_lineage": lineage_metadata(many)})
        self.assertTrue(partial)
        self.assertEqual(len(rows), 64)

    def test_core_tensor_stream_without_files(self):
        a, b, c = torch.ones(3, 3), torch.eye(3), torch.zeros(3, 3)
        seen = []
        engine = core.MergeEngine()
        results = list(engine.merge(a, b, c, [0., .5, -1.], inspect=lambda *xs: seen.append(xs[-1])))
        self.assertEqual(len(seen), 1)
        for actual, expected in zip(results, [a, a + .5 * b, a - b]):
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(a, torch.ones_like(a))

    def test_core_rejects_bad_requests_without_exiting(self):
        for opts in ({"mode": "bad"}, {"density": 0}, {"svd_rank": 0}):
            with self.assertRaises(ValueError):
                core.MergeEngine(**opts)
        x = torch.eye(2)
        with self.assertRaises(ValueError):
            list(core.MergeEngine().merge(x, x, x[:1], [1.]))
        with self.assertRaises(ValueError):
            core.recommend_merge(None, None, 1, "normdir")

    def test_core_auto_m_in_memory(self):
        def source(value):
            tensor = torch.full((2, 2), value)
            return SimpleNamespace(blocks={0: {}}, shape=lambda key: tensor.shape, get=lambda key: tensor)
        index = {("b", 0, "q.weight"): "q"}
        steps = []
        result = core.recommend_merge([source(10.), source(2.), source(1.)], [index] * 3,
                                      1, on_step=lambda: steps.append(True))
        self.assertAlmostEqual(result["m"], .1)
        self.assertEqual(len(steps), 1)

    def test_grid_matches_individual_merges(self):
        common = self.merge_inputs() + ["--seed", "123", "--deep", "L01:*:{M}, L02:*:0.6"]
        for mode in merger.MODES:
            with self.subTest(mode=mode):
                args = common + ["--mode", mode]
                grid = []
                paths = []
                for i, m in enumerate(["0", "0.3", "-0.5"]):
                    single = self.root / f"{mode}-{i}-single"
                    batch = self.root / f"{mode}-{i}-grid"
                    self.cli([*args, "--m", m, "--out", str(single)])
                    grid += ["--grid", m, str(batch)]
                    paths.append((single, batch))
                self.cli(args + grid)
                for single, batch in paths:
                    self.assertEqual(single.read_bytes(), batch.read_bytes())

    def test_grid_existing_destination(self):
        args = self.merge_inputs()
        existing = self.root / "previous"
        existing.write_bytes(b"first")
        with self.assertRaises(SystemExit):
            self.cli(args + ["--grid", "0.5", str(self.out), "--grid", "0.6", str(existing)])
        self.assertEqual(existing.read_bytes(), b"first")
        self.assertFalse(self.out.exists())

    def test_grid_reads_donor_once(self):
        args = self.merge_inputs()
        reads = []
        original = merger.Model.get

        def get(model, name):
            reads.append((model.label, name))
            return original(model, name)

        with patch.object(merger.Model, "get", get):
            self.cli(args + ["--grid", ".2", str(self.out), "--grid", ".8", str(self.root / "other")])
        for label in ("B", "C"):
            self.assertEqual(sum(name == label for name, _ in reads), 3)

    def test_preflight_has_no_output(self):
        args = self.merge_inputs()
        save_file({"blocks.0.q.weight": torch.ones(3, 3),
                   "blocks.2.q.weight": torch.ones(4, 4)}, args[4])
        with patch.object(merger, "log") as messages:
            self.cli(args + ["--preflight", "--out", str(self.out)])
        self.assertIn("1 / 1", str(messages.call_args_list))
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob("*.part")))

    def test_grid_disk_budget(self):
        args = self.merge_inputs()
        one = self.root / "one"
        two = self.root / "two"
        with patch.object(merger, "check_capacity", wraps=merger.check_capacity) as capacity:
            self.cli(args + ["--out", str(one), "--preflight"])
        required = capacity.call_args.args[1][0]
        with patch.object(merger.shutil, "disk_usage", return_value=SimpleNamespace(free=required)):
            self.cli(args + ["--out", str(one), "--preflight"])
            with self.assertRaises(OSError):
                self.cli(args + ["--grid", ".2", str(one), "--grid", ".8", str(two)])
        self.assertFalse(one.exists())
        self.assertFalse(two.exists())

    def test_grid_overflow_rolls_back(self):
        args = self.merge_inputs() + ["--save-dtype", "fp16", "--grid", ".1", str(self.out),
                                      "--grid", "1e10", str(self.root / "bad")]
        for extra in [["--preflight"], []]:
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                self.cli(args + extra)
            self.assertFalse(self.out.exists())
            self.assertFalse((self.root / "bad").exists())
            self.assertFalse(list(self.root.glob("*.part")))

    def test_ui_grid_single_job(self):
        inputs = ["a", "b", "c", "0.3,0.6", None, None, "", "test", "same", False,
                  "", "", "L01:*:{M}", "add", 0.2, 0]
        with patch.object(app, "plain", side_effect=lambda jobs: jobs):
            jobs = list(app.do_merge(*inputs))
            checks = list(app.preflight_merge(*inputs))
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].count("--grid"), 2)
        self.assertIn("L01:*:{M}", jobs[0])
        self.assertIn("--preflight", checks[0])

    def balance_files(self):
        model = self.root / "base.safetensors"
        save_file({f"blocks.{i}.q.weight": torch.eye(2) for i in range(2)}, str(model))
        paths = []
        for i, (block, delta) in enumerate([(0, torch.eye(2)), (0, torch.eye(2)),
                                            (1, torch.eye(2)), (0, torch.eye(2).flip(0))]):
            path = self.root / f"adapter{i}.safetensors"
            save_file({f"blocks.{block}.q.diff": delta.contiguous()}, str(path))
            paths.append(str(path))
        return str(model), paths

    def balance_result(self, model, rows, *extra):
        args = ["bake", "--model", model, "--source-blocks", "40", "--balance", "10"]
        for path, strength in rows:
            args.extend(["--lora", f"{path}:{strength}"])
        with patch.object(lt, "log") as messages:
            self.cli([*args, *extra])
        import json
        return json.loads(messages.call_args.args[0].removeprefix("@@BALANCE "))

    def test_signed_conflicts(self):
        model, paths = self.balance_files()
        result = self.balance_result(model, zip(paths, [1, -1, 0.3, 0.4]))
        pairs = {(a, b): (shared, opposed, cosine, key)
                 for a, b, shared, opposed, cosine, key in result["pairs"]}
        self.assertEqual(pairs[1, 2], (1, 1, -1, "blocks.0.q.weight"))
        self.assertEqual(pairs[1, 3], (0, 0, None, ""))
        self.assertEqual(pairs[1, 4], (1, 0, 0, ""))
        self.assertLess(result["strengths"][1], 0)
        self.assertLessEqual(result["after_pct"], 10.00001)

    def test_aligned_limit_and_bake(self):
        model, paths = self.balance_files()
        result = self.balance_result(model, zip(paths, [1, 1]), "--priorities", "3,1")
        self.assertEqual(result["pairs"][0][4], 1)
        self.assertAlmostEqual(result["strengths"][0] / result["strengths"][1], 3)
        self.assertAlmostEqual(result["after_pct"], 10)
        args = ["bake", "--model", model, "--source-blocks", "40", "--out", str(self.out)]
        for path, value in zip(paths, result["strengths"]):
            args.extend(["--lora", f"{path}:{value}"])
        self.cli(args)
        actual = load_file(str(self.out))["blocks.0.q.weight"]
        torch.testing.assert_close(actual, torch.eye(2) * 1.1)

    def test_cap_disabled_and_deep(self):
        model, paths = self.balance_files()
        result = self.balance_result(model, zip(paths, [0.02, 0, 0.9]), "--deep", "L01:*:0", "--cap", "0.01")
        self.assertEqual(result["strengths"], [0.02, 0, 0.9])
        self.assertEqual(result["clipped_after"], 1)
        self.assertAlmostEqual(result["after_pct"], 1)
        self.assertEqual(result["rows"][2][2], 0)

    def test_balance_mapped_bias_and_clipping(self):
        base, adapter = self.root / "base.safetensors", self.root / "adapter.safetensors"
        weights = {f"blocks.{i}.q.weight": torch.eye(2) for i in range(40)}
        weights.update({f"blocks.{i}.q.bias": torch.ones(2) for i in range(40)})
        save_file(weights, str(base))
        save_file({"blocks.1.q.diff": torch.eye(2), "blocks.1.q.diff_b": torch.ones(2)}, str(adapter))
        result = self.balance_result(str(base), [(str(adapter), 1.)], "--source-blocks", "28",
                                     "--deep", "L01:*:0", "--m-inserted", "0.5")
        self.assertEqual(result["rows"][0][2], 2)
        self.assertAlmostEqual(result["before_pct"], 50., places=4)
        self.assertAlmostEqual(result["strengths"][0], 0.2, places=5)

    def test_dora_balance_uses_base(self):
        model, paths = self.balance_files()
        save_file({"blocks.0.q.lora_up.weight": torch.zeros(2, 1),
                   "blocks.0.q.lora_down.weight": torch.ones(1, 2),
                   "blocks.0.q.dora_scale": torch.full((1, 2), 2.)}, paths[0])
        result = self.balance_result(model, [(paths[0], 1)])
        self.assertAlmostEqual(result["before_pct"], 100, places=3)
        self.assertAlmostEqual(result["strengths"][0], 0.1, places=5)

    def test_balance_validation(self):
        model, paths = self.balance_files()
        for bad in ["1", "1,0", "nan,1", "x,1"]:
            with self.assertRaises(SystemExit):
                self.balance_result(model, zip(paths, [1, 1]), "--priorities", bad)
        with self.assertRaises(SystemExit):
            self.balance_result(model, [(paths[0], 0)])
        self.assertFalse(self.out.exists())

    def test_balance_preview_and_stale_settings(self):
        model, paths = self.balance_files()
        rows = [[paths[0], 1.], [paths[1], 1.]]
        inputs = [model, rows, "", 0, 0, "40", 10, ""]
        old_files = set(self.root.iterdir())
        state, _, _, pairs, _, _ = list(app.preview_balance(*inputs))[-1]
        self.assertEqual(set(self.root.iterdir()), old_files)
        self.assertEqual(pairs[0][4], "1.0")
        applied = app.apply_balance(state, *inputs)
        self.assertAlmostEqual(applied[0][1], 0.05)
        rows[0][1] = -1
        with self.assertRaises(ValueError):
            app.apply_balance(state, *inputs)

    def parent_model(self, name, value, prefix="", width=3):
        path = self.root / (name + ".safetensors")
        path.parent.mkdir(exist_ok=True, parents=True)
        save_file({prefix + "blocks.0.q.weight": torch.full((width,), float(value)),
                   prefix + "blocks.1.q.weight": torch.ones(3)}, str(path))
        return str(path)

    def suggestions(self, target, exact=True):
        import analysis
        import json
        import profiles
        with patch.object(analysis, "log") as log, patch.object(profiles, "ROOT", self.root):
            self.cli(["parent", "--suggest", "--target", target, "--cands", str(self.root),
                      "--device", "cpu"] + (["--exact"] if exact else []))
            return json.loads(log.call_args.args[0].removeprefix("@@PARENT "))

    def test_parent_filters_and_cache(self):
        target = self.parent_model("target", 10.)
        self.parent_model("copy", 10.)
        self.parent_model("wrong-shape", 10., width=4)
        self.parent_model("nonfinite", float("nan"))
        save_file({"blocks.1.q.weight": torch.ones(3)}, str(self.root / "partial.safetensors"))
        near = self.parent_model("one/base", 9.9, "net.")
        far = self.parent_model("two/base", 9., "diffusion_model.")
        exact = self.suggestions(target)
        self.assertEqual(exact["suggested"], near)
        self.assertEqual([x["path"] for x in exact["ranking"]], [near, far])
        self.assertEqual(exact["ranking"][0]["unchanged"], 1)
        self.assertAlmostEqual(exact["gap"], 10., places=3)
        cached = self.suggestions(target, exact=False)
        self.assertEqual(cached["ranking"], exact["ranking"])
        with patch("profiles.build", side_effect=AssertionError("unexpected rebuild")):
            self.assertEqual(self.suggestions(target, exact=False), cached)

    def test_existing_parent_report_with_reference(self):
        import analysis
        target = self.parent_model("target", 10.)
        reference = self.parent_model("reference", 5.)
        near = self.parent_model("near", 9.5)
        with patch.object(analysis.Report, "save", autospec=True) as saved:
            self.cli(["parent", "--target", target, "--cands", near,
                      "--base", reference, "--exact", "--device", "cpu"])
        report = saved.call_args.args[0]
        self.assertEqual(report.data["ranking"][0]["candidate"], near)
        self.assertAlmostEqual(report.data["ranking"][0]["ratio"], 0.1)

    def test_parent_ambiguous(self):
        target = self.parent_model("target", 10.)
        self.parent_model("only", 9.)
        result = self.suggestions(target)
        self.assertEqual(result["reason"], "single")
        self.assertIsNone(result["suggested"])
        self.parent_model("sibling", 11.)
        result = self.suggestions(target)
        self.assertEqual(result["reason"], "tie")
        self.assertIsNone(result["suggested"])

    def test_parent_distant(self):
        target = self.parent_model("target", 10.)
        self.parent_model("far", 6.)
        self.parent_model("farther", 1.)
        result = self.suggestions(target)
        self.assertIsNone(result["suggested"])
        self.assertEqual(result["reason"], "distant")

    def test_parent_only_copies(self):
        target = self.parent_model("target", 10.)
        self.parent_model("copy", 10.)
        with self.assertRaises(SystemExit):
            self.suggestions(target)

    def test_parent_sparse_change_outside_sketch(self):
        import profiles
        key = "blocks.0.q.weight"
        x = torch.ones(profiles.SKETCH * 3)
        unseen = next(iter(set(range(x.numel())) - set(profiles._sample_idx(key, x.numel()).tolist())))
        target = str(self.root / "target.safetensors")
        other = str(self.root / "parent.safetensors")
        save_file({key: x}, target)
        x[unseen] += 1
        save_file({key: x}, other)
        result = self.suggestions(target, exact=False)
        self.assertEqual(result["ranking"][0]["path"], other)
        self.assertGreater(result["ranking"][0]["distance_pct"], 0)

    def test_parent_ui_and_stale_selection(self):
        target = self.parent_model("B", 10.)
        near = self.parent_model("near", 9.9)
        self.parent_model("far", 9.)
        inputs = [target, [], str(self.root), True]
        with patch.object(app.gr, "update", create=True, side_effect=lambda **kw: kw):
            state, _, rows, dropdown, log, _ = list(app.preview_parent(*inputs))[-1]
        self.assertEqual(dropdown["value"], near, log)
        self.assertEqual(len(rows), 2)
        self.assertEqual(app.apply_parent(state, near, *inputs), near)
        with self.assertRaises(ValueError):
            app.apply_parent(state, target, *inputs)
        self.parent_model("extra", 9.99)
        with self.assertRaises(ValueError):
            app.apply_parent(state, near, *inputs)

    def test_grid(self):
        with patch.object(app, "plain", side_effect=lambda jobs: jobs):
            jobs = list(app.do_bake("base", [["style", 1]], "", 0, 0, "x"*180, None, False, "0.5,1"))
        self.assertEqual(len({j[j.index("--out")+1] for j in jobs}), 2)

    def test_queue_accepts_second_request(self):
        import threading
        gate = threading.Event()
        order = []

        def execute(ticket, publish):
            order.append(ticket.record["id"])
            self.assertTrue(gate.wait(5))
            publish(("done", "", None))
            return True

        app._queue.execute = execute
        first = app.run_jobs([["info"]])
        second = app.run_jobs([["info"]])
        next(first)
        next(second)
        gate.set()
        self.assertEqual(list(second)[-1][0], "done")
        list(first)
        self.assertEqual(order, [1, 2])

    def test_topk_ties(self):
        x = torch.ones(4, 4)
        self.assertEqual(merger.apply_mode(x*0, x, 1, "topk", 0.25).count_nonzero().item(), 4)

    def test_density(self):
        with patch.object(sys, "argv", ["merger", "merge", "--a", "a", "--b", "b", "--c", "c",
                                        "--dry-run", "--density", "0"]), patch.object(merger, "safe_print_setup"):
            with self.assertRaises(SystemExit) as exc:
                merger.main()
            self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
