"""Exercise published launchers without downloading weights or allocating GPUs."""
import argparse
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class DemoLaunchers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="uni em demo ")
        self.addCleanup(self.tmp.cleanup)
        self.cwd = Path(self.tmp.name)
        self.log = self.cwd / "calls.jsonl"
        self.python = self.cwd / "record python"
        self.python.write_text("#!" + sys.executable + "\n" + '''
import json, os, sys
args = sys.argv[1:]
if args[:1] == ['-c'] and 'torch.cuda.device_count()' in args[1]:
    print(4)
    sys.exit(0)
if args == ['-']:
    os.execv(sys.executable, [sys.executable, '-'])
record = {'args': args, 'cwd': os.getcwd(), 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES')}
fd = os.open(os.environ['CALL_LOG'], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
os.write(fd, (json.dumps(record) + '\\n').encode())
os.close(fd)
if '--shard-id' in args and args[args.index('--shard-id') + 1] == os.environ.get('FAIL_SHARD'):
    sys.exit(7)
''')
        self.python.chmod(0o755)
        self.env = dict(os.environ)
        for key in ["CONDA_ENV", "CONDA_SH", "NUM_GPUS", "CUDA_VISIBLE_DEVICES", "MODEL_PATH",
                    "MODEL_NAME", "VAE_PATH", "LORA_DIR", "WEIGHTS_DIR", "META_DIR", "TRAIN_META_DIR",
                    "INPUT_DIR", "OUTPUT_DIR", "CONTROLNET_PATH", "CONTROLNET_NAME", "DATA_DIR",
                    "CELLPOSE_CONFIG", "CELLPOSE_CHECKPOINT", "PROMPT_FIELD", "SEED", "SHARD",
                    "NUM_SHARDS", "PLAN_DIR", "PLAN_PATH", "LOG_DIR", "LOG_FILE", "PROJECT_DIR"]:
            self.env.pop(key, None)
        self.env.update(PYTHON_BIN=str(self.python), CALL_LOG=str(self.log),
                        PYTHONDONTWRITEBYTECODE="1")
        (self.cwd / "input data").mkdir()
        (self.cwd / "input data/meta.jsonl").write_text(
            json.dumps({"file_name": "particles/a.png", "text": "SEM particles"}) + "\n")

    def run_script(self, relative, expected=0, **env):
        proc = subprocess.run(["bash", str(ROOT / relative)], cwd=self.cwd,
                              env=dict(self.env, **env), text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20)
        if expected == 0:
            self.assertEqual(proc.returncode, 0, proc.stdout)
        else:
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
        return proc

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def value(self, call, flag):
        return call["args"][call["args"].index(flag) + 1]

    def validate_cli(self, call):
        idx = next(i for i, arg in enumerate(call["args"]) if arg.endswith(".py"))
        source = Path(call["args"][idx])
        tree = ast.parse(source.read_text())
        parser = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
        namespace = {"argparse": argparse, "_COMPONENT_ROOT": ROOT / "controlnet"}
        exec(compile(ast.Module(body=[parser], type_ignores=[]), str(source), "exec"), namespace)
        with patch.object(sys, "argv", [str(source)] + call["args"][idx+1:]):
            return namespace["parse_args"]()

    def test_flowmap_forwards_paths_from_callers_directory(self):
        self.run_script("controlnet/pipeline/2_generate_flowmap.sh",
                        META_DIR="input data/meta.jsonl", MODEL_NAME="weights/base model",
                        VAE_PATH="weights/vae model", LORA_DIR="weights/flow lora")
        call, = self.calls()
        self.assertEqual(call["cwd"], str(self.cwd))
        self.assertEqual(self.value(call, "--num_processes"), "1")
        self.assertNotIn("--multi_gpu", call["args"])
        args = self.validate_cli(call)
        self.assertEqual(args.pretrained_model_name_or_path, "weights/base model")
        self.assertEqual(args.pretrained_vae_model_name_or_path, "weights/vae model")
        self.assertEqual(args.subset_metadata_root, "input data/meta.jsonl")
        self.assertEqual(args.train_metadata_root, args.subset_metadata_root)
        self.assertEqual(args.prompt_format, "text")

    def test_conditioned_generation_uses_one_downloaded_checkpoint(self):
        self.run_script("controlnet/pipeline/4_json_to_img_contolnet_0.sh",
                        META_DIR="input data/meta.jsonl", INPUT_DIR="input data")
        call, = self.calls()
        args = self.validate_cli(call)
        self.assertEqual(Path(args.controlnet_path) / args.controlnet_name,
                         ROOT / "controlnet/weights/sdxl-controlnet-sem/controlnet")
        self.assertEqual(args.pretrained_vae_model_name_or_path, str(ROOT / "controlnet/weights/sdxl-vae"))
        self.assertEqual(args.input_path, "input data")
        self.assertEqual(call["cwd"], str(self.cwd))

    def prepare_segmentation(self):
        (self.cwd / "weights/seg checkpoint").mkdir(parents=True)
        (self.cwd / "weights/seg checkpoint/config.yaml").write_text("{}\n")
        return dict(INPUT_DIR="input data", CELLPOSE_CHECKPOINT="weights/seg checkpoint",
                    CELLPOSE_CONFIG="weights/seg checkpoint/config.yaml",
                    CUDA_VISIBLE_DEVICES="3,7", NUM_GPUS="2")

    def test_segmentation_preserves_relative_paths_and_selected_gpus(self):
        self.run_script("controlnet/pipeline/3_flowmap_to_json_distributed.sh", **self.prepare_segmentation())
        calls = self.calls()
        self.assertEqual({c["gpu"] for c in calls}, {"3", "7"})
        for call in calls:
            self.assertEqual(call["cwd"], str(self.cwd))
            args = self.validate_cli(call)
            self.assertEqual(args.config, "weights/seg checkpoint/config.yaml")
            self.assertEqual(args.num_shards, 2)

    def test_segmentation_propagates_worker_failure(self):
        self.run_script("controlnet/pipeline/3_flowmap_to_json_distributed.sh",
                        expected=1, FAIL_SHARD="1", **self.prepare_segmentation())
        self.assertEqual(len(self.calls()), 2)

    def test_missing_input_fails_before_launch(self):
        self.run_script("controlnet/pipeline/2_generate_flowmap.sh", expected=1,
                        META_DIR="missing.jsonl")
        self.assertEqual(self.calls(), [])

    def test_training_preserves_overrides_for_post_training_sample(self):
        self.run_script("controlnet/scripts/train_260314_detailed_v3_round2.sh",
                        META_DIR="input data/meta.jsonl", DATA_DIR="input data",
                        MODEL_NAME="custom base", VAE_PATH="custom vae", LORA_DIR="custom lora",
                        OUTPUT_DIR="training output/my checkpoint")
        train, sample = self.calls()
        self.assertIn("--multi_gpu", train["args"])
        self.assertEqual(self.value(train, "--num_processes"), "4")
        self.assertEqual(self.value(train, "--pretrained_model_name_or_path"), "custom base")
        args = self.validate_cli(sample)
        self.assertEqual(Path(args.controlnet_path) / args.controlnet_name,
                         Path("training output/my checkpoint"))
        self.assertEqual(args.checkpoints, ["latest"])
        self.assertEqual(args.pretrained_vae_model_name_or_path, "custom vae")

    def tide_options(self):
        for part in ["base", "tide", "lora", "mini"]:
            (self.cwd / "weights" / part).mkdir(parents=True, exist_ok=True)
        (self.cwd / "input data/prompts.jsonl").write_text(json.dumps({
            "file_name": "particles/a.png", "structural_prompt_gpt": "structure prompt",
            "tag_prompt_gpt": "tag prompt"}) + "\n")
        return dict(JSONL_PATH="input data/prompts.jsonl", DATA_ROOT="input data",
                    MODEL_PATH="weights/base", TIDE_CHECKPOINT="weights/tide",
                    PRETRAINED_LORA_PATH="weights/lora", MINI_TRANSFORMER_PATH="weights/mini",
                    OUTPUT_DIR="tide results", LOW_VRAM="false", SEED="42")

    def test_tide_active_environment_relative_paths_and_prompt_selection(self):
        self.run_script("Z-Image-tide/scripts/sample/sample_uni_post_zimage.sh",
                        PROMPT_FIELD="tag_prompt_gpt", **self.tide_options())
        call, = self.calls()
        self.assertEqual(call["cwd"], str(self.cwd))
        self.assertEqual(self.value(call, "--model_path"), "weights/base")
        self.assertEqual(self.value(call, "--num_processes"), "1")
        self.assertEqual(self.value(call, "--seed"), "42")
        plan = json.loads((self.cwd / "tide results/_plans/sampling_plan.json").read_text())
        self.assertEqual(plan["total"], 1)
        self.assertEqual(plan["samples"][0]["text"], "tag prompt")
        self.assertEqual(plan["samples"][0]["output_relpath"], "particles/a_tag_gpt.png")

    def test_tide_defaults_to_text_with_the_bundled_shared_demo(self):
        options = self.tide_options()
        options["JSONL_PATH"] = str(ROOT / "examples/demo.jsonl")
        self.run_script("Z-Image-tide/scripts/sample/sample_uni_post_zimage.sh", **options)
        plan = json.loads((self.cwd / "tide results/_plans/sampling_plan.json").read_text())
        expected = [json.loads(line) for line in (ROOT / "examples/demo.jsonl").read_text().splitlines()]
        self.assertEqual(plan["total"], 4)
        self.assertEqual([s["text"] for s in plan["samples"]], [r["text"] for r in expected])
        self.assertEqual([s["file_name"] for s in plan["samples"]], [r["file_name"] for r in expected])
        self.assertTrue(all(s["variable_field"] == "text" for s in plan["samples"]))

    def test_tide_all_fields_and_explicit_multiple_gpus(self):
        self.run_script("Z-Image-tide/scripts/sample/sample_uni_post_zimage.sh",
                        PROMPT_FIELD="all", NUM_GPUS="2", **self.tide_options())
        call, = self.calls()
        self.assertIn("--multi_gpu", call["args"])
        self.assertEqual(self.value(call, "--num_processes"), "2")
        plan = json.loads((self.cwd / "tide results/_plans/sampling_plan.json").read_text())
        self.assertEqual(plan["total"], 2)

    def test_tide_missing_weights_fail_before_launch(self):
        options = self.tide_options()
        options["MINI_TRANSFORMER_PATH"] = "missing mini"
        self.run_script("Z-Image-tide/scripts/sample/sample_uni_post_zimage.sh", expected=1, **options)
        self.assertEqual(self.calls(), [])

    def test_metadata_paths_preserve_categories_without_internal_folder_names(self):
        helpers = runpy.run_path(str(ROOT / "controlnet/pipeline/paths.py"))
        relative = helpers["relative_image_path"]
        self.assertEqual(relative(str(self.cwd / "input data/particles/nested/a.jpg"),
                                  str(self.cwd / "input data")), "particles/nested/a.jpg")
        self.assertEqual(helpers["image_category"]("particles/nested/a.jpg"), "particles")
        self.assertEqual(helpers["image_category"]("a.jpg"), "")
        for value in ["../outside/a.png", "/outside/a.png"]:
            with self.assertRaises(ValueError):
                relative(value, str(self.cwd))

    def test_segmentation_keeps_same_named_images_in_separate_output_folders(self):
        source = ROOT / "cellpose-dino/scripts/infer.py"
        funcs = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)
                 and n.name in ["collect_images", "main"]]
        images = self.cwd / "images"
        for folder in ["first", "second"]:
            (images / folder).mkdir(parents=True)
            (images / folder / "same.png").touch()
        written = []
        class Mask:
            def max(self): return 1
        class Predictor:
            def predict(self, path):
                return {"instance_mask": Mask(), "strategy": "test", "orig_size": (10, 10)}
        namespace = dict(Path=Path, parse_args=lambda: argparse.Namespace(
            config="config", checkpoint="checkpoint", device="cuda", input=str(images),
            output=str(self.cwd / "masks")), load_yaml_config=lambda _: {},
            build_predictor_from_config=lambda *a, **k: Predictor(),
            save_mask=lambda mask, path: written.append(path))
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(source), "exec"), namespace)
        with contextlib.redirect_stdout(io.StringIO()): namespace["main"]()
        self.assertEqual(set(written), {self.cwd / "masks/first/same_mask.png",
                                       self.cwd / "masks/second/same_mask.png"})


if __name__ == "__main__":
    unittest.main()
