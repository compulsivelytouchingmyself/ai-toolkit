import concurrent.futures
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from collections import OrderedDict
from types import SimpleNamespace

from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.config_modules import (
    DatasetConfig,
    DatasetRotationConfig,
    ModelConfig,
    SaveConfig,
    TrainConfig,
    preprocess_dataset_raw_config,
    validate_configs,
)
from toolkit.data_loader import get_dataloader_from_datasets, trigger_dataloader_setup_epoch
from toolkit.dataset_rotation import build_rotation_controller_and_sampler
from toolkit.ema import ExponentialMovingAverage
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer


class DummySD:
    def __init__(self):
        self.adapter = None
        self.use_raw_control_images = False
        self.encode_control_in_text_embeddings = False
        self.encode_first_frame_in_text_embeddings = False
        self.dopsd_self_ref = False
        self.text_embedding_uses_target_size = False
        self.te_padding_side = "right"
        self.use_caption_boxes = False
        self.load_rgba = False
        self.supports_video_control_images = False
        self.vae = None
        self.unet = None

    def get_bucket_divisibility(self):
        return 16

    def get_latent_space_version(self):
        return "test_v1"

    def get_text_embedding_space_version(self):
        return "test_te_v1"


def create_image_folder(root: str, prefix: str, specs):
    os.makedirs(root, exist_ok=True)
    paths = []
    for idx, (w, h) in enumerate(specs):
        img_path = os.path.join(root, f"{prefix}_{idx:02d}.png")
        Image.new("RGB", (w, h), color=((idx * 37) % 255, (idx * 73) % 255, 120)).save(img_path)
        with open(os.path.join(root, f"{prefix}_{idx:02d}.txt"), "w", encoding="utf-8") as f:
            f.write(f"{prefix} sample {idx}")
        paths.append(img_path)
    return paths


class TestDatasetRotation(unittest.TestCase):
    def test_preprocess_stamps_same_id_across_resolutions(self):
        raw = [
            {
                "folder_path": "/tmp/tony_dir",
                "resolution": [512, 768, 1024],
                "shard_size": 4,
                "rotation": {"enabled": True},
            },
            {
                "folder_path": "/tmp/jim_dir",
                "rotation_group": "jim_grp",
                "resolution": [512, 1024],
                "shard_size": 3,
                "rotation": {"enabled": True},
            },
        ]
        expanded = preprocess_dataset_raw_config(raw)
        self.assertEqual(len(expanded), 5)
        self.assertEqual(
            [e["rotation_dataset_id"] for e in expanded[:3]],
            ["dataset_0", "dataset_0", "dataset_0"],
        )
        self.assertEqual(
            [e["rotation_label"] for e in expanded[:3]],
            ["tony_dir", "tony_dir", "tony_dir"],
        )
        self.assertEqual([e["rotation_dataset_id"] for e in expanded[3:]], ["jim_grp", "jim_grp"])
        self.assertEqual([e["rotation_label"] for e in expanded[3:]], ["jim_grp", "jim_grp"])

    def test_validate_configs_guards_and_defaults(self):
        train_cfg = TrainConfig(pool_datasets=False)
        model_cfg = ModelConfig(name_or_path="dummy")
        save_cfg = SaveConfig()

        # Disabled by default -> legacy invalid-for-rotation configs still validate cleanly
        ds_default = DatasetConfig(folder_path="/tmp/a", buckets=False, is_reg=True)
        self.assertFalse(ds_default.rotation.enabled)
        validate_configs(TrainConfig(pool_datasets=True), model_cfg, save_cfg, [ds_default])

        # pool_datasets=True rejected when rotation enabled
        ds_rot = DatasetConfig(
            folder_path="/tmp/a",
            rotation_dataset_id="a",
            buckets=True,
            rotation={"enabled": True, "shard_size": 4},
        )
        with self.assertRaises(ValueError):
            validate_configs(TrainConfig(pool_datasets=True), model_cfg, save_cfg, [ds_rot])

        # buckets=False rejected
        with self.assertRaises(ValueError):
            validate_configs(
                train_cfg,
                model_cfg,
                save_cfg,
                [DatasetConfig(folder_path="/tmp/a", buckets=False, rotation={"enabled": True})],
            )

        # is_reg=True rejected
        with self.assertRaises(ValueError):
            validate_configs(
                train_cfg,
                model_cfg,
                save_cfg,
                [DatasetConfig(folder_path="/tmp/a", is_reg=True, buckets=True, rotation={"enabled": True})],
            )

        # shard_size + num_shards conflict rejected
        with self.assertRaises(ValueError):
            validate_configs(
                train_cfg,
                model_cfg,
                save_cfg,
                [
                    DatasetConfig(
                        folder_path="/tmp/a",
                        buckets=True,
                        shard_size=4,
                        num_shards=2,
                        rotation={"enabled": True},
                    )
                ],
            )

    def test_sharding_determinism_flips_and_padding_warning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tony_dir = os.path.join(tmpdir, "tony")
            specs = [(256, 128)] * 6 + [(128, 256)] * 6
            create_image_folder(tony_dir, "tony", specs)

            raw = [
                {
                    "folder_path": tony_dir,
                    "resolution": [256, 384],
                    "buckets": True,
                    "flip_x": True,
                    "num_repeats": 2,
                    "num_shards": 3,
                    "rotation": {"enabled": True, "shard_strategy": "bucket_stratified", "shard_seed": 7},
                }
            ]
            configs = [DatasetConfig(**x) for x in preprocess_dataset_raw_config(raw)]
            sd = DummySD()
            dl = get_dataloader_from_datasets(configs, batch_size=1, sd=sd)
            ds256, ds384 = dl.dataset.datasets

            self.assertGreaterEqual(len(ds256.buckets), 2)
            self.assertGreaterEqual(len(ds384.buckets), 2)
            self.assertEqual(ds256.num_rotation_shards, 3)
            self.assertEqual(ds384.num_rotation_shards, 3)

            def path_shard_map(ds):
                mapping = {}
                for pos in range(len(ds.file_list)):
                    rid = ds.file_list.get_rid(pos)
                    path = ds.file_list.path(rid)
                    sid = ds.pos_to_shard[pos]
                    if path in mapping:
                        self.assertEqual(mapping[path], sid, f"Copies/flips of {path} split across shards")
                    mapping[path] = sid
                return mapping

            map256 = path_shard_map(ds256)
            map384 = path_shard_map(ds384)
            self.assertEqual(map256, map384)

            pos_to_bucket = {
                pos: bucket_key
                for bucket_key, bucket in ds256.buckets.items()
                for pos in bucket.file_list_idx
            }

            # Each shard should receive balanced buckets (both landscape and portrait)
            for sid in range(3):
                start, end = ds256.shard_batch_ranges[sid]
                self.assertEqual(end - start, 16)  # 4 unique images * 2 flips * 2 repeats
                shard_buckets = {
                    pos_to_bucket[pos]
                    for batch_idx in range(start, end)
                    for pos in ds256.batch_indices[batch_idx]
                }
                self.assertGreaterEqual(len(shard_buckets), 2)

            # batch_size > 1 small shard tail-padding check
            raw_pad = [
                {
                    "folder_path": tony_dir,
                    "resolution": 256,
                    "buckets": True,
                    "num_shards": 3,
                    "rotation": {"enabled": True},
                }
            ]
            # 12 images -> 3 shards of 4 images (2 landscape, 2 portrait per shard) -> padded at batch_size=3
            import io
            from contextlib import redirect_stdout
            buf = io.StringIO()
            with redirect_stdout(buf):
                dl_pad = get_dataloader_from_datasets(raw_pad, batch_size=3, sd=sd)
            self.assertIn("padded incomplete bucket batches", buf.getvalue())
            ds_pad = dl_pad.dataset.datasets[0]
            self.assertEqual(ds_pad.num_rotation_shards, 3)
            for b in ds_pad.batch_indices:
                self.assertEqual(len(b), 3)

    def test_train_config_dataset_rotation_inheritance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d1 = os.path.join(tmpdir, "d1_default")
            d2 = os.path.join(tmpdir, "d2_override_num_shards")
            d3 = os.path.join(tmpdir, "d3_explicit_disable")
            d4 = os.path.join(tmpdir, "d4_reg")
            for d in (d1, d2, d3, d4):
                os.makedirs(d, exist_ok=True)

            config = OrderedDict(
                name="test_rot_inherit",
                device="cpu",
                training_folder=tmpdir,
                model=OrderedDict(name_or_path="dummy"),
                train=OrderedDict(
                    pool_datasets=False,
                    dataset_rotation=OrderedDict(
                        enabled=True,
                        shard_size=4,
                        trigger_mode="manual",
                    ),
                ),
                datasets=[
                    OrderedDict(folder_path=d1, buckets=True),
                    OrderedDict(folder_path=d2, buckets=True, num_shards=3),
                    OrderedDict(folder_path=d3, buckets=True, rotation=OrderedDict(enabled=False)),
                    OrderedDict(folder_path=d4, buckets=True, is_reg=True),
                ],
            )
            job = SimpleNamespace(
                name="test_rot_inherit",
                meta=OrderedDict(),
                raw_config=dict(config),
                training_folder=tmpdir,
                log_dir=None,
                training_seed=42,
            )

            proc = BaseSDTrainProcess(0, job, config)
            self.assertEqual(len(proc.datasets), 3)
            self.assertEqual(len(proc.datasets_reg), 1)

            cfg_default, cfg_num_shards, cfg_disabled = proc.datasets
            cfg_reg = proc.datasets_reg[0]

            # 1. Inherits train.dataset_rotation defaults cleanly
            self.assertTrue(cfg_default.rotation.enabled)
            self.assertEqual(cfg_default.rotation.shard_size, 4)
            self.assertIsNone(cfg_default.rotation.num_shards)

            # 2. Inherits train.dataset_rotation while respecting dataset num_shards override
            self.assertTrue(cfg_num_shards.rotation.enabled)
            self.assertEqual(cfg_num_shards.rotation.num_shards, 3)
            self.assertIsNone(cfg_num_shards.rotation.shard_size)

            # 3. Respects explicit rotation={enabled: False} opt-out
            self.assertFalse(cfg_disabled.rotation.enabled)

            # 4. Never inherits rotation onto is_reg=True datasets
            self.assertFalse(cfg_reg.rotation.enabled)

    def test_persistent_workers_independent_rotation_and_stale_drop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tony_dir = os.path.join(tmpdir, "tony")
            jim_dir = os.path.join(tmpdir, "jim")
            create_image_folder(tony_dir, "tony", [(128, 96)] * 4 + [(96, 128)] * 4)
            create_image_folder(jim_dir, "jim", [(128, 96)] * 4 + [(96, 128)] * 4)

            raw = [
                {
                    "folder_path": tony_dir,
                    "rotation_group": "tony",
                    "resolution": 64,
                    "buckets": True,
                    "shard_size": 4,
                    "num_workers": 2,
                    "prefetch_factor": 2,
                    "rotation": {"enabled": True},
                },
                {
                    "folder_path": jim_dir,
                    "rotation_group": "jim",
                    "resolution": 64,
                    "buckets": True,
                    "shard_size": 4,
                    "num_workers": 2,
                    "prefetch_factor": 2,
                    "rotation": {"enabled": True},
                },
            ]

            sd = DummySD()
            dl: DataLoader = get_dataloader_from_datasets(raw, batch_size=1, sd=sd, pool_datasets=False)
            self.assertTrue(dl.persistent_workers)
            controller = dl.rotation_controller
            ds_tony, ds_jim = dl.dataset.datasets

            orig_tony_batches = [list(b) for b in ds_tony.batch_indices]
            orig_cum_sizes = list(dl.dataset.cumulative_sizes)

            it = iter(dl)
            try:
                # Pull initial 4 batches -> both datasets must be on shard 0
                for _ in range(4):
                    b = next(it)
                    self.assertEqual(b.shard_id, 0)

                # Rotate ONLY tony (0 -> 1); jim stays on shard 0
                events = controller.rotate("tony", step=4, reason="test_tony")
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["dataset_id"], "tony")
                self.assertEqual(controller.states["tony"].active_shard, 1)
                self.assertEqual(controller.states["jim"].active_shard, 0)

                # Pull next non-stale batches across persistent workers
                seen_tony_shards = set()
                seen_jim_shards = set()
                stale_dropped = 0
                collected = 0
                while collected < 6:
                    try:
                        b = next(it)
                    except StopIteration:
                        it = iter(dl)
                        trigger_dataloader_setup_epoch(dl)
                        b = next(it)
                    if controller.should_drop_stale_batch(b):
                        stale_dropped += 1
                        b.cleanup()
                        continue
                    if b.rotation_dataset_id == "tony":
                        seen_tony_shards.add(b.shard_id)
                    elif b.rotation_dataset_id == "jim":
                        seen_jim_shards.add(b.shard_id)
                    b.cleanup()
                    collected += 1

                self.assertLessEqual(stale_dropped, 4)
                self.assertEqual(seen_tony_shards, {1})
                self.assertEqual(seen_jim_shards, {0})
                self.assertEqual(ds_tony.batch_indices, orig_tony_batches)
                self.assertEqual(dl.dataset.cumulative_sizes, orig_cum_sizes)

                # Now rotate ONLY jim (0 -> 1); tony stays on shard 1
                controller.rotate("jim", step=10, reason="test_jim")
                self.assertEqual(controller.states["tony"].active_shard, 1)
                self.assertEqual(controller.states["jim"].active_shard, 1)

                # Exhaust remainder of epoch and run a full new epoch -> both stay on shard 1
                for b in it:
                    if not controller.should_drop_stale_batch(b):
                        if b.rotation_dataset_id == "tony":
                            self.assertEqual(b.shard_id, 1)
                    b.cleanup()

                trigger_dataloader_setup_epoch(dl)
                it2 = iter(dl)
                epoch2_counts = {"tony": 0, "jim": 0}
                for b in it2:
                    self.assertFalse(controller.should_drop_stale_batch(b))
                    self.assertEqual(b.shard_id, 1)
                    epoch2_counts[b.rotation_dataset_id] += 1
                    b.cleanup()
                self.assertEqual(epoch2_counts, {"tony": 4, "jim": 4})

                # Adjust sampling_weight dynamically without recreating DataLoader/workers
                controller.set_sampling_weight("tony", 3.0)
                trigger_dataloader_setup_epoch(dl)
                it3 = iter(dl)
                epoch3_counts = {"tony": 0, "jim": 0}
                for b in it3:
                    epoch3_counts[b.rotation_dataset_id] += 1
                    b.cleanup()
                self.assertEqual(epoch3_counts, {"tony": 12, "jim": 4})
            finally:
                del it
                if "it2" in locals():
                    del it2
                if "it3" in locals():
                    del it3
                del dl

    def test_data_plane_invariance_cli_trigger_and_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tony_dir = os.path.join(tmpdir, "tony")
            jim_dir = os.path.join(tmpdir, "jim")
            save_root = os.path.join(tmpdir, "output")
            os.makedirs(save_root, exist_ok=True)
            create_image_folder(tony_dir, "tony", [(64, 64)] * 6)
            create_image_folder(jim_dir, "jim", [(64, 64)] * 6)

            raw = [
                {
                    "folder_path": tony_dir,
                    "rotation_group": "tony",
                    "resolution": 64,
                    "buckets": True,
                    "num_shards": 3,
                    "num_workers": 0,
                    "rotation": {"enabled": True},
                },
                {
                    "folder_path": jim_dir,
                    "rotation_group": "jim",
                    "resolution": 64,
                    "buckets": True,
                    "num_shards": 3,
                    "num_workers": 0,
                    "rotation": {"enabled": True},
                },
            ]
            dl = get_dataloader_from_datasets(raw, batch_size=1, sd=DummySD())
            controller = dl.rotation_controller

            model = torch.nn.Linear(4, 4)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
            ema = ExponentialMovingAverage(model.parameters(), decay=0.99)

            # Take 2 synthetic steps so optimizer momentum & EMA shadow differ from init
            for _ in range(2):
                opt.zero_grad()
                loss = model(torch.ones(2, 4)).pow(2).mean()
                loss.backward()
                opt.step()
                sched.step()
                ema.update()

            before_weight = model.weight.detach().clone()
            before_weight_ptr = model.weight.data_ptr()
            before_opt_id = id(opt)
            before_ema_shadow = [p.detach().clone() for p in ema.shadow_params]
            before_lr = sched.get_last_lr()

            # Build lightweight BaseSDTrainProcess harness without touching __init__ heavy job machinery
            proc = BaseSDTrainProcess.__new__(BaseSDTrainProcess)
            proc.accelerator = SimpleNamespace(is_main_process=True)
            proc.step_num = 2
            proc.epoch_num = 0
            proc.start_step = 0
            proc.save_root = save_root
            proc.is_grad_accumulation_step = False
            proc.dataset_rotation_controller = controller
            proc._pending_rotation_state = None
            proc._rotation_ui_dirty = False
            proc.network_config = None
            proc.train_config = TrainConfig()

            # CLI trigger file rotates ONLY tony
            cmd_file = os.path.join(save_root, "rotate_dataset.cmd")
            with open(cmd_file, "w", encoding="utf-8") as f:
                f.write("tony\n")
            proc.end_step_hook()

            self.assertFalse(os.path.exists(cmd_file))
            self.assertEqual(controller.states["tony"].active_shard, 1)
            self.assertEqual(controller.states["jim"].active_shard, 0)
            self.assertTrue(proc._rotation_ui_dirty)

            # Verify strict data-plane invariance
            self.assertEqual(id(opt), before_opt_id)
            self.assertEqual(model.weight.data_ptr(), before_weight_ptr)
            self.assertTrue(torch.equal(model.weight, before_weight))
            for a, b in zip(ema.shadow_params, before_ema_shadow):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(sched.get_last_lr(), before_lr)
            self.assertEqual(proc.step_num, 2)

            # Checkpoint save metadata & resume into fresh controller
            training_info = proc.get_training_info()
            self.assertIn("dataset_rotation", training_info)
            ckpt_dir = os.path.join(save_root, "ckpt")
            os.makedirs(ckpt_dir, exist_ok=True)
            with open(os.path.join(ckpt_dir, "aitk_meta.yaml"), "w", encoding="utf-8") as f:
                yaml.dump({"training_info": dict(training_info)}, f)

            dl2 = get_dataloader_from_datasets(raw, batch_size=1, sd=DummySD())
            proc2 = BaseSDTrainProcess.__new__(BaseSDTrainProcess)
            proc2.accelerator = SimpleNamespace(is_main_process=True)
            proc2.step_num = 0
            proc2.epoch_num = 0
            proc2.start_step = 0
            proc2.network_config = None
            proc2.train_config = TrainConfig()
            proc2.dataset_rotation_controller = None
            proc2._pending_rotation_state = None
            proc2._rotation_ui_dirty = False

            proc2.load_training_state_from_metadata(ckpt_dir)
            self.assertEqual(proc2.step_num, 2)
            self.assertIsNotNone(proc2._pending_rotation_state)

            proc2.dataset_rotation_controller = dl2.rotation_controller
            proc2.dataset_rotation_controller.load_state_dict(proc2._pending_rotation_state)
            self.assertEqual(proc2.dataset_rotation_controller.states["tony"].active_shard, 1)
            self.assertEqual(proc2.dataset_rotation_controller.states["jim"].active_shard, 0)

    def test_diffusion_trainer_sqlite_rotate_command_and_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tony_dir = os.path.join(tmpdir, "tony")
            jim_dir = os.path.join(tmpdir, "jim")
            create_image_folder(tony_dir, "tony", [(64, 64)] * 4)
            create_image_folder(jim_dir, "jim", [(64, 64)] * 4)

            raw = [
                {"folder_path": tony_dir, "rotation_group": "tony", "resolution": 64, "buckets": True, "shard_size": 2, "num_workers": 0, "rotation": {"enabled": True}},
                {"folder_path": jim_dir, "rotation_group": "jim", "resolution": 64, "buckets": True, "shard_size": 2, "num_workers": 0, "rotation": {"enabled": True}},
            ]
            dl = get_dataloader_from_datasets(raw, batch_size=1, sd=DummySD())
            controller = dl.rotation_controller

            db_path = os.path.join(tmpdir, "aitk.db")
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE Job (
                        id TEXT PRIMARY KEY,
                        stop INTEGER DEFAULT 0,
                        return_to_queue INTEGER DEFAULT 0,
                        save_now INTEGER DEFAULT 0,
                        sample_now INTEGER DEFAULT 0,
                        rotate_dataset_now TEXT DEFAULT '',
                        rotation_state TEXT DEFAULT ''
                    )
                    """
                )
                conn.execute(
                    "INSERT INTO Job (id, rotate_dataset_now) VALUES (?, ?)",
                    ("job-1", "tony"),
                )
                conn.commit()

            trainer = DiffusionTrainer.__new__(DiffusionTrainer)
            trainer.sqlite_db_path = db_path
            trainer.job_id = "job-1"
            trainer.is_ui_trainer = True
            trainer.accelerator = SimpleNamespace(is_main_process=True)
            trainer.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            trainer._async_tasks = []
            trainer.progress_bar = None
            trainer.step_num = 10
            trainer.save_root = tmpdir
            trainer.dataset_rotation_controller = controller
            trainer._rotation_ui_dirty = False
            trainer._job_columns_cache = None

            try:
                # Deferred while accumulating gradients
                trainer.is_grad_accumulation_step = True
                trainer.maybe_rotate_dataset()
                self.assertEqual(controller.states["tony"].active_shard, 0)

                # Executed right after optimizer step
                trainer.is_grad_accumulation_step = False
                trainer.maybe_rotate_dataset()
                self.assertEqual(controller.states["tony"].active_shard, 1)
                self.assertEqual(controller.states["jim"].active_shard, 0)

                with sqlite3.connect(db_path) as conn:
                    req, state_json = conn.execute(
                        "SELECT rotate_dataset_now, rotation_state FROM Job WHERE id = ?",
                        ("job-1",),
                    ).fetchone()
                self.assertEqual(req, "")
                parsed = json.loads(state_json)
                self.assertEqual(parsed["tony"]["active_shard"], 1)
                self.assertEqual(parsed["jim"]["active_shard"], 0)
            finally:
                trainer.thread_pool.shutdown(wait=True)

            # Legacy DB without new columns must no-op without throwing
            legacy_db = os.path.join(tmpdir, "legacy.db")
            with sqlite3.connect(legacy_db) as conn:
                conn.execute("CREATE TABLE Job (id TEXT PRIMARY KEY, save_now INTEGER DEFAULT 0)")
                conn.execute("INSERT INTO Job (id) VALUES (?)", ("job-legacy",))
                conn.commit()

            legacy_trainer = DiffusionTrainer.__new__(DiffusionTrainer)
            legacy_trainer.sqlite_db_path = legacy_db
            legacy_trainer.job_id = "job-legacy"
            legacy_trainer.is_ui_trainer = True
            legacy_trainer.accelerator = SimpleNamespace(is_main_process=True)
            legacy_trainer.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            legacy_trainer._async_tasks = []
            legacy_trainer.progress_bar = None
            legacy_trainer.is_grad_accumulation_step = False
            legacy_trainer.dataset_rotation_controller = controller
            legacy_trainer._rotation_ui_dirty = True
            legacy_trainer._job_columns_cache = None
            try:
                legacy_trainer.publish_rotation_state()
                legacy_trainer.maybe_rotate_dataset()
            finally:
                legacy_trainer.thread_pool.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
