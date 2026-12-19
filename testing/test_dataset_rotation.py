import concurrent.futures
from contextlib import closing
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

import math
import random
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
from toolkit.dataset_rotation import (
    DatasetRotationController,
    DatasetRotationState,
    TimestepBinNormalizer,
    build_rotation_controller_and_sampler,
    extract_per_sample_loss_records,
)
from toolkit.ema import ExponentialMovingAverage
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer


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

    def test_balanced_character_batches_exact_groups_and_reserve(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            amber_dir = os.path.join(tmpdir, "amber")
            loren_dir = os.path.join(tmpdir, "loren")
            create_image_folder(amber_dir, "amber", [(64, 64)] * 26)
            create_image_folder(loren_dir, "loren", [(64, 64)] * 50)

            raw = [
                {
                    "folder_path": amber_dir,
                    "rotation_group": "amber",
                    "resolution": 64,
                    "buckets": True,
                    "num_workers": 0,
                    "rotation": {"enabled": True, "trigger_mode": "manual"},
                },
                {
                    "folder_path": loren_dir,
                    "rotation_group": "loren",
                    "resolution": 64,
                    "buckets": True,
                    "num_workers": 0,
                    "rotation": {"enabled": True, "trigger_mode": "manual"},
                },
            ]

            import io
            from contextlib import redirect_stdout
            output = io.StringIO()
            with redirect_stdout(output):
                dl = get_dataloader_from_datasets(
                    raw,
                    batch_size=99,  # ignored: one local item per logical character
                    sd=DummySD(),
                    pool_datasets=False,
                    balanced_concept_batches=True,
                    concept_group_size=24,
                )

            self.assertEqual(dl.effective_batch_size, 2)
            self.assertEqual(len(dl.rotation_sampler), 24)
            self.assertEqual(dl.rotation_controller.states["amber"].num_shards, 1)
            self.assertEqual(dl.rotation_controller.states["loren"].num_shards, 2)
            self.assertIn("sizes differ substantially", output.getvalue())
            self.assertIn("active=24, reserve=2", output.getvalue())
            self.assertIn("active=24, reserve=26", output.getvalue())

            ds_amber, ds_loren = dl.dataset.datasets
            self.assertEqual(ds_amber.batch_size, 1)
            self.assertEqual(ds_loren.batch_size, 1)
            self.assertEqual(ds_amber.rotation_active_unique, 24)
            self.assertEqual(ds_amber.rotation_buffer_unique, 2)
            # Loren keeps both complete groups available to its independent rotation.
            self.assertEqual(ds_loren.rotation_active_unique, 48)
            self.assertEqual(ds_loren.rotation_buffer_unique, 2)

            batch = next(iter(dl))
            try:
                self.assertEqual(len(batch.file_items), 2)
                self.assertEqual(set(batch.rotation_dataset_ids), {"amber", "loren"})
                self.assertEqual(tuple(batch.tensor.shape), (2, 3, 64, 64))
            finally:
                batch.cleanup()

            small_a = os.path.join(tmpdir, "small_a")
            small_b = os.path.join(tmpdir, "small_b")
            create_image_folder(small_a, "small_a", [(64, 64)] * 3)
            create_image_folder(small_b, "small_b", [(64, 64)] * 3)
            undersized = [
                {
                    "folder_path": small_a,
                    "rotation_group": "small_a",
                    "resolution": 64,
                    "buckets": True,
                    "num_workers": 0,
                    "rotation": {"enabled": True},
                },
                {
                    "folder_path": small_b,
                    "rotation_group": "small_b",
                    "resolution": 64,
                    "buckets": True,
                    "num_workers": 0,
                    "rotation": {"enabled": True},
                },
            ]
            with self.assertRaisesRegex(ValueError, "at least 4 unique source objects"):
                get_dataloader_from_datasets(
                    undersized,
                    batch_size=2,
                    sd=DummySD(),
                    balanced_concept_batches=True,
                    concept_group_size=4,
                )

    def test_round_robin_character_batches_advance_one_concept_per_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw = []
            for concept in ("amber", "loren", "jessica", "raven"):
                source_id = f"{concept}_source"
                source_dir = os.path.join(tmpdir, source_id)
                create_image_folder(source_dir, source_id, [(64, 64)] * 4)
                raw.append({
                    "folder_path": source_dir,
                    "rotation_group": source_id,
                    "concept_group_id": concept,
                    "resolution": 64,
                    "buckets": True,
                    "num_workers": 0,
                    "rotation": {"enabled": True, "trigger_mode": "manual"},
                })

            dl = get_dataloader_from_datasets(
                raw,
                batch_size=99,
                sd=DummySD(),
                pool_datasets=False,
                balanced_concept_batches=True,
                concept_group_size=4,
                concept_batch_mode="round_robin",
                concept_batches_per_step=1,
            )

            self.assertEqual(dl.effective_batch_size, 1)
            iterator = iter(dl)
            observed = []
            for _ in range(8):
                batch = next(iterator)
                try:
                    self.assertEqual(len(batch.file_items), 1)
                    observed.append(batch.rotation_dataset_ids[0])
                finally:
                    batch.cleanup()
            self.assertEqual(
                observed,
                [
                    "amber_source", "loren_source", "jessica_source", "raven_source",
                    "amber_source", "loren_source", "jessica_source", "raven_source",
                ],
            )

            accumulated = get_dataloader_from_datasets(
                raw,
                batch_size=99,
                sd=DummySD(),
                pool_datasets=False,
                balanced_concept_batches=True,
                concept_group_size=4,
                concept_batch_mode="round_robin",
                concept_batches_per_step=2,
            )
            iterator = iter(accumulated)
            repeated = []
            for _ in range(8):
                batch = next(iterator)
                try:
                    repeated.append(batch.rotation_dataset_ids[0])
                finally:
                    batch.cleanup()
            self.assertEqual(
                repeated,
                [
                    "amber_source", "amber_source", "loren_source", "loren_source",
                    "jessica_source", "jessica_source", "raven_source", "raven_source",
                ],
            )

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

    def test_inverse_dop_auto_enables_balanced_rotation_and_character_batch_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            amber_dirs = [os.path.join(tmpdir, f"amber_{idx}") for idx in range(3)]
            loren_dirs = [os.path.join(tmpdir, f"loren_{idx}") for idx in range(3)]
            for dataset_dir in amber_dirs + loren_dirs:
                os.makedirs(dataset_dir)
            config = OrderedDict(
                name="test_balanced_inverse_dop",
                device="cpu",
                training_folder=tmpdir,
                model=OrderedDict(name_or_path="dummy"),
                train=OrderedDict(
                    pool_datasets=False,
                    batch_size=1,
                    inverse_dop=True,
                    inverse_dop_teacher_source="base",
                    inverse_dop_balanced_batches=True,
                    inverse_dop_group_size=24,
                ),
                datasets=(
                    [OrderedDict(folder_path=path, buckets=True, trigger_word="amber") for path in amber_dirs]
                    + [OrderedDict(folder_path=path, buckets=True, trigger_word="loren") for path in loren_dirs]
                ),
            )
            job = SimpleNamespace(
                name="test_balanced_inverse_dop",
                meta=OrderedDict(),
                raw_config=dict(config),
                training_folder=tmpdir,
                log_dir=None,
                training_seed=42,
            )

            proc = BaseSDTrainProcess(0, job, config)
            self.assertEqual(proc.train_config.batch_size, 2)
            self.assertEqual(
                [ds.rotation_dataset_id for ds in proc.datasets],
                [f"dataset_{idx}" for idx in range(6)],
            )
            self.assertEqual(
                [ds.concept_group_id for ds in proc.datasets],
                ["amber", "amber", "amber", "loren", "loren", "loren"],
            )
            self.assertTrue(all(ds.rotation.enabled for ds in proc.datasets))

            round_robin_config = OrderedDict(config)
            round_robin_config["train"] = OrderedDict(config["train"])
            round_robin_config["train"]["inverse_dop_batch_mode"] = "round_robin"
            round_robin_job = SimpleNamespace(
                name="test_round_robin_inverse_dop",
                meta=OrderedDict(),
                raw_config=dict(round_robin_config),
                training_folder=tmpdir,
                log_dir=None,
                training_seed=42,
            )
            round_robin_proc = BaseSDTrainProcess(0, round_robin_job, round_robin_config)
            self.assertEqual(round_robin_proc.train_config.batch_size, 1)
            self.assertEqual(round_robin_proc.train_config.inverse_dop_batch_mode, "round_robin")

            six_token_config = OrderedDict(config)
            six_token_config["datasets"] = [
                OrderedDict(folder_path=path, buckets=True, trigger_word=f"subject_{idx}")
                for idx, path in enumerate(amber_dirs + loren_dirs)
            ]
            six_token_job = SimpleNamespace(
                name="test_six_subject_inverse_dop",
                meta=OrderedDict(),
                raw_config=dict(six_token_config),
                training_folder=tmpdir,
                log_dir=None,
                training_seed=42,
            )
            six_token_proc = BaseSDTrainProcess(0, six_token_job, six_token_config)
            self.assertEqual(six_token_proc.train_config.batch_size, 6)
            self.assertEqual(
                [ds.concept_group_id for ds in six_token_proc.datasets],
                [f"subject_{idx}" for idx in range(6)],
            )

    def test_matching_tokens_keep_physical_sources_independently_rotatable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw = []
            for subject in ("amber", "loren"):
                for source_idx in range(3):
                    source_id = f"{subject}_{source_idx}"
                    source_dir = os.path.join(tmpdir, source_id)
                    create_image_folder(source_dir, source_id, [(64, 64)] * 4)
                    raw.append({
                        "folder_path": source_dir,
                        "rotation_group": source_id,
                        "rotation_label": source_id,
                        "concept_group_id": subject,
                        "resolution": 64,
                        "buckets": True,
                        "num_workers": 0,
                        "rotation": {"enabled": True, "trigger_mode": "manual"},
                    })

            dl = get_dataloader_from_datasets(
                raw,
                batch_size=6,
                sd=DummySD(),
                balanced_concept_batches=True,
                concept_group_size=4,
            )
            controller = dl.rotation_controller
            self.assertEqual(dl.effective_batch_size, 2)
            self.assertEqual(set(controller.states), {"amber", "loren"})
            self.assertEqual(controller.states["amber"].num_shards, 3)
            self.assertEqual(controller.states["loren"].num_shards, 3)
            self.assertEqual(controller.states["amber"].active_source()[0], "amber_0")
            self.assertEqual(controller.states["loren"].active_source()[0], "loren_0")

            first = next(iter(dl))
            try:
                self.assertEqual(set(first.rotation_dataset_ids), {"amber_0", "loren_0"})
            finally:
                first.cleanup()

            events = controller.rotate("amber", step=1)
            self.assertEqual(events[0]["old_source_id"], "amber_0")
            self.assertEqual(events[0]["new_source_id"], "amber_1")
            self.assertEqual(controller.states["amber"].to_ui_dict()["active_source_label"], "amber_1")
            second = next(iter(dl))
            try:
                self.assertEqual(set(second.rotation_dataset_ids), {"amber_1", "loren_0"})
            finally:
                second.cleanup()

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
            with closing(sqlite3.connect(db_path)) as conn:
                with conn:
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
                # Verify _db_connect() deterministically closes on normal exit and exception exit
                with trainer._db_connect() as probe_conn:
                    probe_conn.execute("SELECT 1").fetchone()
                with self.assertRaises(sqlite3.ProgrammingError):
                    probe_conn.execute("SELECT 1")

                probe_exc_conn = None
                with self.assertRaises(RuntimeError):
                    with trainer._db_connect() as probe_exc_conn:
                        probe_exc_conn.execute("SELECT 1").fetchone()
                        raise RuntimeError("boom")
                with self.assertRaises(sqlite3.ProgrammingError):
                    probe_exc_conn.execute("SELECT 1")

                # Deferred while accumulating gradients
                trainer.is_grad_accumulation_step = True
                trainer.maybe_rotate_dataset()
                self.assertEqual(controller.states["tony"].active_shard, 0)

                # Executed right after optimizer step
                trainer.is_grad_accumulation_step = False
                trainer.maybe_rotate_dataset()
                self.assertEqual(controller.states["tony"].active_shard, 1)
                self.assertEqual(controller.states["jim"].active_shard, 0)

                with closing(sqlite3.connect(db_path)) as conn:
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

            # Confirm no SQLite handle leaked (critical on Windows where open handles block unlink/rename)
            renamed_db = db_path + ".renamed"
            os.replace(db_path, renamed_db)
            os.remove(renamed_db)

            # Legacy DB without new columns must no-op without throwing
            legacy_db = os.path.join(tmpdir, "legacy.db")
            with closing(sqlite3.connect(legacy_db)) as conn:
                with conn:
                    conn.execute("CREATE TABLE Job (id TEXT PRIMARY KEY, save_now INTEGER DEFAULT 0)")
                    conn.execute("INSERT INTO Job (id) VALUES (?)", ("job-legacy",))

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

            renamed_legacy = legacy_db + ".renamed"
            os.replace(legacy_db, renamed_legacy)
            os.remove(renamed_legacy)

    def test_phase2_config_validation(self):
        train_cfg = TrainConfig(pool_datasets=False)
        model_cfg = ModelConfig(name_or_path="dummy")
        save_cfg = SaveConfig()

        # Disabled rotation allows arbitrary legacy dicts without validating Phase 2 constraints
        validate_configs(
            train_cfg,
            model_cfg,
            save_cfg,
            [
                DatasetConfig(
                    folder_path="/tmp/a",
                    buckets=False,
                    rotation={"enabled": False, "trigger_mode": "absolute_threshold", "loss_threshold": None},
                )
            ],
        )

        bad_rotations = [
            {"enabled": True, "trigger_mode": "unknown"},
            {"enabled": True, "loss_averaging": "median"},
            {"enabled": True, "num_timestep_bins": 0},
            {"enabled": True, "timestep_bin_ema_decay": 1.0},
            {"enabled": True, "timestep_bin_ema_decay": -0.1},
            {"enabled": True, "window_size": 0},
            {"enabled": True, "compare_window_size": 0},
            {"enabled": True, "patience": 0},
            {"enabled": True, "interval_steps": 0},
            {"enabled": True, "min_steps_per_shard": -1},
            {"enabled": True, "warmup_steps": 0},
            {"enabled": True, "min_steps_per_shard": 20, "max_steps_per_shard": 10},
            {"enabled": True, "trigger_mode": "absolute_threshold", "loss_threshold": None},
            {"enabled": True, "ema_alpha": 0.0},
            {"enabled": True, "ema_alpha": 1.5},
            {"enabled": True, "max_loss_cv": 0.0},
            {"enabled": True, "confidence_z": -0.5},
            {"enabled": True, "dynamic_weight": True, "min_sampling_weight": 0.0},
            {"enabled": True, "dynamic_weight": True, "min_sampling_weight": 1.5, "max_sampling_weight": 1.0},
            {"enabled": True, "dynamic_weight": True, "weight_rebalance_every": 0},
            {"enabled": True, "dynamic_weight": True, "weight_ema_alpha": 0.0},
            {"enabled": True, "dynamic_weight": True, "weight_temperature": 0.0},
        ]
        for bad in bad_rotations:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_configs(
                        train_cfg,
                        model_cfg,
                        save_cfg,
                        [DatasetConfig(folder_path="/tmp/a", buckets=True, rotation=bad)],
                    )

        # Valid full Phase 2 config validates cleanly and clones intact
        valid_cfg = DatasetRotationConfig(
            enabled=True,
            trigger_mode="plateau",
            timestep_normalize=True,
            num_timestep_bins=12,
            timestep_bin_ema_decay=0.95,
            loss_averaging="ema",
            ema_alpha=0.25,
            window_size=15,
            compare_window_size=15,
            warmup_steps=10,
            min_improvement=0.01,
            patience=2,
            min_steps_per_shard=20,
            max_steps_per_shard=120,
            max_loss_cv=0.3,
            confidence_z=1.0,
            dynamic_weight=True,
            weight_rebalance_every=15,
            min_sampling_weight=0.4,
            max_sampling_weight=2.5,
            weight_ema_alpha=0.2,
            weight_temperature=1.2,
        )
        validate_configs(
            train_cfg,
            model_cfg,
            save_cfg,
            [DatasetConfig(folder_path="/tmp/a", buckets=True, rotation=valid_cfg.__dict__)],
        )
        cloned = valid_cfg.clone()
        self.assertEqual(cloned.confidence_z, 1.0)
        self.assertTrue(cloned.dynamic_weight)
        self.assertEqual(cloned.num_timestep_bins, 12)

    def test_timestep_bin_normalization_removes_noise_and_preserves_trend(self):
        norm = TimestepBinNormalizer(num_bins=10, ema_decay=0.98)
        rng = random.Random(123)

        # True difficulty factor spans 10x from bin 0 (0.02) to bin 9 (0.20)
        bin_factors = [0.02 + 0.02 * i for i in range(10)]

        phase1_raw = []
        phase1_norm = []
        # Step 0..199: constant true quality (multiplier 1.0) with random timestep sampling
        for _ in range(200):
            b = rng.randrange(10)
            t_norm = (b + 0.5) / 10.0
            raw = bin_factors[b] * (1.0 + rng.uniform(-0.02, 0.02))
            phase1_raw.append(raw)
            phase1_norm.append(norm.normalize_and_update(raw, t_norm))

        # Step 200..319: true 25% learning decay across all timesteps (multiplier 0.75)
        phase2_raw = []
        phase2_norm = []
        for _ in range(120):
            b = rng.randrange(10)
            t_norm = (b + 0.5) / 10.0
            raw = bin_factors[b] * 0.75 * (1.0 + rng.uniform(-0.02, 0.02))
            phase2_raw.append(raw)
            phase2_norm.append(norm.normalize_and_update(raw, t_norm))

        tail1_raw = phase1_raw[-80:]
        tail1_norm = phase1_norm[-80:]
        mean_raw_1 = sum(tail1_raw) / len(tail1_raw)
        mean_norm_1 = sum(tail1_norm) / len(tail1_norm)
        std_raw_1 = math.sqrt(sum((x - mean_raw_1) ** 2 for x in tail1_raw) / len(tail1_raw))
        std_norm_1 = math.sqrt(sum((x - mean_norm_1) ** 2 for x in tail1_norm) / len(tail1_norm))
        cv_raw_1 = std_raw_1 / mean_raw_1
        cv_norm_1 = std_norm_1 / mean_norm_1

        # Timestep normalization cuts cross-timestep variance dramatically (> 4x CV reduction)
        self.assertLess(cv_norm_1, cv_raw_1 * 0.25)

        # Mean-preserving normalization preserves the true ~25% decline across uniform improvement
        tail2_norm = phase2_norm[-60:]
        mean_norm_2 = sum(tail2_norm) / len(tail2_norm)
        rel_drop = (mean_norm_1 - mean_norm_2) / mean_norm_1
        self.assertGreater(rel_drop, 0.18)
        self.assertLess(rel_drop, 0.30)

    def _make_state(self, dataset_id: str, num_shards: int = 3, **rot_kwargs) -> DatasetRotationState:
        cfg = DatasetRotationConfig(enabled=True, **rot_kwargs)
        return DatasetRotationState(dataset_id=dataset_id, label=dataset_id, num_shards=num_shards, config=cfg)

    def test_trigger_modes_and_residency_patience_highest_loss(self):
        # 1. fixed_interval + independent reset + timestep_normalizer preservation
        s_tony = self._make_state(
            "tony",
            num_shards=3,
            trigger_mode="fixed_interval",
            interval_steps=3,
            timestep_normalize=True,
            num_timestep_bins=5,
        )
        s_jim = self._make_state("jim", num_shards=3, trigger_mode="manual")
        ctrl = DatasetRotationController({"tony": s_tony, "jim": s_jim}, seed=42)

        for step in range(1, 4):
            ctrl.record_step(
                [],
                step=step,
                loss_records=[
                    {"dataset_id": "tony", "shard_id": 0, "raw_loss": 0.2, "timestep_norm": 0.1 * step},
                    {"dataset_id": "jim", "shard_id": 0, "raw_loss": 0.4, "timestep_norm": 0.5},
                ],
            )
        triggers = ctrl.evaluate_auto_rotations()
        self.assertEqual(triggers, [("tony", "auto:fixed_interval")])
        # Save bin counts before rotating tony
        tony_bin_counts_before = list(s_tony.timestep_normalizer.bin_counts)
        ctrl.rotate(target="tony", step=3, reason="auto:fixed_interval")
        self.assertEqual(s_tony.active_shard, 1)
        self.assertEqual(s_tony.steps_in_shard, 0)
        self.assertEqual(s_tony.shard_raw_losses, [])
        self.assertEqual(s_tony.timestep_normalizer.bin_counts, tony_bin_counts_before)
        # Jim remained completely untouched
        self.assertEqual(s_jim.active_shard, 0)
        self.assertEqual(s_jim.steps_in_shard, 3)
        self.assertEqual(len(s_jim.shard_raw_losses), 3)

        # 2. plateau + min_steps_per_shard + patience non-advancement when another dataset steps
        s_plat = self._make_state(
            "plat",
            num_shards=3,
            trigger_mode="plateau",
            timestep_normalize=False,
            window_size=3,
            compare_window_size=3,
            min_improvement=0.05,
            min_steps_per_shard=8,
            patience=2,
        )
        s_other = self._make_state("other", num_shards=3, trigger_mode="manual")
        ctrl_p = DatasetRotationController({"plat": s_plat, "other": s_other})

        # Steps 1..7: below min_steps_per_shard even though values are flat -> no trigger, no patience
        for step in range(1, 8):
            ctrl_p.record_step(
                [],
                step=step,
                loss_records=[{"dataset_id": "plat", "shard_id": 0, "raw_loss": 0.50}],
            )
            self.assertEqual(ctrl_p.evaluate_auto_rotations(), [])
        self.assertEqual(s_plat.patience_hits, 0)

        # Step 8: meets min_steps_per_shard & flat -> patience 1/2
        ctrl_p.record_step([], step=8, loss_records=[{"dataset_id": "plat", "shard_id": 0, "raw_loss": 0.50}])
        self.assertEqual(ctrl_p.evaluate_auto_rotations(), [])
        self.assertEqual(s_plat.patience_hits, 1)

        # Steps 9..11: only "other" steps -> plat's patience must NOT advance
        for step in range(9, 12):
            ctrl_p.record_step([], step=step, loss_records=[{"dataset_id": "other", "shard_id": 0, "raw_loss": 0.30}])
            self.assertEqual(ctrl_p.evaluate_auto_rotations(), [])
            self.assertEqual(s_plat.patience_hits, 1)

        # Step 12: plat steps again & still flat -> patience 2/2 -> fires auto:plateau
        ctrl_p.record_step([], step=12, loss_records=[{"dataset_id": "plat", "shard_id": 0, "raw_loss": 0.50}])
        self.assertEqual(ctrl_p.evaluate_auto_rotations(), [("plat", "auto:plateau")])

        # 3. slope trigger
        s_slope = self._make_state(
            "slope_ds",
            num_shards=2,
            trigger_mode="slope",
            timestep_normalize=False,
            window_size=5,
            min_slope=0.005,
            min_steps_per_shard=5,
            patience=1,
        )
        ctrl_s = DatasetRotationController({"slope_ds": s_slope})
        for step, val in enumerate([0.50, 0.45, 0.40, 0.35, 0.30], start=1):
            ctrl_s.record_step([], step=step, loss_records=[{"dataset_id": "slope_ds", "shard_id": 0, "raw_loss": val}])
            self.assertEqual(ctrl_s.evaluate_auto_rotations(), [])
        # Flatten out -> slope becomes ~0 > -0.005
        for step in range(6, 11):
            ctrl_s.record_step([], step=step, loss_records=[{"dataset_id": "slope_ds", "shard_id": 0, "raw_loss": 0.30}])
            res = ctrl_s.evaluate_auto_rotations()
        self.assertEqual(res, [("slope_ds", "auto:slope")])

        # 4. relative_drop trigger
        s_rel = self._make_state(
            "rel_ds",
            num_shards=2,
            trigger_mode="relative_drop",
            timestep_normalize=False,
            loss_averaging="sma",
            window_size=3,
            warmup_steps=3,
            decline_threshold=0.20,
            min_steps_per_shard=4,
            patience=1,
        )
        ctrl_r = DatasetRotationController({"rel_ds": s_rel})
        for step in range(1, 4):
            ctrl_r.record_step([], step=step, loss_records=[{"dataset_id": "rel_ds", "shard_id": 0, "raw_loss": 1.0}])
            self.assertEqual(ctrl_r.evaluate_auto_rotations(), [])
        for step in range(4, 7):
            ctrl_r.record_step([], step=step, loss_records=[{"dataset_id": "rel_ds", "shard_id": 0, "raw_loss": 0.70}])
            res = ctrl_r.evaluate_auto_rotations()
        self.assertEqual(res, [("rel_ds", "auto:relative_drop")])

        # 5. absolute_threshold trigger + highest_last_loss ordering
        s_abs = self._make_state(
            "abs_ds",
            num_shards=3,
            trigger_mode="absolute_threshold",
            rotation_order="highest_last_loss",
            timestep_normalize=False,
            loss_averaging="sma",
            window_size=3,
            loss_threshold=0.20,
            min_steps_per_shard=3,
            patience=1,
        )
        ctrl_a = DatasetRotationController({"abs_ds": s_abs})
        # Manually seed losses on shards 1 & 2, verify shard 0 drops below threshold
        for step in range(1, 4):
            ctrl_a.record_step([], step=step, loss_records=[{"dataset_id": "abs_ds", "shard_id": 0, "raw_loss": 0.15}])
            res = ctrl_a.evaluate_auto_rotations()
        self.assertEqual(res, [("abs_ds", "auto:absolute_threshold")])
        # Unvisited shards 1 & 2 get visited first; then set losses & verify highest_last_loss picks highest
        ctrl_a.rotate("abs_ds", step=3, reason="auto:absolute_threshold")
        self.assertEqual(s_abs.active_shard, 1)
        s_abs.last_shard_losses = {0: 0.15, 1: 0.42, 2: 0.25}
        ctrl_a.rotate("abs_ds", step=4, reason="manual")
        self.assertEqual(s_abs.active_shard, 2)  # unvisited shard 2 comes first, then:
        ctrl_a.rotate("abs_ds", step=5, reason="manual")
        self.assertEqual(s_abs.active_shard, 1)  # 0.42 > 0.15

    def test_variance_and_confidence_gating(self):
        # High-noise flat series should be suppressed by max_loss_cv and confidence_z,
        # fire once both compare+current windows settle, and always respect max_steps_per_shard cap.
        s_noisy = self._make_state(
            "noisy",
            num_shards=2,
            trigger_mode="plateau",
            timestep_normalize=False,
            window_size=4,
            compare_window_size=4,
            min_improvement=0.05,
            min_steps_per_shard=6,
            max_steps_per_shard=20,
            patience=1,
            max_loss_cv=0.15,
            confidence_z=1.5,
        )
        ctrl = DatasetRotationController({"noisy": s_noisy})

        noisy_vals = [0.20, 0.80, 0.25, 0.75, 0.20, 0.80, 0.25, 0.75]
        for step, val in enumerate(noisy_vals, start=1):
            ctrl.record_step([], step=step, loss_records=[{"dataset_id": "noisy", "shard_id": 0, "raw_loss": val}])
            self.assertEqual(ctrl.evaluate_auto_rotations(), [])

        # At steps 9..12 curr is flat (CV=0) but prev still holds noisy_vals, so confidence_z=1.5 suppresses trigger
        for step in range(9, 13):
            ctrl.record_step([], step=step, loss_records=[{"dataset_id": "noisy", "shard_id": 0, "raw_loss": 0.50}])
            self.assertEqual(ctrl.evaluate_auto_rotations(), [])

        # Once prev+curr both contain settled low-variance values (step 16), plateau triggers cleanly
        res = []
        for step in range(13, 17):
            ctrl.record_step([], step=step, loss_records=[{"dataset_id": "noisy", "shard_id": 0, "raw_loss": 0.50}])
            res = ctrl.evaluate_auto_rotations()
        self.assertEqual(res, [("noisy", "auto:plateau")])

        # max_steps_per_shard acts as hard safety cap even under continuous extreme noise
        ctrl.rotate("noisy", step=16, reason="auto:plateau")
        for step in range(17, 37):
            val = 0.10 if step % 2 == 0 else 0.90
            ctrl.record_step([], step=step, loss_records=[{"dataset_id": "noisy", "shard_id": 1, "raw_loss": val}])
            res = ctrl.evaluate_auto_rotations()
            if step < 36:
                self.assertEqual(res, [])
            else:
                self.assertEqual(res, [("noisy", "auto:max_steps_per_shard")])

    def test_sdtrainer_calculate_loss_per_sample_provenance_mixed_reg_and_oom(self):
        cfg_tony = DatasetConfig(
            folder_path="/tmp/tony",
            rotation_dataset_id="tony",
            buckets=True,
            rotation={"enabled": True, "trigger_mode": "manual"},
        )
        cfg_jim = DatasetConfig(
            folder_path="/tmp/jim",
            rotation_dataset_id="jim",
            buckets=True,
            rotation={"enabled": True, "trigger_mode": "manual"},
        )
        state_tony = DatasetRotationState("tony", "tony", 2, cfg_tony.rotation)
        state_jim = DatasetRotationState("jim", "jim", 2, cfg_jim.rotation)
        state_jim.active_shard = 1
        ctrl = DatasetRotationController({"tony": state_tony, "jim": state_jim})

        trainer = SDTrainer.__new__(SDTrainer)
        trainer.device_torch = torch.device("cpu")
        trainer.train_config = TrainConfig(
            dtype="fp32",
            loss_target="noise",
            loss_type="mse",
            inverted_mask_prior=True,
            inverted_mask_prior_multiplier=10.0,
        )
        trainer.sd = SimpleNamespace(
            is_flow_matching=True,
            prediction_type="epsilon",
            noise_scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000)),
            scale_loss=lambda l: l,
        )
        trainer.dfe = None
        trainer.adapter = None
        trainer.additional_logs = {}
        trainer.dataset_rotation_controller = ctrl
        trainer._pending_rotation_loss_records = []

        # Mixed 4-sample batch: [tony(s0), jim(s1), tony(s0), jim(s0 - stale!)]
        def make_fi(ds_id, shard_id, cfg, mult=1.0, is_reg=False):
            return SimpleNamespace(
                is_reg=is_reg,
                loss_multiplier=mult,
                rotation_dataset_id=ds_id,
                shard_id=shard_id,
                num_rotation_shards=2,
                dataset_config=cfg,
            )

        file_items = [
            make_fi("tony", 0, cfg_tony, mult=1.0),
            make_fi("jim", 1, cfg_jim, mult=2.0),
            make_fi("tony", 0, cfg_tony, mult=1.0),
            make_fi("jim", 0, cfg_jim, mult=1.0),  # stale shard (active is 1)
        ]
        batch = SimpleNamespace(
            file_items=file_items,
            loss_multiplier_list=[fi.loss_multiplier for fi in file_items],
            get_is_reg_list=lambda: [fi.is_reg for fi in file_items],
            mask_tensor=torch.full((4, 1, 8, 8), 0.5),
            latents=torch.zeros((4, 4, 8, 8)),
            tensor=torch.zeros((4, 3, 8, 8)),
        )
        noise = torch.zeros((4, 4, 8, 8))
        # Per-sample target = noise - latents = 0; choose pred values so MSE^2 is [1.0, 4.0, 9.0, 16.0]
        noise_pred = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(4, 1, 1, 1).expand(4, 4, 8, 8).clone().requires_grad_(True)
        noisy_latents = torch.zeros((4, 4, 8, 8))
        prior_pred = torch.full((4, 4, 8, 8), 5.0)  # huge prior_loss added only AFTER capture hook
        timesteps = torch.tensor([100.0, 300.0, 500.0, 700.0])

        total_loss = trainer.calculate_loss(
            noise_pred=noise_pred,
            noise=noise,
            noisy_latents=noisy_latents,
            timesteps=timesteps,
            batch=batch,
            mask_multiplier=1.0,
            prior_pred=prior_pred,
        )
        # Total returned loss includes huge prior_loss (>= 10), proving capture happened BEFORE prior_loss & mean
        self.assertGreater(total_loss.item(), 10.0)
        self.assertEqual(len(trainer._pending_rotation_loss_records), 4)
        self.assertAlmostEqual(trainer._pending_rotation_loss_records[0]["raw_loss"], 1.0, places=5)
        self.assertAlmostEqual(trainer._pending_rotation_loss_records[1]["raw_loss"], 8.0, places=5)  # 2^2 * mult 2.0
        self.assertAlmostEqual(trainer._pending_rotation_loss_records[2]["raw_loss"], 9.0, places=5)
        self.assertAlmostEqual(trainer._pending_rotation_loss_records[1]["timestep_norm"], 0.3, places=5)

        # Feed into record_step -> stale sample (jim shard 0) must be excluded, tony=(1+9)/2=5.0, jim=8.0
        ctrl.record_step([batch], step=1, loss_records=trainer._pending_rotation_loss_records)
        trainer._pending_rotation_loss_records.clear()
        self.assertAlmostEqual(state_tony.last_raw_loss, 5.0, places=5)
        self.assertAlmostEqual(state_jim.last_raw_loss, 8.0, places=5)

        # Test single_item_batching slice with broadcast loss_multiplier & reg exclusion & OOM discard
        recs_sub = extract_per_sample_loss_records(
            torch.tensor([1.0, 2.0, 3.0, 4.0]),
            batch,
            timesteps=torch.tensor([300.0]),
            num_train_timesteps=1000.0,
            item_indices=[1],
        )
        self.assertEqual(len(recs_sub), 1)
        self.assertEqual(recs_sub[0]["dataset_id"], "jim")
        self.assertAlmostEqual(recs_sub[0]["raw_loss"], 2.0, places=5)
        self.assertAlmostEqual(recs_sub[0]["timestep_norm"], 0.3, places=5)

        reg_fi = make_fi("tony", 0, cfg_tony, is_reg=True)
        reg_batch = SimpleNamespace(
            file_items=[reg_fi],
            loss_multiplier_list=[1.0],
            get_is_reg_list=lambda: [True],
            mask_tensor=None,
            latents=torch.zeros((1, 4, 8, 8)),
            tensor=torch.zeros((1, 3, 8, 8)),
        )
        trainer._pending_rotation_loss_records = []
        trainer.train_config.inverted_mask_prior = False
        trainer.calculate_loss(
            noise_pred=torch.ones((1, 4, 8, 8)),
            noise=torch.zeros((1, 4, 8, 8)),
            noisy_latents=torch.zeros((1, 4, 8, 8)),
            timesteps=torch.tensor([200.0]),
            batch=reg_batch,
        )
        self.assertEqual(trainer._pending_rotation_loss_records, [])

    def test_dynamic_sampling_weight_rebalancing_and_checkpoint_resume(self):
        rot_a = dict(
            trigger_mode="manual",
            timestep_normalize=False,
            warmup_steps=3,
            window_size=3,
            dynamic_weight=True,
            weight_rebalance_every=4,
            min_sampling_weight=0.5,
            max_sampling_weight=2.0,
            weight_ema_alpha=0.5,
            weight_temperature=1.0,
        )
        s_a = self._make_state("ds_a", num_shards=2, **rot_a)
        s_b = self._make_state("ds_b", num_shards=2, **rot_a)
        ctrl = DatasetRotationController({"ds_a": s_a, "ds_b": s_b})

        # Step 1..3: ds_a baseline ~ 0.80, ds_b baseline ~ 0.20 (4x raw difference, equal drift=1.0)
        for step in range(1, 4):
            ctrl.record_step(
                [],
                step=step,
                loss_records=[
                    {"dataset_id": "ds_a", "shard_id": 0, "raw_loss": 0.80},
                    {"dataset_id": "ds_b", "shard_id": 0, "raw_loss": 0.20},
                ],
            )
        # Step 4: both still at 1.0x baseline -> weights must remain ~1.0 despite 4x raw loss diff
        ctrl.record_step(
            [],
            step=4,
            loss_records=[
                {"dataset_id": "ds_a", "shard_id": 0, "raw_loss": 0.80},
                {"dataset_id": "ds_b", "shard_id": 0, "raw_loss": 0.20},
            ],
        )
        ctrl.rebalance_sampling_weights(step=4)
        self.assertAlmostEqual(s_a.sampling_weight, 1.0, places=5)
        self.assertAlmostEqual(s_b.sampling_weight, 1.0, places=5)

        # Steps 5..12: ds_a drops nicely (0.40 = 0.5x baseline) while ds_b drifts up (0.30 = 1.5x baseline)
        for step in range(5, 13):
            ctrl.record_step(
                [],
                step=step,
                loss_records=[
                    {"dataset_id": "ds_a", "shard_id": 0, "raw_loss": 0.40},
                    {"dataset_id": "ds_b", "shard_id": 0, "raw_loss": 0.30},
                ],
            )
        events = ctrl.rebalance_sampling_weights(step=12)
        self.assertGreater(len(events), 0)
        self.assertGreater(s_b.sampling_weight, 1.0)
        self.assertLess(s_a.sampling_weight, 1.0)
        self.assertGreaterEqual(s_a.sampling_weight, 0.5)
        self.assertLessEqual(s_b.sampling_weight, 2.0)

        # Now ds_b recovers cleanly back down while ds_a stays steady -> ds_b weight relaxes back down
        prev_b_w = s_b.sampling_weight
        for step in range(13, 21):
            ctrl.record_step(
                [],
                step=step,
                loss_records=[
                    {"dataset_id": "ds_a", "shard_id": 0, "raw_loss": 0.40},
                    {"dataset_id": "ds_b", "shard_id": 0, "raw_loss": 0.08},
                ],
            )
        ctrl.rebalance_sampling_weights(step=20)
        self.assertLess(s_b.sampling_weight, prev_b_w)

        # Checkpoint v2 YAML round-trip + v1 backward compatibility
        saved = yaml.safe_load(yaml.safe_dump(ctrl.state_dict()))
        self.assertEqual(saved["version"], 2)
        s_a2 = self._make_state("ds_a", num_shards=2, **rot_a)
        s_b2 = self._make_state("ds_b", num_shards=2, **rot_a)
        ctrl2 = DatasetRotationController({"ds_a": s_a2, "ds_b": s_b2})
        ctrl2.load_state_dict(saved)
        self.assertAlmostEqual(s_a2.dataset_baseline_loss, s_a.dataset_baseline_loss, places=6)
        self.assertAlmostEqual(s_b2.sampling_weight, s_b.sampling_weight, places=6)
        self.assertEqual(ctrl2.last_rebalance_step, 20)

        # Phase 1 v1 payload compatibility
        ctrl3 = DatasetRotationController({"ds_a": self._make_state("ds_a", num_shards=2, **rot_a)})
        ctrl3.load_state_dict({
            "version": 1,
            "datasets": {"ds_a": {"active_shard": 1, "steps_in_shard": 7, "switch_count": 1, "sampling_weight": 1.25}},
        })
        self.assertEqual(ctrl3.states["ds_a"].active_shard, 1)
        self.assertEqual(ctrl3.states["ds_a"].steps_in_shard, 7)
        self.assertAlmostEqual(ctrl3.states["ds_a"].sampling_weight, 1.25, places=6)

    def test_end_step_hook_manual_beats_auto_and_ui_sync(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            s_a = self._make_state("tony", num_shards=3, trigger_mode="fixed_interval", interval_steps=2, timestep_normalize=False)
            s_b = self._make_state("jim", num_shards=3, trigger_mode="fixed_interval", interval_steps=2, timestep_normalize=False)
            ctrl = DatasetRotationController({"tony": s_a, "jim": s_b})

            db_path = os.path.join(tmpdir, "aitk.db")
            with closing(sqlite3.connect(db_path)) as conn:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE Job (
                            id TEXT PRIMARY KEY,
                            stop INTEGER DEFAULT 0,
                            return_to_queue INTEGER DEFAULT 0,
                            save_now INTEGER DEFAULT 0,
                            sample_now INTEGER DEFAULT 0,
                            step INTEGER DEFAULT 0,
                            rotate_dataset_now TEXT DEFAULT '',
                            rotation_state TEXT DEFAULT ''
                        )
                        """
                    )
                    conn.execute("INSERT INTO Job (id, rotate_dataset_now) VALUES (?, ?)", ("job-2", "tony"))

            trainer = DiffusionTrainer.__new__(DiffusionTrainer)
            trainer.sqlite_db_path = db_path
            trainer.job_id = "job-2"
            trainer.is_ui_trainer = True
            trainer.is_stopping = False
            trainer.accelerator = SimpleNamespace(is_main_process=True)
            trainer.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            trainer._async_tasks = []
            trainer.progress_bar = None
            trainer.step_num = 2
            trainer.save_root = tmpdir
            trainer.dataset_rotation_controller = ctrl
            trainer._rotation_ui_dirty = False
            trainer._job_columns_cache = None
            trainer._last_step_update = 1e12  # skip throttled step SQLite write during unit test

            try:
                # Both tony and jim reach interval_steps=2; manual request is queued for tony
                for step in (1, 2):
                    ctrl.record_step(
                        [],
                        step=step,
                        loss_records=[
                            {"dataset_id": "tony", "shard_id": 0, "raw_loss": 0.4},
                            {"dataset_id": "jim", "shard_id": 0, "raw_loss": 0.4},
                        ],
                    )

                # While accumulating gradients, neither manual nor auto rotation may fire
                trainer.is_grad_accumulation_step = True
                trainer.end_step_hook()
                self.assertEqual(s_a.active_shard, 0)
                self.assertEqual(s_b.active_shard, 0)

                # At optimizer step boundary: tony rotates ONCE via ui_manual (NOT twice!), jim auto-rotates via fixed_interval
                trainer.is_grad_accumulation_step = False
                trainer.end_step_hook()
                self.assertEqual(s_a.active_shard, 1)
                self.assertEqual(s_a.switch_count, 1)
                self.assertEqual(s_b.active_shard, 1)
                self.assertEqual(s_b.switch_count, 1)

                with closing(sqlite3.connect(db_path)) as conn:
                    req, state_json = conn.execute(
                        "SELECT rotate_dataset_now, rotation_state FROM Job WHERE id = ?",
                        ("job-2",),
                    ).fetchone()
                self.assertEqual(req, "")
                parsed = json.loads(state_json)
                self.assertEqual(parsed["tony"]["active_shard"], 1)
                self.assertEqual(parsed["jim"]["active_shard"], 1)
                self.assertEqual(parsed["jim"]["trigger_mode"], "fixed_interval")
            finally:
                trainer.thread_pool.shutdown(wait=True)

            # Confirm zero open handles remain to db_path without relying on GC
            renamed_db = db_path + ".renamed"
            os.replace(db_path, renamed_db)
            os.remove(renamed_db)


if __name__ == "__main__":
    unittest.main()
