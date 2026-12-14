import os
import sys
import tempfile
import unittest
from collections import OrderedDict
from types import SimpleNamespace

from PIL import Image
import torch
import torch.nn as nn
from accelerate import Accelerator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extensions_built_in.inference_engine.latent_preview import preview_info
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.config_modules import (
    DatasetConfig,
    ModelConfig,
    SaveConfig,
    TrainConfig,
    validate_configs,
)
from toolkit.data_loader import AiToolkitDataset, get_dataloader_from_datasets
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.ema import ExponentialMovingAverage
from toolkit.inverse_dop import (
    InverseDOPState,
    PeriodicLoRASnapshot,
    build_peer_caption,
    compute_inverse_dop_loss,
    resolve_dataset_concept_token,
    resolve_dataset_peer_tokens,
)
from toolkit.models.registry import get_arch_entry
from toolkit.prompt_utils import PromptEmbeds
from toolkit.stable_diffusion_model import StableDiffusion
from toolkit.util.get_model import get_model_class


class _MockSchedulerConfig:
    def __init__(self, num_train_timesteps=1000):
        self.num_train_timesteps = num_train_timesteps


class _MockNoiseScheduler:
    def __init__(self, num_train_timesteps=1000):
        self.config = _MockSchedulerConfig(num_train_timesteps=num_train_timesteps)
        self.timesteps = torch.linspace(num_train_timesteps - 1, 0, num_train_timesteps)

    def set_timesteps(self, num_timesteps, device=None, **kwargs):
        self.timesteps = torch.linspace(num_timesteps - 1, 0, num_timesteps, device=device)

    def set_train_timesteps(self, num_timesteps, device=None, **kwargs):
        self.set_timesteps(num_timesteps, device=device)

    def add_noise(self, original_samples, noise, timesteps):
        return original_samples + 0.1 * noise


class _MockLoRALayer(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((dim, dim), dtype=torch.float32))
        self.is_active = True
        self.multiplier = [1.0]

    def __enter__(self):
        self.is_active = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.is_active = False
        return False


class _MockTinyUNet(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.base_weight = nn.Parameter(torch.eye(dim, dtype=torch.float32) * 0.5, requires_grad=False)
        self.cond_proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.cond_proj.weight.copy_(torch.eye(dim, dtype=torch.float32))


class _MockTextEncoder:
    def __init__(self):
        self.dtype = torch.float32
        self._eval = True

    def eval(self):
        self._eval = True
        return self

    def to(self, *args, **kwargs):
        return self


class _MockVAE:
    def __init__(self):
        self.dtype = torch.float32


class _MockAdvancedSD:
    """CPU mock supporting AdvancedPromptEmbeds (like Qwen-Image-2.1) and Turbo assistant_lora."""

    def __init__(self, dim: int = 8, with_assistant_lora: bool = False):
        self.arch = "qwen_image_2"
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
        self.is_multistage = False
        self.is_llm = False
        self.is_audio_model = False
        self.is_xl = False
        self.is_flux = False
        self.is_lumina2 = False
        self.is_flow_matching = True
        self.do_masked_loss = False
        self.prediction_type = "flow_matching"
        self.vae = _MockVAE()
        self.text_encoder = _MockTextEncoder()
        self.vae_torch_dtype = torch.float32
        self.te_torch_dtype = torch.float32
        self.torch_dtype = torch.float32
        self.device = torch.device("cpu")
        self.device_torch = torch.device("cpu")
        self.unet = _MockTinyUNet(dim=dim)
        self.noise_scheduler = _MockNoiseScheduler(1000)
        self.network: _MockLoRALayer | None = None
        self.assistant_lora = SimpleNamespace(is_active=with_assistant_lora) if with_assistant_lora else None
        self.teacher_assistant_lora_states: list[bool] = []
        self.x0_pred = None
        self.encode_calls: list[str] = []
        self.dim = dim

    def set_device_state_preset(self, *args, **kwargs):
        pass

    def get_bucket_divisibility(self):
        return 16

    def get_latent_space_version(self):
        return "qwen_image_2"

    def get_text_embedding_space_version(self):
        return "qwen_image_2"

    def text_encoder_to(self, *args, **kwargs):
        pass

    def get_latent_noise(self, height, width, num_channels, batch_size, noise_offset=0.0):
        return torch.full((batch_size, num_channels, height, width), 0.25, dtype=torch.float32)

    def get_stepped_timesteps(self, *args, **kwargs):
        return None

    def inject_trigger_into_prompt(self, prompt, trigger=None, add_if_not_present=True):
        if trigger is None or trigger in prompt or not add_if_not_present:
            return prompt
        return f"{trigger}, {prompt}" if prompt else trigger

    def encode_prompt(self, prompts, prompt_2=None, dropout_prob=0.0, long_prompts=False, **kwargs):
        if isinstance(prompts, str):
            prompts_list = [prompts]
        else:
            prompts_list = list(prompts)
        self.encode_calls.extend(prompts_list)
        text_list = []
        mask_list = []
        slot_list = []
        for p in prompts_list:
            vec = torch.zeros((1, 4, self.dim), dtype=torch.bfloat16)
            if "chr_alice" in p:
                vec[..., 0] = 1.0
                vec[..., 1] = 0.2
            elif "chr_bob" in p:
                vec[..., 0] = -1.0
                vec[..., 2] = 0.8
            elif "woman" in p or "man" in p or "person" in p:
                vec[..., 0] = 0.25
                vec[..., 3] = 0.5
            else:
                vec[..., 3] = 0.1
            text_list.append(vec.squeeze(0))
            mask_list.append(torch.tensor([1, 1, 1, 0], dtype=torch.int64))
            slot_list.append(torch.tensor([0, 0, 1, 0], dtype=torch.int32))
        pe = AdvancedPromptEmbeds(
            text_embeds=text_list,
            attention_mask=mask_list,
            image_slot_mask=slot_list,
        )
        pe.frozen_dtype_keys = ["attention_mask", "image_slot_mask"]
        return pe

    def add_noise(self, original_samples, noise, timesteps):
        return original_samples + 0.1 * noise

    def get_loss_target(self, noise, batch=None, timesteps=None, latents=None, **kwargs):
        ref_latents = batch.latents if batch is not None else latents
        return noise - ref_latents

    def condition_noisy_latents(self, noisy_latents, batch):
        return noisy_latents

    def scale_loss(self, loss):
        return loss

    def predict_noise(
        self,
        latents,
        conditional_embeddings,
        unconditional_embeddings=None,
        timestep=None,
        guidance_scale=1.0,
        guidance_embedding_scale=1.0,
        batch=None,
        is_primary_pred=False,
        **kwargs,
    ):
        if self.assistant_lora is not None and not is_primary_pred:
            self.teacher_assistant_lora_states.append(bool(self.assistant_lora.is_active))
        if isinstance(conditional_embeddings, AdvancedPromptEmbeds):
            te_list = conditional_embeddings.text_embeds
            cond_vec = torch.stack([t.float().mean(dim=0) for t in te_list], dim=0)
        else:
            cond_vec = conditional_embeddings.text_embeds.float().mean(dim=1)

        cond_signal = self.unet.cond_proj(cond_vec).view(latents.shape[0], self.dim, 1, 1)
        base_out = torch.einsum("ij,bjhw->bihw", self.unet.base_weight, latents.float()) + cond_signal
        if self.network is not None and self.network.is_active:
            mult = self.network.multiplier[0] if isinstance(self.network.multiplier, list) else self.network.multiplier
            lora_out = torch.einsum("ij,bjhw->bihw", self.network.weight, latents.float()) * float(mult)
            if self.assistant_lora is not None and self.assistant_lora.is_active:
                lora_out = lora_out + 0.05 * cond_signal
            return (base_out + lora_out).to(latents.dtype)
        if self.assistant_lora is not None and self.assistant_lora.is_active:
            base_out = base_out + 0.05 * cond_signal
        return base_out.to(latents.dtype)


def _create_folder(root: str, prefix: str, count: int, caption_fn=None) -> str:
    os.makedirs(root, exist_ok=True)
    for i in range(count):
        stem = f"{prefix}_{i:02d}"
        img = Image.new("RGB", (64, 64), color=(50 + i * 20, 80, 120))
        img.save(os.path.join(root, f"{stem}.png"))
        if caption_fn is not None:
            with open(os.path.join(root, f"{stem}.txt"), "w", encoding="utf-8") as f:
                f.write(caption_fn(i))
    return root


def _make_trainer_config(
    out_dir: str,
    datasets_raw: list,
    train_overrides: dict | None = None,
    global_trigger_word: str | None = None,
) -> OrderedDict:
    train_cfg = {
        "batch_size": 1,
        "steps": 10,
        "lr": 1e-2,
        "dtype": "fp32",
        "optimizer": "adamw",
        "pool_datasets": False,
        "disable_sampling": True,
        "train_unet": True,
        "train_text_encoder": False,
    }
    if train_overrides:
        train_cfg.update(train_overrides)

    proc = {
        "type": "sd_trainer",
        "training_folder": out_dir,
        "device": "cpu",
        "network": {"type": "lora", "linear": 4, "linear_alpha": 4},
        "save": {"dtype": "float32", "save_every": 100},
        "datasets": datasets_raw,
        "train": train_cfg,
        "model": {"name_or_path": "Comfy-Org/Qwen-Image-2.1", "arch": "qwen_image_2"},
        "sample": {"prompts": []},
    }
    if global_trigger_word is not None:
        proc["trigger_word"] = global_trigger_word

    return OrderedDict({
        "job": "extension",
        "config": {
            "name": "test_inverse_dop_job",
            "process": [proc],
        },
    })


def _make_mock_job(name: str, cfg: OrderedDict):
    return SimpleNamespace(name=name, meta=OrderedDict(), raw_config=cfg)


class InverseDOPTests(unittest.TestCase):
    def test_01_concept_token_priority_peer_discovery_and_dop_class_inheritance(self):
        ds_tw = DatasetConfig(
            folder_path="/tmp/ds1",
            trigger_word="alice_tok",
            default_caption="fallback_ignored",
        )
        ds_def = DatasetConfig(
            folder_path="/tmp/ds2",
            default_caption="bob_tok",
        )
        ds_glob = DatasetConfig(
            folder_path="/tmp/ds3",
            default_caption="   ",
        )
        ds_reg = DatasetConfig(
            folder_path="/tmp/ds_reg",
            trigger_word="reg_tok",
            is_reg=True,
        )

        self.assertEqual(resolve_dataset_concept_token(ds_tw, global_trigger_word="global_tok"), "alice_tok")
        self.assertEqual(resolve_dataset_concept_token(ds_def, global_trigger_word="global_tok"), "bob_tok")
        self.assertEqual(resolve_dataset_concept_token(ds_glob, global_trigger_word="global_tok"), "global_tok")
        self.assertIsNone(resolve_dataset_concept_token(ds_glob, global_trigger_word=None))
        self.assertIsNone(resolve_dataset_concept_token(ds_reg, global_trigger_word="global_tok"))

        # Check peer caption substitution + fallback prepending
        self.assertEqual(
            build_peer_caption("alice_tok wearing red dress", "alice_tok", "bob_tok"),
            "bob_tok wearing red dress",
        )
        self.assertEqual(
            build_peer_caption("wearing red dress", "alice_tok", "bob_tok"),
            "bob_tok, wearing red dress",
        )
        self.assertEqual(build_peer_caption("", "alice_tok", "bob_tok"), "bob_tok")

        # Auto peer discovery + group exclusion + reg exclusion + explicit override
        ds_a1 = DatasetConfig(folder_path="/tmp/a1", trigger_word="alice_tok", rotation_dataset_id="alice_grp")
        ds_a2 = DatasetConfig(folder_path="/tmp/a2", trigger_word="alice_extra_tok", rotation_dataset_id="alice_grp")
        ds_b = DatasetConfig(folder_path="/tmp/b", default_caption="bob_tok", rotation_dataset_id="bob_grp")
        ds_c = DatasetConfig(
            folder_path="/tmp/c",
            trigger_word="carol_tok",
            rotation_dataset_id="carol_grp",
            inverse_dop_tokens=["manual_peer"],
        )
        train_cfg = TrainConfig(
            inverse_dop=True,
            inverse_dop_auto_peers=True,
            inverse_dop_tokens=["global_extra_peer", "bob_tok"],
        )
        info = resolve_dataset_peer_tokens(
            [ds_a1, ds_a2, ds_b, ds_c, ds_reg],
            train_cfg,
            global_trigger_word="global_fallback",
        )
        self.assertIn("alice_tok", info)
        self.assertIn("bob_tok", info)
        # Same rotation_dataset_id ('alice_grp') excluded from ds_a1 auto peers
        self.assertEqual(ds_a1.inverse_dop_peer_tokens, ["bob_tok", "carol_tok", "global_extra_peer"])
        self.assertEqual(ds_b.inverse_dop_peer_tokens, ["alice_tok", "alice_extra_tok", "carol_tok", "global_extra_peer"])
        # Explicit dataset-level override ignores auto peers
        self.assertEqual(ds_c.inverse_dop_peer_tokens, ["manual_peer"])
        self.assertEqual(ds_reg.inverse_dop_peer_tokens, [])
        self.assertFalse(ds_reg.inverse_dop)

        # Verify BaseSDTrainProcess.__init__ preserves per-dataset diff_output_preservation_class
        # and does not overwrite with global fallback or taint reg datasets.
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = _create_folder(os.path.join(tmpdir, "a"), "a", 1)
            dir_b = _create_folder(os.path.join(tmpdir, "b"), "b", 1)
            dir_r = _create_folder(os.path.join(tmpdir, "r"), "r", 1)
            cfg = _make_trainer_config(
                out_dir=os.path.join(tmpdir, "out"),
                datasets_raw=[
                    {"folder_path": dir_a, "trigger_word": "chr_alice", "diff_output_preservation_class": "woman"},
                    {"folder_path": dir_b, "default_caption": "chr_bob"},
                    {"folder_path": dir_r, "default_caption": "photo", "is_reg": True},
                ],
                train_overrides={
                    "diff_output_preservation": False,
                    "diff_output_preservation_class": "person",
                    "inverse_dop": True,
                    "inverse_dop_teacher_source": "base",
                },
            )
            proc = BaseSDTrainProcess(0, _make_mock_job("test_job", cfg), cfg["config"]["process"][0])
            self.assertEqual(proc.dataset_configs[0].diff_output_preservation_class, "woman")
            self.assertFalse(proc.dataset_configs[0].diff_output_preservation)
            self.assertEqual(proc.dataset_configs[1].diff_output_preservation_class, "person")
            self.assertEqual(proc.dataset_configs[1].concept_token, "chr_bob")
            self.assertFalse(proc.dataset_configs[2].diff_output_preservation)
            self.assertEqual(proc.dataset_configs[2].diff_output_preservation_class, "")

    def test_02_inverse_dop_config_validation_guards(self):
        base_ds = [
            DatasetConfig(folder_path="/tmp/a", trigger_word="tok_a"),
            DatasetConfig(folder_path="/tmp/b", trigger_word="tok_b"),
        ]
        model_cfg = ModelConfig(name_or_path="Qwen/Qwen-Image", arch="qwen_image")
        save_cfg = SaveConfig(dtype="float16")

        # Valid orthogonal_delta with margin=0.0 succeeds
        ok_ortho = TrainConfig(
            inverse_dop=True,
            inverse_dop_mode="orthogonal_delta",
            inverse_dop_margin=0.0,
            inverse_dop_teacher_source="base",
        )
        validate_configs(ok_ortho, model_cfg, save_cfg, [DatasetConfig(folder_path="/tmp/a", trigger_word="tok_a"), DatasetConfig(folder_path="/tmp/b", trigger_word="tok_b")])

        # Invalid teacher / mode / numeric bounds
        with self.assertRaises(ValueError):
            validate_configs(
                TrainConfig(inverse_dop=True, inverse_dop_teacher_source="ema", ema_config={"use_ema": False}),
                model_cfg,
                save_cfg,
                base_ds,
            )
        with self.assertRaises(ValueError):
            validate_configs(
                TrainConfig(inverse_dop=True, inverse_dop_teacher_source="lora", inverse_dop_preserve_negative=True),
                model_cfg,
                save_cfg,
                base_ds,
            )
        with self.assertRaises(ValueError):
            validate_configs(
                TrainConfig(inverse_dop=True, train_text_encoder=True, inverse_dop_teacher_source="base"),
                model_cfg,
                save_cfg,
                base_ds,
            )
        with self.assertRaises(ValueError):
            validate_configs(
                TrainConfig(inverse_dop=True, inverse_dop_mode="margin_repulsion", inverse_dop_margin=0.0, inverse_dop_teacher_source="base"),
                model_cfg,
                save_cfg,
                base_ds,
            )
        with self.assertRaises(ValueError):
            validate_configs(
                TrainConfig(inverse_dop=True, inverse_dop_mode="orthogonal_delta", inverse_dop_margin=1.0, inverse_dop_teacher_source="base"),
                model_cfg,
                save_cfg,
                base_ds,
            )
        with self.assertRaises(ValueError):
            validate_configs(
                TrainConfig(inverse_dop=True, inverse_dop_mode="bad_mode", inverse_dop_teacher_source="base"),
                model_cfg,
                save_cfg,
                base_ds,
            )
        with self.assertRaises(ValueError):
            validate_configs(
                TrainConfig(inverse_dop=True, inverse_dop_teacher_source="bad_teacher"),
                model_cfg,
                save_cfg,
                base_ds,
            )
        with self.assertRaises(ValueError):
            # Only one dataset and no explicit peer tokens -> no peers resolved
            validate_configs(
                TrainConfig(inverse_dop=True, inverse_dop_teacher_source="base"),
                model_cfg,
                save_cfg,
                [DatasetConfig(folder_path="/tmp/solo", trigger_word="tok_a")],
            )

        # SDTrainer rejects inverse_dop without a network
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = _create_folder(os.path.join(tmpdir, "a"), "a", 1)
            dir_b = _create_folder(os.path.join(tmpdir, "b"), "b", 1)
            cfg = _make_trainer_config(
                out_dir=os.path.join(tmpdir, "out"),
                datasets_raw=[
                    {"folder_path": dir_a, "trigger_word": "tok_a"},
                    {"folder_path": dir_b, "trigger_word": "tok_b"},
                ],
                train_overrides={"inverse_dop": True, "inverse_dop_teacher_source": "base"},
            )
            cfg["config"]["process"][0]["network"] = None
            with self.assertRaises(ValueError):
                SDTrainer(0, _make_mock_job("no_net_job", cfg), cfg["config"]["process"][0])

    def test_03_bounded_inverse_dop_gradients_margins_and_200_step_sgd(self):
        torch.manual_seed(42)
        anchor = torch.zeros((2, 4, 8, 8))
        neg = torch.ones((2, 4, 8, 8)) * 0.5

        for mode, margin in (
            ("margin_repulsion", 0.35),
            ("orthogonal_delta", 0.1),
            ("negative_guidance_target", 0.3),
        ):
            # Position delta_pos between anchor and neg so all modes push strictly away from neg
            pos = (0.8 * neg.clone() + 0.02 * torch.randn_like(neg)).requires_grad_(True)
            loss, diag = compute_inverse_dop_loss(pos, neg, anchor, mode=mode, margin=margin, min_delta_norm=0.05)
            self.assertGreater(loss.item(), 0.0)
            loss.backward()
            update_vec = -pos.grad.detach()
            dot_with_neg = (update_vec * (neg - anchor)).mean().item()
            self.assertLess(dot_with_neg, 0.0, msg=f"{mode} did not push pos away from neg")
            pos_next = pos.detach() + 0.1 * update_vec
            if mode == "orthogonal_delta":
                new_cos = ((pos_next - anchor) * (neg - anchor)).mean() / (
                    (pos_next - anchor).pow(2).mean().sqrt() * (neg - anchor).pow(2).mean().sqrt()
                )
                self.assertLess(float(new_cos.item()), diag["inverse_dop/cosine_to_neg"])
            else:
                new_dist = float((pos_next - neg).pow(2).mean().sqrt().item())
                self.assertGreater(new_dist, diag["inverse_dop/dist_to_neg"])

            # Past margin -> exact zero loss and zero grad
            if mode == "margin_repulsion":
                far_pos = (neg + 1.0).detach().requires_grad_(True)
                l_far, _ = compute_inverse_dop_loss(far_pos, neg, anchor, mode=mode, margin=0.35, min_delta_norm=0.05)
                self.assertAlmostEqual(l_far.item(), 0.0, places=7)
                l_far.backward()
                self.assertEqual(float(far_pos.grad.abs().sum().item()), 0.0)
            elif mode == "orthogonal_delta":
                ortho_neg = torch.cat([torch.ones((2, 2, 8, 8)), torch.zeros((2, 2, 8, 8))], dim=1)
                ortho_pos = torch.cat([torch.zeros((2, 2, 8, 8)), torch.ones((2, 2, 8, 8))], dim=1).requires_grad_(True)
                l_far, _ = compute_inverse_dop_loss(ortho_pos, ortho_neg, anchor, mode=mode, margin=0.05, min_delta_norm=0.05)
                self.assertAlmostEqual(l_far.item(), 0.0, places=7)
                l_far.backward()
                self.assertEqual(float(ortho_pos.grad.abs().sum().item()), 0.0)

            # Cold peer (neg_rms < min_delta_norm) -> exact zero loss and zero grad
            tiny_neg = torch.ones_like(neg) * 0.005
            pos_tiny = neg.clone().requires_grad_(True)
            l_tiny, d_tiny = compute_inverse_dop_loss(pos_tiny, tiny_neg, anchor, mode=mode, margin=margin, min_delta_norm=0.05)
            self.assertEqual(d_tiny["inverse_dop/active_fraction"], 0.0)
            self.assertAlmostEqual(l_tiny.item(), 0.0, places=7)
            l_tiny.backward()
            self.assertEqual(float(pos_tiny.grad.abs().sum().item()), 0.0)

            # 200-step SGD optimization stays strictly bounded and finite
            opt_param = (neg.clone() + 0.05 * torch.randn_like(neg)).requires_grad_(True)
            opt = torch.optim.SGD([opt_param], lr=12.0)
            losses = []
            for _ in range(200):
                opt.zero_grad()
                step_loss, _ = compute_inverse_dop_loss(
                    opt_param, neg, anchor, mode=mode, margin=margin, min_delta_norm=0.05
                )
                self.assertTrue(torch.isfinite(step_loss))
                losses.append(float(step_loss.item()))
                step_loss.backward()
                opt.step()
            self.assertLess(losses[-1], losses[0] * 0.1 + 1e-5)
            self.assertLess(float(opt_param.abs().max().item()), 5.0)

    def test_04_cross_resolution_invariance_and_class_anchor_modes(self):
        torch.manual_seed(7)
        base_pos = torch.tensor([[0.6, -0.2, 0.4, 0.1], [0.2, 0.5, -0.1, 0.3]])
        base_neg = torch.tensor([[0.5, -0.1, 0.35, 0.05], [0.15, 0.45, -0.05, 0.25]])
        base_anc = torch.tensor([[0.1, 0.0, 0.05, 0.0], [0.05, 0.1, 0.0, 0.05]])

        pos_32 = base_pos.view(2, 4, 1, 1).expand(2, 4, 32, 32).clone().requires_grad_(True)
        neg_32 = base_neg.view(2, 4, 1, 1).expand(2, 4, 32, 32).clone().requires_grad_(True)
        anc_32 = base_anc.view(2, 4, 1, 1).expand(2, 4, 32, 32).clone().requires_grad_(True)

        pos_64 = base_pos.view(2, 4, 1, 1).expand(2, 4, 64, 64).clone().requires_grad_(True)
        neg_64 = base_neg.view(2, 4, 1, 1).expand(2, 4, 64, 64).clone()
        anc_64 = base_anc.view(2, 4, 1, 1).expand(2, 4, 64, 64).clone()

        pos_5d = base_pos.view(2, 4, 1, 1, 1).expand(2, 4, 2, 16, 16).clone().requires_grad_(True)
        neg_5d = base_neg.view(2, 4, 1, 1, 1).expand(2, 4, 2, 16, 16).clone()
        anc_5d = base_anc.view(2, 4, 1, 1, 1).expand(2, 4, 2, 16, 16).clone()

        for mode in ("margin_repulsion", "orthogonal_delta", "negative_guidance_target"):
            pos_32.grad = None
            neg_32.grad = None
            anc_32.grad = None
            pos_64.grad = None
            pos_5d.grad = None

            l32, d32 = compute_inverse_dop_loss(pos_32, neg_32, anc_32, mode=mode, margin=0.25)
            l64, d64 = compute_inverse_dop_loss(pos_64, neg_64, anc_64, mode=mode, margin=0.25)
            l5d, d5d = compute_inverse_dop_loss(pos_5d, neg_5d, anc_5d, mode=mode, margin=0.25)

            self.assertAlmostEqual(l32.item(), l64.item(), places=5)
            self.assertAlmostEqual(l32.item(), l5d.item(), places=5)
            self.assertAlmostEqual(d32["inverse_dop/cosine_to_neg"], d64["inverse_dop/cosine_to_neg"], places=5)
            self.assertAlmostEqual(d32["inverse_dop/dist_to_neg"], d5d["inverse_dop/dist_to_neg"], places=5)

            # Teacher and anchor predictions must NEVER receive gradients even if requires_grad=True
            l32.backward()
            l64.backward()
            self.assertIsNotNone(pos_32.grad)
            self.assertIsNone(neg_32.grad)
            self.assertIsNone(anc_32.grad)

        # Classless (anchor_pred=None) vs shared parent class (anchor_pred supplied)
        raw_loss, raw_diag = compute_inverse_dop_loss(
            base_pos.view(2, 4, 1, 1),
            base_neg.view(2, 4, 1, 1),
            anchor_pred=None,
            mode="margin_repulsion",
            margin=0.25,
        )
        anc_loss, anc_diag = compute_inverse_dop_loss(
            base_pos.view(2, 4, 1, 1),
            base_neg.view(2, 4, 1, 1),
            anchor_pred=base_anc.view(2, 4, 1, 1),
            mode="margin_repulsion",
            margin=0.25,
        )
        # Same delta vector cancels anchor in diff_rms, whereas neg_rms differs when anchor shifts peer delta norm
        self.assertNotAlmostEqual(raw_diag["inverse_dop/peer_delta_norm"], anc_diag["inverse_dop/peer_delta_norm"], places=3)
        self.assertAlmostEqual(raw_loss.item(), anc_loss.item(), places=5)

    def test_05_teacher_sources_autograd_isolation_and_bit_exact_restoration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = _create_folder(os.path.join(tmpdir, "a"), "a", 1)
            dir_b = _create_folder(os.path.join(tmpdir, "b"), "b", 1)
            cfg = _make_trainer_config(
                out_dir=os.path.join(tmpdir, "out"),
                datasets_raw=[
                    {"folder_path": dir_a, "trigger_word": "chr_alice"},
                    {"folder_path": dir_b, "trigger_word": "chr_bob"},
                ],
                train_overrides={
                    "inverse_dop": True,
                    "inverse_dop_teacher_source": "ema",
                    "ema_config": {"use_ema": True, "ema_decay": 0.5},
                },
            )
            trainer = SDTrainer(0, _make_mock_job("teacher_test", cfg), cfg["config"]["process"][0])
            mock_sd = _MockAdvancedSD(dim=4)
            net = _MockLoRALayer(dim=4)
            mock_sd.network = net
            trainer.sd = mock_sd
            trainer.network = net
            trainer.params = [{"params": [net.weight], "lr": 1e-2}]

            # Snapshot at weight=0.1*I, EMA shadow around 0.25*I, active LoRA=0.9*I
            with torch.no_grad():
                net.weight.copy_(torch.eye(4) * 0.1)
            trainer.inverse_dop_state.snapshot.update([net.weight], step=5)
            trainer.ema = ExponentialMovingAverage([net.weight], decay=0.5)
            with torch.no_grad():
                net.weight.copy_(torch.eye(4) * 0.4)
            trainer.ema.update()
            with torch.no_grad():
                net.weight.copy_(torch.eye(4) * 0.9)

            before_bytes = net.weight.detach().clone()
            latents = torch.ones((1, 4, 2, 2))
            timesteps = torch.tensor([500.0])
            peer_embeds = mock_sd.encode_prompt("chr_bob portrait")
            dummy_batch = DataLoaderBatchDTO.__new__(DataLoaderBatchDTO)
            dummy_batch.file_items = []

            outputs = {}
            with net:
                for src in ("base", "lora", "ema", "periodic_snapshot"):
                    trainer.train_config.inverse_dop_teacher_source = src
                    pred = trainer._predict_inverse_dop_teacher(
                        noisy_latents=latents,
                        timesteps=timesteps,
                        peer_embeds=peer_embeds,
                        unconditional_embeds=None,
                        batch=dummy_batch,
                        pred_kwargs={},
                        dtype=torch.float32,
                    )
                    self.assertIsNotNone(pred)
                    self.assertFalse(pred.requires_grad)
                    self.assertTrue(torch.equal(net.weight, before_bytes), msg=f"Weights drifted after {src}")
                    if src == "ema":
                        self.assertIsNone(trainer.ema.collected_params)
                    outputs[src] = pred

                # Verify teacher source weight differences produced distinct predictions
                self.assertFalse(torch.allclose(outputs["base"], outputs["lora"]))
                self.assertFalse(torch.allclose(outputs["ema"], outputs["periodic_snapshot"]))

                # Verify primary forward + backward after teacher pass has intact autograd graph
                pos_embeds = mock_sd.encode_prompt("chr_alice portrait")
                pos_pred = trainer.predict_noise(
                    noisy_latents=latents,
                    timesteps=timesteps,
                    conditional_embeds=pos_embeds,
                    batch=dummy_batch,
                )
                loss, _ = compute_inverse_dop_loss(pos_pred, outputs["ema"], mode="margin_repulsion", margin=2.0)
                loss.backward()
                self.assertIsNotNone(net.weight.grad)
                self.assertTrue(torch.isfinite(net.weight.grad).all())

    def test_06_cached_advanced_prompt_embeds_and_windows_handle_closure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = _create_folder(
                os.path.join(tmpdir, "alice"),
                "alice",
                2,
                caption_fn=lambda i: f"chr_alice smiling scene {i}",
            )
            dir_b = _create_folder(
                os.path.join(tmpdir, "bob"),
                "bob",
                2,
                caption_fn=lambda i: f"chr_bob smiling scene {i}",
            )
            ds_a = DatasetConfig(
                folder_path=dir_a,
                trigger_word="chr_alice",
                diff_output_preservation=True,
                diff_output_preservation_class="woman",
                cache_latents=False,
                cache_text_embeddings=True,
                caption_dropout_rate=0.0,
                resolution=64,
            )
            ds_b = DatasetConfig(
                folder_path=dir_b,
                trigger_word="chr_bob",
                diff_output_preservation=True,
                diff_output_preservation_class="man",
                cache_latents=False,
                cache_text_embeddings=True,
                caption_dropout_rate=0.0,
                resolution=64,
            )
            train_cfg = TrainConfig(
                batch_size=2,
                pool_datasets=False,
                inverse_dop=True,
                inverse_dop_teacher_source="base",
                diff_output_preservation=True,
                diff_output_preservation_class="person",
            )
            resolve_dataset_peer_tokens([ds_a, ds_b], train_cfg)

            mock_sd = _MockAdvancedSD(dim=4)
            dl = get_dataloader_from_datasets([ds_a, ds_b], batch_size=2, sd=mock_sd, pool_datasets=False)
            dataset_a: AiToolkitDataset = dl.dataset.datasets[0]
            fi0 = dataset_a.file_list[0]

            te_path = fi0.get_text_embedding_path()
            dop_path = fi0.get_dop_text_embedding_path()
            peer_path = fi0.get_inverse_dop_text_embedding_path("chr_bob")
            self.assertTrue(os.path.exists(te_path))
            self.assertTrue(os.path.exists(dop_path))
            self.assertTrue(os.path.exists(peer_path))
            self.assertNotEqual(te_path, dop_path)
            self.assertNotEqual(te_path, peer_path)

            def _assert_owned_and_unmapped(tensors, file_path: str):
                for t in tensors:
                    self.assertTrue(
                        t.untyped_storage().resizable(),
                        msg=f"Tensor loaded from {file_path} is still backed by read-only safetensors mmap storage",
                    )
                if os.path.exists("/proc/self/maps"):
                    norm_path = os.path.realpath(file_path)
                    base_name = os.path.basename(file_path)
                    with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as f:
                        proc_maps = f.read()
                    self.assertNotIn(norm_path, proc_maps)
                    self.assertNotIn(base_name, proc_maps)

            # Verify frozen_dtype_keys survive safetensors save/load and dtype conversion
            loaded = PromptEmbeds.load(peer_path)
            self.assertIsInstance(loaded, AdvancedPromptEmbeds)
            self.assertIn("attention_mask", loaded.frozen_dtype_keys)
            self.assertIn("image_slot_mask", loaded.frozen_dtype_keys)
            _assert_owned_and_unmapped(
                list(loaded.text_embeds) + list(loaded.attention_mask) + list(loaded.image_slot_mask),
                peer_path,
            )
            casted = loaded.to(torch.device("cpu"), dtype=torch.bfloat16)
            self.assertEqual(casted.text_embeds[0].dtype, torch.bfloat16)
            self.assertEqual(casted.attention_mask[0].dtype, torch.int64)
            self.assertEqual(casted.image_slot_mask[0].dtype, torch.int32)

            # Verify safetensors file handle closed deterministically (Windows rename + delete proof)
            tmp_rename = f"{peer_path}.win_check"
            os.replace(peer_path, tmp_rename)
            os.replace(tmp_rename, peer_path)

            # Collate a batch from dataset_a and confirm preloaded + missing-peer fallback
            fi1 = dataset_a.file_list[1]
            fi0.tensor = torch.zeros((3, 64, 64), dtype=torch.float32)
            fi1.tensor = torch.zeros((3, 64, 64), dtype=torch.float32)
            fi0.load_prompt_embedding()
            fi1.load_prompt_embedding()
            batch = DataLoaderBatchDTO(file_items=[fi0, fi1])
            cached_bob = batch.get_inverse_dop_prompt_embeds(["chr_bob", "chr_bob"])
            self.assertIsInstance(cached_bob, AdvancedPromptEmbeds)
            self.assertEqual(len(cached_bob.text_embeds), 2)
            # Item-indexed lookup works for single_item_batching
            single_bob = batch.get_inverse_dop_prompt_embeds(["chr_bob"], item_indices=[1])
            self.assertIsNotNone(single_bob)
            self.assertEqual(len(single_bob.text_embeds), 1)
            # Missing peer returns None cleanly so caller can fall back to static/live encoding
            self.assertIsNone(batch.get_inverse_dop_prompt_embeds(["unseen_peer", "unseen_peer"]))

            # Immediate delete while loaded AdvancedPromptEmbeds stays alive and readable
            copy_path = os.path.join(tmpdir, "temp_peer.safetensors")
            loaded.save(copy_path)
            reloaded = PromptEmbeds.load(copy_path)
            self.assertIsNotNone(reloaded)
            _assert_owned_and_unmapped(
                list(reloaded.text_embeds) + list(reloaded.attention_mask) + list(reloaded.image_slot_mask),
                copy_path,
            )
            os.remove(copy_path)
            self.assertFalse(os.path.exists(copy_path))
            # Tensors remain readable with expected values after backing file deletion
            self.assertTrue(torch.equal(reloaded.text_embeds[0], loaded.text_embeds[0]))
            self.assertEqual(int(reloaded.attention_mask[0].sum().item()), 3)

            # Same owned-storage and live-object immediate rename+delete regression for standard PromptEmbeds
            std_path = os.path.join(tmpdir, "temp_std_prompt.safetensors")
            std_pe = PromptEmbeds(
                (
                    torch.randn((1, 4, 8), dtype=torch.float32),
                    torch.randn((1, 8), dtype=torch.float32),
                ),
                attention_mask=torch.tensor([[1, 1, 1, 0]], dtype=torch.int64),
            )
            std_pe.save(std_path)
            std_reloaded = PromptEmbeds.load(std_path)
            _assert_owned_and_unmapped(
                [std_reloaded.text_embeds, std_reloaded.pooled_embeds, std_reloaded.attention_mask],
                std_path,
            )
            std_tmp = f"{std_path}.renamed"
            os.replace(std_path, std_tmp)
            os.remove(std_tmp)
            self.assertFalse(os.path.exists(std_tmp))
            self.assertTrue(torch.allclose(std_reloaded.text_embeds, std_pe.text_embeds))
            self.assertTrue(torch.allclose(std_reloaded.pooled_embeds, std_pe.pooled_embeds))
            self.assertTrue(torch.equal(std_reloaded.attention_mask, std_pe.attention_mask))

            batch.cleanup()

    def test_07_end_to_end_sd_trainer_accumulation_reuse_gating_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = _create_folder(
                os.path.join(tmpdir, "alice"),
                "alice",
                2,
                caption_fn=lambda i: f"chr_alice photo {i}",
            )
            dir_b = _create_folder(
                os.path.join(tmpdir, "bob"),
                "bob",
                2,
                caption_fn=lambda i: f"chr_bob photo {i}",
            )
            cfg = _make_trainer_config(
                out_dir=os.path.join(tmpdir, "out"),
                datasets_raw=[
                    {
                        "folder_path": dir_a,
                        "trigger_word": "chr_alice",
                        "diff_output_preservation_class": "woman",
                        "cache_latents_to_disk": False,
                        "resolution": 64,
                        "rotation": {"enabled": True, "shard_size": 1},
                    },
                    {
                        "folder_path": dir_b,
                        "trigger_word": "chr_bob",
                        "diff_output_preservation_class": "man",
                        "cache_latents_to_disk": False,
                        "resolution": 64,
                        "rotation": {"enabled": True, "shard_size": 1},
                    },
                ],
                train_overrides={
                    "batch_size": 1,
                    "steps": 10,
                    "cache_text_embeddings": False,
                    "unload_text_encoder": False,
                    "diff_output_preservation": True,
                    "diff_output_preservation_class": "person",
                    "diff_output_preservation_multiplier": 0.5,
                    "inverse_dop": True,
                    "inverse_dop_mode": "margin_repulsion",
                    "inverse_dop_multiplier": 1.0,
                    "inverse_dop_margin": 0.5,
                    "inverse_dop_min_delta_norm": 0.01,
                    "inverse_dop_teacher_source": "base",
                    "inverse_dop_start_step": 2,
                    "inverse_dop_peer_min_steps": 1,
                    "inverse_dop_preserve_negative": True,
                    "inverse_dop_preserve_multiplier": 0.5,
                    "inverse_dop_preserve_prob": 1.0,
                    "linear_timesteps": False,
                },
            )
            trainer = SDTrainer(0, _make_mock_job("e2e_inv_dop", cfg), cfg["config"]["process"][0])
            trainer.assistant_adapter = None
            mock_sd = _MockAdvancedSD(dim=4, with_assistant_lora=True)
            net = _MockLoRALayer(dim=4)
            mock_sd.network = net
            trainer.sd = mock_sd
            trainer.network = net
            trainer.accelerator = Accelerator(cpu=True)
            trainer.params = [{"params": [net.weight], "lr": 1e-2}]
            trainer.optimizer = torch.optim.SGD(trainer.params, lr=1e-2)
            trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda s: 1.0)
            # Attach rotation controller so Phase 2 pure reconstruction records are populated
            trainer.data_loader = get_dataloader_from_datasets(
                trainer.datasets, batch_size=1, sd=mock_sd, pool_datasets=False
            )
            trainer.dataset_rotation_controller = trainer.data_loader.rotation_controller

            prior_call_count = 0
            orig_get_prior = trainer.get_prior_prediction

            def _counting_prior(*args, **kwargs):
                nonlocal prior_call_count
                prior_call_count += 1
                return orig_get_prior(*args, **kwargs)

            trainer.get_prior_prediction = _counting_prior

            ds_a = trainer.dataset_configs[0]
            ds_b = trainer.dataset_configs[1]
            fi_a = SimpleNamespace(
                path="alice_00.png",
                is_reg=False,
                prior_reg=False,
                trigger_word="chr_alice",
                concept_token="chr_alice",
                caption="chr_alice photo 0",
                caption_short=None,
                caption_dop="woman photo 0",
                dataset_config=ds_a,
                rotation_dataset_id=ds_a.rotation_dataset_id,
                rotation_shard_idx=0,
                te_padding_side="right",
                dop_prompt_embeds=None,
                dopsd_prompt_embeds=None,
                dopsd_self_ref=False,
                inverse_dop_prompt_embeds_by_peer={},
                prompt_embeds=None,
                mask_tensor=None,
                unconditional_tensor=None,
                unaugmented_tensor=None,
                control_tensor=None,
                control_tensor_list=None,
                clip_image_tensor=None,
                clip_image_embeds=None,
                clip_image_embeds_unconditional=None,
                audio_tensor=None,
                loss_multiplier=1.0,
                network_weight=1.0,
                tensor=None,
                latents=torch.ones((4, 2, 2), dtype=torch.float32),
            )
            fi_b = SimpleNamespace(**{**fi_a.__dict__, "path": "bob_00.png", "trigger_word": "chr_bob", "concept_token": "chr_bob", "caption": "chr_bob photo 0", "caption_dop": "man photo 0", "dataset_config": ds_b, "rotation_dataset_id": ds_b.rotation_dataset_id})

            def _make_batch(fi):
                b = DataLoaderBatchDTO.__new__(DataLoaderBatchDTO)
                b.file_items = [fi]
                b.tensor = None
                b._tensor = None
                b._tensor_uint8 = None
                b._latents = fi.latents.unsqueeze(0).clone()
                b.control_tensor = None
                b.control_tensor_list = None
                b.clip_image_tensor = None
                b.mask_tensor = None
                b.unconditional_tensor = None
                b.unconditional_latents = None
                b.unaugmented_tensor = None
                b.prompt_embeds = None
                b.dop_prompt_embeds = None
                b.dopsd_prompt_embeds = None
                b.dopsd_teacher_pass = False
                b.inverse_dop_embed_paths = [{}]
                b.inverse_dop_prompt_embeds_by_peer = {}
                b.clip_image_embeds = None
                b.clip_image_embeds_unconditional = None
                b.loss_multiplier_list = [1.0]
                b.network_weight_list = [1.0]
                b.audio_tensor = None
                b.is_latents_cached = True
                return b

            # Step 0: before inverse_dop_start_step and before peer concept step recorded
            trainer.step_num = 0
            trainer.additional_logs = {}
            trainer._pending_rotation_loss_records = []
            trainer.train_single_accumulation(_make_batch(fi_a))
            self.assertNotIn("loss/inverse_dop", trainer.additional_logs)
            self.assertNotIn("loss/inverse_dop_preserve", trainer.additional_logs)
            self.assertEqual(prior_call_count, 1)  # DOP computed once

            # Record bob concept step so bob becomes a ready peer; step reaches inverse_dop_start_step
            trainer.inverse_dop_state.record_concept_step([_make_batch(fi_b)])
            trainer.step_num = 2
            prior_call_count = 0
            mock_sd.teacher_assistant_lora_states.clear()
            trainer.additional_logs = {}
            trainer._pending_rotation_loss_records = []
            net.weight.grad = None

            trainer.train_single_accumulation(_make_batch(fi_a))
            # Prior pred was computed ONCE and shared by DOP + Inverse DOP
            self.assertEqual(prior_call_count, 1)
            self.assertIn("loss/inverse_dop", trainer.additional_logs)
            self.assertIn("loss/inverse_dop_preserve", trainer.additional_logs)
            # assistant_lora stayed active even when teacher_source='base' disabled self.network
            self.assertTrue(len(mock_sd.teacher_assistant_lora_states) > 0)
            self.assertTrue(all(mock_sd.teacher_assistant_lora_states))
            # Gradient from backward + isolated preserve_negative backward is valid and finite
            self.assertIsNotNone(net.weight.grad)
            self.assertTrue(torch.isfinite(net.weight.grad).all())
            self.assertGreater(float(net.weight.grad.abs().sum().item()), 0.0)
            baseline_rot_loss = trainer._pending_rotation_loss_records[0]["raw_loss"]

            # Phase 2 purity: cranking inverse_dop_multiplier and preserve_multiplier to 100.0
            # must NOT alter _pending_rotation_loss_records!
            trainer.train_config.inverse_dop_multiplier = 100.0
            trainer.train_config.inverse_dop_preserve_multiplier = 100.0
            trainer._pending_rotation_loss_records = []
            net.weight.grad = None
            trainer.train_single_accumulation(_make_batch(fi_a))
            self.assertAlmostEqual(
                trainer._pending_rotation_loss_records[0]["raw_loss"],
                baseline_rot_loss,
                places=5,
            )

            # Checkpoint metadata persistence roundtrip
            info = trainer.get_training_info()
            self.assertIn("inverse_dop", info)
            restored_state = InverseDOPState()
            restored_state.load_state_dict(info["inverse_dop"])
            self.assertEqual(restored_state.concept_steps.get("chr_bob"), 1)

    def test_08_sd15_arch_normalization(self):
        cfg_sd15 = ModelConfig(
            name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5",
            arch="sd15",
        )
        cfg_sd1_5 = ModelConfig(
            name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5",
            arch="sd1.5",
        )
        cfg_sd15_tagged = ModelConfig(
            name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5",
            arch="sd15:base",
        )
        self.assertEqual(cfg_sd15.arch, "sd1")
        self.assertEqual(cfg_sd1_5.arch, "sd1")
        self.assertEqual(cfg_sd15_tagged.arch, "sd1")
        self.assertIs(get_model_class(cfg_sd15), StableDiffusion)
        self.assertEqual(get_arch_entry("sd15")["sample"]["width"], 512)
        self.assertEqual(get_arch_entry("sd1.5")["sample"]["height"], 512)
        self.assertEqual(preview_info("sd15")["format"], "SD15")
        self.assertEqual(preview_info("sd1.5")["format"], "SD15")


if __name__ == "__main__":
    unittest.main()
