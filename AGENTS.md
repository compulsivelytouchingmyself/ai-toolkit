# AGENTS.md — Contributor & Agent Guide

Guidelines, architecture map, and hard engineering invariants for agents and developers working in this experimental fork of `ostris/ai-toolkit`.

---

## 1. Fork Scope & Research Mission

This fork extends AI Toolkit for **multi-concept disentangled LoRA training**—holding multiple distinct characters, styles, objects, or physiological traits in a single LoRA without concept bleed or base-class collapse.

- **Primary cloud-compute target:** `Qwen-Image-2.1` (Base and Turbo, `arch: "qwen_image_2"`), while keeping all trainer/dataloader enhancements architecture-agnostic across `SDTrainer` models.
- **Core experimental additions (tracked in [`TODO.md`](./TODO.md)):**
  1. Loss-triggered dataset rotation (`dataset_rotation`) inside a single continuous job.
  2. Per-dataset concept token resolution (`trigger_word` -> `default_caption` fallback -> global `trigger_word`) and per-dataset `diff_output_preservation_class`.
  3. Bounded, peer-aware Inverse DOP (`inverse_dop`) with optional peer anti-bleed preservation.

---

## 2. Codebase Architecture Map

### Existing Upstream Modules (Verified Paths)
| Path | Responsibility |
| :--- | :--- |
| `run.py` | CLI entrypoint (`python run.py config.yaml`) loading jobs and running `BaseJob`. |
| `toolkit/config_modules.py` | Config dataclasses (`TrainConfig`, `DatasetConfig`, `ModelConfig`), `preprocess_dataset_raw_config()`, and `validate_configs()`. |
| `toolkit/data_loader.py` | `AiToolkitDataset`, `get_dataloader_from_datasets()`, `trigger_dataloader_setup_epoch()`, and `get_dataloader_datasets()`. |
| `toolkit/dataloader_mixins.py` | Image/video/latent/text-embed caching mixins, caption loading (`load_caption`, `caption_dop`), and batch disk caching. |
| `toolkit/lazy_file_list.py` | Lazy item list and deterministic cache path computation for latents, normal text embeds, DOP embeds, and blank embeds. |
| `toolkit/data_transfer_object/data_loader.py` | `FileItemDTO` and `DataLoaderBatchDTO` carrying tensors, captions, masks, and cached `PromptEmbeds` / `AdvancedPromptEmbeds`. |
| `toolkit/ema.py` | `ExponentialMovingAverage` with `store()`, `restore()`, and `average_parameters()` context manager. |
| `jobs/process/BaseSDTrainProcess.py` | Dataset preprocessing, dataloader setup, main step loop (`run()`), sampling, saving, metadata (`get_training_info()`), and checkpoint resume (`load_training_state_from_metadata()`). |
| `extensions_built_in/sd_trainer/SDTrainer.py` | Single-step forward/backward (`train_single_accumulation()`, `hook_train_loop()`), DOP prior/preservation passes, `calculate_loss()`, and logging (`self.additional_logs`). |
| `extensions_built_in/diffusion_models/qwen_image_2/qwen_image_2.py` | `QwenImage2Model` (`arch = "qwen_image_2"`), `AdvancedPromptEmbeds` encoding/padding, flow-matching target (`noise - batch.latents`), and Turbo `assistant_lora` support. |
| `ui/src/types.ts` | TypeScript interfaces mirroring Python `DatasetConfig`, `TrainConfig`, etc. |
| `ui/src/app/jobs/new/jobConfig.ts` | Web UI default job/dataset JSON config templates and migrations. |
| `ui/src/app/jobs/new/SimpleJob.tsx` | Job creation form components (`Dataset` cards and `Training` / `Regularization` panels). |
| `ui/src/docs.tsx` | Inline tooltip documentation entries keyed by `docKey`. |

### Planned Fork Modules (To Be Added in Phases 1–2)
| Path | Planned Responsibility |
| :--- | :--- |
| `toolkit/dataset_rotation.py` | `DatasetRotationController` (rolling SMA/EMA tracker, triggers, guardrails, serialization) and dataset shard partitioning helpers. |
| `toolkit/inverse_dop.py` | Residual delta isolation, bounded Inverse DOP losses (`orthogonal_delta`, `negative_guidance_target`, `margin_repulsion`), norm gating, and diagnostics. |
| `config/examples/train_lora_qwen_image_21_multichar.yaml` | Reference Qwen-Image-2.1 multi-concept training config. |
| `testing/test_dataset_rotation.py` | Deterministic CPU unit tests for rotation controller, sharding, and resume state. |
| `testing/test_inverse_dop.py` | Deterministic CPU unit tests for token resolution, gradient direction, boundedness, and embedding cache paths. |

---

## 3. Hard Engineering Invariants

Any code change in this repository MUST obey these rules:

1. **Opt-in & Backwards Compatible:**
   All new features (`dataset_rotation`, `inverse_dop`, per-dataset DOP overrides) MUST default to disabled / pass-through so existing upstream YAML configs and Web UI jobs behave identically with zero regressions.
2. **Low Merge Friction with Upstream:**
   Keep new algorithms isolated in `toolkit/dataset_rotation.py` and `toolkit/inverse_dop.py`. Keep edits in `jobs/process/BaseSDTrainProcess.py` and `extensions_built_in/sd_trainer/SDTrainer.py` small, localized, and cleanly guarded.
3. **Never Use Unbounded Negative MSE:**
   Never apply raw negative MSE (`-1.0 * F.mse_loss(...)`) for concept exclusion; it is concave and unbounded below (`-> -inf`), causing weight divergence and NaNs. Always use bounded/convex losses (`orthogonal_delta`, `negative_guidance_target`, or `margin_repulsion`) with cold-start norm gating (`inverse_dop_min_delta_norm`).
4. **Qwen-Image-2.1 Constraints Are First-Class:**
   - `unload_text_encoder` is disabled in the UI for `qwen_image_2`; `cache_text_embeddings: true` is the primary low-VRAM path. Any new prompt variant (DOP, Inverse DOP peer captions) MUST support disk caching of `AdvancedPromptEmbeds` (preserving `text_embeds`, `attention_mask`, and `image_slot_mask` via `frozen_dtype_keys`).
   - Reuse the base prior pass and primary `noise_pred` already computed by DOP to minimize extra DiT passes and keep activation VRAM flat.
   - When `dataset_rotation` manages multiple `DataLoader`s, force `persistent_workers=False` so OS worker processes do not multiply across shards.
   - Respect `assistant_lora` on `qwen_image_2:turbo`: toggling `self.network.is_active = False` disables only the trained LoRA while leaving the base/turbo model intact.
5. **Group Before Resolution Expansion:**
   In `toolkit/config_modules.py`, stamp `rotation_group` inside `preprocess_dataset_raw_config()` **before** splitting `resolution: [512, 768, 1024]` into separate `DatasetConfig` instances, so multi-resolution buckets of the same dataset remain in one logical rotation group.
6. **Clean Rotation Loss Accounting:**
   Exclude regularization steps (`is_reg_step`) and OOM-skipped steps (`did_oom`) from dataset rotation loss history and residency step counters. When DOP or preservation is active, feed the pure dataset reconstruction loss (`loss/normal`)—not the combined preservation sum—into the rotation tracker.
7. **Keep Python & Web UI Schemas Synchronized:**
   Whenever config keys are added or renamed in `toolkit/config_modules.py`, update `ui/src/types.ts`, `ui/src/app/jobs/new/jobConfig.ts`, `ui/src/app/jobs/new/SimpleJob.tsx`, and `ui/src/docs.tsx` in sync (handling `diffusion_trainer` vs `sd_trainer` cleanly).

---

## 4. Git Workflow

- `origin`: `compulsivelytouchingmyself/ai-toolkit` (your fork)
- `upstream`: `ostris/ai-toolkit`
- Keep `main` tracking `upstream/main` cleanly; develop experimental features on topic branches (e.g., `exp/adaptive-datasets-and-inverse-dop`).
- **Never** push directly to `upstream` or open pull requests against `ostris/ai-toolkit` unless explicitly requested by the user.

---

## 5. Testing & Verification Conventions

- **Python CPU Unit Tests:** Place fast, deterministic CPU tests (using tiny synthetic `torch.nn.Linear` / mock models and temp directories) in `testing/test_*.py`. Verify new modules without requiring a GPU:
  ```bash
  python3 -m unittest discover -s testing -p "test_dataset_rotation.py" -v
  python3 -m unittest discover -s testing -p "test_inverse_dop.py" -v
  ```
- **Web UI Verification:** Whenever `ui/` files are modified, verify TypeScript types and Next.js build inside `ui/`:
  ```bash
  npx --prefix ui tsc --noEmit
  npm --prefix ui run build
  ```
- **Before Pushing:** Check `git status` and `git diff` to confirm no stray datasets, cached `.pt` / `.safetensors` outputs, or secrets are staged.
