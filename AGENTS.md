# AGENTS.md — Contributor & Agent Guide

Architecture map, traced integration points, hard engineering invariants, and verification rules for agents and developers working in this fork of `ostris/ai-toolkit`.

---

## 1. Fork Scope & Research Mission

This fork develops **reusable, architecture-agnostic diffusion training primitives** for explicitly differentiating closely related concepts inside a single LoRA without destroying their useful shared representations—covering multiple character identities, closely related artistic styles, similar objects, physiological/anatomical traits, and fine-grained visual categories.

- **Initial cloud-compute validation target:** `Qwen-Image-2.1` (Base & Turbo, `arch: "qwen_image_2"`), without locking core rotation or contrastive math to Qwen-specific internals.
- **Implementation order (tracked in [`TODO.md`](./TODO.md)):**
  1. Manual, independent, cache-backed dataset rotation + runtime job command plumbing (Data-Plane Foundation).
  2. Independent per-dataset loss accounting (including early timestep normalization) + automatic rotation triggers.
  3. Per-dataset DOP token migration + bounded multi-concept Inverse DOP.
  4. Job-creation Web UI controls and cloud ablation matrix.

---

## 2. Codebase Architecture Map & Traced Integration Points

### Verified Upstream Modules & Exact Integration Hooks
| Path | Traced Implementation Details |
| :--- | :--- |
| `run.py` | CLI entrypoint (`python run.py config.yaml`) loading jobs and invoking `BaseJob`. |
| `toolkit/config_modules.py` | `TrainConfig`, `DatasetConfig`, `validate_configs()`, and `preprocess_dataset_raw_config()` (lines 1116–1152, which splits path lists and `resolution` lists into per-resolution `DatasetConfig` instances). |
| `toolkit/data_loader.py` | `AiToolkitDataset` (lines 388–799) and `get_dataloader_from_datasets()` (lines 808–929). When `pool_datasets=False` and `buckets=True`, constructs one `AiToolkitDataset` per `DatasetConfig`, wraps them in `ConcatDataset(datasets)`, and creates `DataLoader(..., batch_size=None, shuffle=True, persistent_workers=True if num_workers > 0)`. |
| `toolkit/dataloader_mixins.py` | `BucketsMixin.build_batch_indices()` (lines 243–255; tail-pads buckets `< batch_size` by duplicating items), `BucketsMixin.setup_buckets()` (line 260+), `CaptionMixin`, and latent/text-embed disk caching mixins (`load_caption` / `caption_dop` at lines 451–510). |
| `toolkit/lazy_file_list.py` | `LazyFileList` (lines 86–270): compact array storage + `_resolve_text_embedding_paths()` for normal, DOP, and blank cache keys. |
| `toolkit/data_transfer_object/data_loader.py` | `FileItemDTO` and `DataLoaderBatchDTO` carrying tensors, captions, masks, and cached `PromptEmbeds` / `AdvancedPromptEmbeds`. |
| `toolkit/ema.py` | `ExponentialMovingAverage` with `store()`, `restore()`, and `average_parameters()` context manager (lines 171–245). |
| `jobs/process/BaseSDTrainProcess.py` | Dataset preprocessing (DOP class overwrite at lines 159–163), dataloader creation, main step loop (`run()`), `get_training_info()` (lines 413–418), `load_training_state_from_metadata()` (lines 879–902), and `end_step_hook()` dispatch (line 2835). |
| `extensions_built_in/sd_trainer/SDTrainer.py` | `SDTrainer.__init__()` DOP validation (lines 92–111), `train_single_accumulation()`, and `calculate_loss()`. Inside `calculate_loss()` (lines 1046–1072), `loss` is reduced spatially to `(B,)` at line 1049 (`loss.mean([1,2,3])` / `[1,2,3,4]`), multiplied by `loss_multiplier` at line 1053, and reduced to batch scalar at line 1072—**before** `prior_loss`, DOP preservation, and Inverse DOP terms. |
| `extensions_built_in/sd_trainer/DiffusionTrainer.py` | Runtime SQLite command polling in `end_step_hook()` (lines 382–388): `maybe_save()` / `maybe_sample()` (lines 180–241) reading `save_now` / `sample_now` from `Job`. |
| `extensions_built_in/diffusion_models/qwen_image_2/qwen_image_2.py` | `QwenImage2Model` (`arch = "qwen_image_2"`), `AdvancedPromptEmbeds` (`frozen_dtype_keys`), flow-matching velocity target (`noise - batch.latents`), and Turbo `assistant_lora` support. |
| `ui/prisma/schema.prisma` | SQLite `Job` table (`save_now`, `sample_now` at lines 42–43). |
| `ui/src/components/JobActionBar.tsx` | `<Cog>` gear menu (lines 220–305) calling `saveJobNow` / `sampleJobNow`. |
| `ui/src/utils/jobs.ts` & `ui/src/app/api/jobs/[jobID]/` | Client helpers & Next.js API routes (`save_now`, `sample_now`). |
| `ui/src/types.ts`, `ui/src/app/jobs/new/jobConfig.ts`, `ui/src/app/jobs/new/SimpleJob.tsx`, `ui/src/docs.tsx` | Web UI job-creation schema, defaults (`diffusion_trainer`), form controls, and tooltip docs. |

### Planned Fork Modules
| Path | Planned Responsibility |
| :--- | :--- |
| `toolkit/dataset_rotation.py` | Main-process `RotationAwareSampler`, shard manifest partitioning, `DatasetRotationController`, per-dataset loss tracking, timestep-bin normalization, and checkpoint serialization. |
| `toolkit/inverse_dop.py` | Bounded Inverse DOP loss modes (`margin_repulsion`, `orthogonal_delta`, `negative_guidance_target`), norm gating, and diagnostics. |
| `config/examples/train_lora_qwen_image_21_multichar.yaml` | Reference Qwen-Image-2.1 multi-concept YAML config. |
| `testing/test_dataset_rotation.py` | Deterministic CPU unit tests for shard manifests, `RotationAwareSampler`, `persistent_workers=True`, loss accounting, and resume state. |
| `testing/test_inverse_dop.py` | Deterministic CPU unit tests for token fallback, gradient direction, boundedness, autograd/weight restoration, and embedding caches. |

---

## 3. Hard Engineering Invariants

Any code change in this repository MUST obey every invariant below:

1. **Dataset Rotation Must Never Become a Model-Lifecycle Operation:**
   - **Must preserve:** GPU-resident model weights and quantization state, active LoRA weights, optimizer and momentum state, LR scheduler, EMA state, global `step_num`, job identity/output directory, and all previously computed caches.
   - **Must not require:** stopping or restarting the training job, reloading or requantizing the base model, reconstructing the optimizer, mandatory checkpoint creation, re-encoding cached images/captions, or unnecessary GPU cache purges.
2. **Independent Per-Dataset Rotation Beneath Existing Unpooled, Bucketed Architecture:**
   - Multiple conceptual datasets stay active participants in the same job; rotating Dataset A's shard must never pause, interrupt, or alter Dataset B's active shard or dataset sampling weight.
   - Build beneath `AiToolkitDataset` + `ConcatDataset` (`pool_datasets: false`, `buckets: true`) rather than replacing it with separate per-group DataLoaders. Stamp `rotation_dataset_id` inside `preprocess_dataset_raw_config()` **before** `resolution` expansion so multi-resolution splits align by source item.
3. **Rotate Cached Sample Eligibility, Never Physical Caches:**
   - Cache latents, masks, and text embeddings (`normal`, `DOP`, `Inverse DOP`) once up front across all items without duplicating files on disk. Keep `flip_x`/`flip_y` copies of an image in the same shard and stratify shards across buckets cleanly.
4. **DataLoader Worker & `ConcatDataset` Safety:**
   - Never mutate `AiToolkitDataset.batch_indices` or `len(dataset)` in the parent process after `DataLoader` creation—that invalidates `ConcatDataset.cumulative_sizes` and fails to propagate to `persistent_workers=True` worker processes.
   - Instead, keep `AiToolkitDataset.batch_indices` **immutable** (precomputed per shard during `setup_epoch`) and drive shard eligibility from a main-process `RotationAwareSampler` with fixed virtual cardinality.
   - Stamp `(rotation_dataset_id, shard_id)` on `FileItemDTO`/`DataLoaderBatchDTO` so any already-prefetched batches from a superseded shard are ignored/dropped cleanly after a switch.
5. **Unified Manual & Automatic Rotation at Safe Step Boundaries:**
   - Manual gear-menu commands (`Rotate Dataset Next Step`) and automatic triggers MUST call the exact same `BaseSDTrainProcess.rotate_dataset()` method at a clean **post-optimizer-step boundary** (`not self.is_grad_accumulation_step`), resetting only the rotated dataset's local shard pointer, residency counter, and loss baseline.
6. **Independent, Dataset-Specific Loss Accounting:**
   - Extract per-sample `(B,)` reconstruction loss in `SDTrainer.calculate_loss()` **before** `prior_loss`, DOP preservation, Inverse DOP, and batch mean so dataset provenance always survives.
   - Exclude regularization steps (`is_reg_step`), OOM-skipped steps (`did_oom`), and prefetched stale-shard batches. Support per-timestep-bin normalization early, and treat loss strictly as a refresh heuristic rather than proof of learning or overfitting.
7. **Inverse DOP Mathematical & Autograd Safety:**
   - Never use unbounded negative MSE (`-1.0 * mse_loss`); use bounded/convex formulations (`margin_repulsion`, `orthogonal_delta`, `negative_guidance_target`) with cold-start readiness & norm gating.
   - Treat class-subtracted residuals and orthogonality as experimentally testable hypotheses, not guaranteed pure identity vectors.
   - Always `.detach()` peer predictions, verify teacher weight swaps (`ema`, `periodic_snapshot`, `base`) do not break active autograd graphs and always restore training weights, and decouple snapshot timing from independent shard rotation.
8. **Opt-In Defaults, Architecture-Agnostic Core, Low Merge Friction, & Schema Sync:**
   - Default all new features to disabled; keep core algorithms in `toolkit/dataset_rotation.py` and `toolkit/inverse_dop.py` with minimal hooks in `BaseSDTrainProcess.py` and `SDTrainer.py`; support Qwen-Image-2.1 (`AdvancedPromptEmbeds` disk caching, `assistant_lora` on Turbo) without hardcoding Qwen internals into core modules; keep Python (`toolkit/config_modules.py`) and Next.js UI (`ui/src/*`, `ui/prisma/schema.prisma`) schemas in sync.

---

## 4. Git Workflow

- `origin`: `compulsivelytouchingmyself/ai-toolkit` (your fork)
- `upstream`: `ostris/ai-toolkit`
- Keep `main` tracking `upstream/main` cleanly; develop features on topic branches (e.g., `exp/adaptive-datasets-and-inverse-dop`).
- **Never** push directly to `upstream` or open pull requests against `ostris/ai-toolkit` unless explicitly asked by the user.

---

## 5. Testing & Verification Conventions

- **Python CPU Unit Tests:** Place fast, deterministic CPU tests in `testing/test_*.py` (no GPU required):
  ```bash
  python3 -m unittest discover -s testing -p "test_dataset_rotation.py" -v
  python3 -m unittest discover -s testing -p "test_inverse_dop.py" -v
  ```
- **Web UI Verification:** Whenever `ui/` files or `ui/prisma/schema.prisma` change, verify Prisma/TypeScript/Next.js builds:
  ```bash
  npx --prefix ui tsc --noEmit
  npm --prefix ui run build
  ```
- **Before Pushing:** Inspect `git status` and `git diff` to ensure no datasets, `.pt` / `.safetensors` caches, DB artifacts, or secrets are staged.
