# TODO — Multi-Concept Disentangled LoRA Modifications

Implementation roadmap and control experiment tracker for extending [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) with **independent cache-backed dataset rotation**, **per-dataset loss accounting**, **per-dataset DOP token migration**, and **bounded multi-concept Inverse DOP** (initially validated on **Qwen-Image-2.1 Base & Turbo** while keeping all core primitives architecture-agnostic).

---

## Phase 0: Repository Setup, Architecture Trace & Documentation

- [x] Fork `ostris/ai-toolkit` into user GitHub account (`compulsivelytouchingmyself/ai-toolkit`)
- [x] Clone locally, configure `upstream` remote, and branch `exp/adaptive-datasets-and-inverse-dop` off clean `main`
- [x] Preserve original documentation at [`UPSTREAM_README.md`](./UPSTREAM_README.md)
- [x] Trace upstream integration points before coding:
  - Dataset construction, bucketing, `LazyFileList`, `ConcatDataset`, and `persistent_workers=True` lifecycle (`toolkit/data_loader.py`, `toolkit/dataloader_mixins.py`, `toolkit/lazy_file_list.py`, `toolkit/config_modules.py`)
  - Per-sample reconstruction loss tensor before `prior_loss` / DOP / batch mean (`extensions_built_in/sd_trainer/SDTrainer.py:1046-1072`)
  - Runtime job command polling & UI gear menu (`ui/prisma/schema.prisma`, `ui/src/components/JobActionBar.tsx`, `ui/src/utils/jobs.ts`, `extensions_built_in/sd_trainer/DiffusionTrainer.py`)
- [x] Align [`README.md`](./README.md), [`TODO.md`](./TODO.md), and [`AGENTS.md`](./AGENTS.md) with independent cache-backed rotation and manual-first execution order

---

## Phase 1: Manual Independent Cache-Backed Dataset Rotation (Data-Plane Foundation)

Prioritize a rock-solid, uninterrupted **data-plane** rotation mechanism before introducing automatic loss triggers or Inverse DOP. Initially scoped to **unpooled (`pool_datasets: false`), bucketed (`buckets: true`)** datasets.

### 1A. Config Schema & Precomputed Shard Manifests (Zero Cache Duplication)
- [x] Add `DatasetRotationConfig` in `toolkit/config_modules.py` (attachable per-dataset on `DatasetConfig`, with optional global defaults on `TrainConfig`):
  - `enabled: bool = False`
  - `trigger_mode: Literal['manual', 'fixed_interval', 'plateau', 'slope', 'relative_drop', 'absolute_threshold'] = 'manual'`
  - `shard_size: Optional[int] = None` / `num_shards: Optional[int] = None` (plus `dataset.shard_size` / `dataset.num_shards` / `dataset.rotation_group` convenience aliases)
- [x] Stamp a deterministic logical `rotation_dataset_id` inside `preprocess_dataset_raw_config()` (`toolkit/config_modules.py:1116-1152`) **before** `resolution` expansion so multi-resolution splits (`[512, 768, 1024]`) of one logical dataset share shard assignment by source image path/stem.
- [x] Partition records into precomputed shard manifests during `AiToolkitDataset.setup_epoch()` (`epoch_num == 0`):
  - Keep `flip_x` / `flip_y` duplicates of the same source image in the same shard.
  - Perform **bucket-stratified sharding** (and warn if any bucket in a shard has `< batch_size` items, since `BucketsMixin.build_batch_indices()` pads short buckets by duplicating tail items).
  - Precompute per-shard `batch_indices`, concatenate into an **immutable** `AiToolkitDataset.batch_indices`, and store static `shard_batch_ranges` + `shard_ids` without duplicating cached latents, masks, or text embeddings on disk or in memory.

### 1B. Worker-Safe Main-Process Sampling & Unified Rotation Execution
- [x] Create `toolkit/dataset_rotation.py`:
  - [x] `RotationAwareSampler`: PyTorch `Sampler` operating over `ConcatDataset(datasets)` in the **main process**, yielding only batch indices belonging to each dataset's independently active shard.
    - Maintain **fixed virtual epoch cardinality / dataset sampling weights** per dataset regardless of individual shard size so rotating Dataset A does not skew Dataset B's sampling ratio or invalidate `ConcatDataset.cumulative_sizes`.
    - Keep `persistent_workers=True` intact across Linux/Windows/macOS (workers read the immutable `batch_indices` via IPC-supplied indices from the main-process sampler).
  - [x] Independent per-dataset `DatasetRotationState` & `DatasetRotationController` (`rotate_dataset(dataset_id)` / `rotate_all()`, `state_dict()` / `load_state_dict()`).
- [x] Stamp `(rotation_dataset_id, shard_id)` provenance metadata onto `FileItemDTO` / `DataLoaderBatchDTO` (`toolkit/data_transfer_object/data_loader.py`).
- [x] Handle prefetched worker queue items cleanly on shard switch (ignore or discard the 2–4 already-prefetched batches from the superseded `shard_id` rather than feeding stale-shard metrics into the new shard's tracker).
- [x] Implement unified `BaseSDTrainProcess.rotate_dataset(target: str | None = None)` in `jobs/process/BaseSDTrainProcess.py`:
  - Invoked at a clean **post-optimizer-step boundary** (`not self.is_grad_accumulation_step`).
  - Resets only the rotated dataset's active shard index, local shard residency counter, and local loss baseline/history—leaving other datasets, GPU weights, quantization state, LoRA weights, optimizer/momentum, LR scheduler, EMA, `step_num`, output directory, and caches completely untouched.
  - Persists & restores per-dataset rotation state via `get_training_info()` / `load_training_state_from_metadata()`.

### 1C. Manual Runtime Command Plumbing (Gear Menu & CLI)
- [x] Extend `ui/prisma/schema.prisma` (`Job` model):
  - Add `rotate_dataset_now String @default("")` (e.g., `"all"` or JSON list/id identifying `Dataset A` / `Dataset B`) and `rotation_state String @default("")` (JSON snapshot of active shard per dataset for live UI display).
- [x] Add Next.js API route `ui/src/app/api/jobs/[jobID]/rotate_dataset/route.ts` and client helper `rotateDatasetNow(jobID, target)` in `ui/src/utils/jobs.ts`.
- [x] Extend the `<Cog>` gear menu in `ui/src/components/JobActionBar.tsx` with **`Rotate Dataset Next Step`** submenu/items (`Dataset A`, `Dataset B`, ..., `All Rotation-Enabled Datasets`).
- [x] Extend `DiffusionTrainer` (`extensions_built_in/sd_trainer/DiffusionTrainer.py`) with `should_rotate_dataset()` and `maybe_rotate_dataset()` inside `end_step_hook()` (with defensive SQLite column handling for un-migrated DBs), gated to execute only when `not self.is_grad_accumulation_step`.
- [x] Add an optional headless trigger mechanism (watching `rotate_dataset.cmd` in the job folder) so CLI `run.py` cloud jobs can also trigger manual rotation cleanly without the Web UI.

### 1D. Data-Plane Verification & CPU Unit Tests
- [x] Write CPU unit tests in `testing/test_dataset_rotation.py`:
  - Verify immutable `batch_indices` + `ConcatDataset.cumulative_sizes` preservation across switches.
  - Verify `DataLoader(..., persistent_workers=True, num_workers=2)` receives updated shard indices from `RotationAwareSampler` and tags `(rotation_dataset_id, shard_id)` accurately (including stale-batch detection).
  - Verify Dataset A rotating `A1 -> A2` leaves Dataset B on `B1` with unchanged weights/proportions.
  - Verify multi-resolution splits (`[512, 768, 1024]`) stay aligned per shard and `flip_x`/`flip_y` pairs stay co-located.
  - Verify uninterrupted model/optimizer/EMA/LR/`step_num` invariance and `state_dict()` / `load_state_dict()` resume.
  - Verify manual command polling & clearing in `DiffusionTrainer` / `BaseSDTrainProcess`.

---

## Phase 2: Independent Per-Dataset Loss Accounting & Automatic Rotation

Layer independent per-dataset loss measurement, early timestep normalization, and diminishing-returns triggers onto the verified Phase 1 rotation hook.

### 2A. Dataset-Provenance Reconstruction Loss Hook
- [x] Capture per-sample reconstruction losses in `SDTrainer.calculate_loss()` (`extensions_built_in/sd_trainer/SDTrainer.py:1046-1056`) right after `(B,)` reduction (`loss.mean([1,2,3])` / `loss.mean([1,2,3,4]) * loss_multiplier`) and **before** `prior_loss`, DOP preservation loss, Inverse DOP loss, or batch mean.
- [x] Pair each scalar sample loss with `(rotation_dataset_id, shard_id, timestep)` from `batch.file_items` and `timesteps` (supporting both homogeneous dataset batches and any future mixed-batch configs).
- [x] Exclude regularization steps (`is_reg_step`), OOM-skipped steps (`did_oom`), and prefetched stale-shard samples from rotation loss accounting.

### 2B. Early Timestep-Normalized Loss Investigation & Tracker
- [x] Implement online **per-dataset, per-timestep-bin** loss normalization inside `toolkit/dataset_rotation.py` (configurable `timestep_normalize: bool = True`, `num_timestep_bins: int = 10` or `16`, EMA baseline per bin):
  - Counters random timestep/noise variance that obscures narrow-band learning curves (such as Qwen-Image-2.1) over short windows.
  - Keep raw reconstruction loss logged alongside normalized loss for transparent comparison.

### 2C. Diminishing-Returns Heuristics & Automatic Triggers
- [x] Implement configurable trigger modes in `DatasetRotationController`:
  - `fixed_interval`: rotate after `interval_steps` residency steps (clean baseline control).
  - `plateau`: consecutive rolling-window comparison (`window_size` vs `compare_window_size`) requiring improvement `< min_improvement` for `patience` evaluations.
  - `slope`: rolling linear regression slope flattened above `-min_slope` for `patience` steps.
  - `relative_drop` / `absolute_threshold`: retain fractional drop below shard warmup baseline and fixed scalar threshold.
- [x] Add guardrails:
  - Optional variance / confidence gating (`max_loss_cv` / `confidence_z`) so noisy spikes do not trigger prematurely.
  - `warmup_steps`, `min_steps_per_shard`, and `max_steps_per_shard` residency bounds.
  - `rotation_order`: `round_robin`, `random_no_repeat`, `highest_last_loss`.
- [x] Add optional dynamic per-dataset `sampling_weight` rebalancing building on `DatasetRotationController.set_sampling_weight()` (already wired in Phase 1) so automatic scheduling can boost or dial back dataset exposure frequency when concepts drift or share dominant features.
- [x] Log per-dataset metrics to TensorBoard/WandB (`rotation/<dataset_id>/active_shard`, `raw_loss`, `norm_loss`, `rolling_loss`, `slope`, `steps_in_shard`, `switch_count`).
- [x] Expand `testing/test_dataset_rotation.py` to cover timestep-bin normalization, consecutive-window plateau, slope, variance gating, patience, min/max residency, and mixed-batch provenance extraction.

---

## Phase 3: Per-Dataset Concept Tokens & Multi-Concept Inverse DOP (`inverse_dop`)

Enable *"Tony IS Tony, IS a man, and IS NOT Jim"* across multiple concepts in one LoRA using bounded contrastive losses and per-dataset token resolution. *(Implemented and CPU-verified via `testing/test_inverse_dop.py`; cloud GPU smoke and convergence ablations run in Phase 5.)*

### 3A. Per-Dataset Concept Token & DOP Migration
- [x] Resolve each non-reg dataset's effective concept token automatically in priority order:
  1. `dataset.trigger_word`
  2. `dataset.default_caption` *(when non-empty)*
  3. Global `trigger_word`
- [x] Support per-dataset `diff_output_preservation_class` override (update `jobs/process/BaseSDTrainProcess.py` so global `train.diff_output_preservation_class` only fills empty non-reg dataset overrides instead of overwriting them).
- [x] Update `SDTrainer.__init__()` (`extensions_built_in/sd_trainer/SDTrainer.py`) DOP validation so DOP succeeds without a global `trigger_word` whenever datasets have resolved tokens.

### 3B. Config Schema & Disk Caching (`AdvancedPromptEmbeds` / Qwen-Image-2.1)
- [x] Add Inverse DOP options in `toolkit/config_modules.py` and `validate_configs()`:
  - `inverse_dop: bool = False`
  - `inverse_dop_auto_peers: bool = True` (automatically exclude other non-reg datasets' resolved tokens; supports explicit `inverse_dop_tokens` too)
  - `inverse_dop_teacher_source: Literal['ema', 'lora', 'periodic_snapshot', 'base'] = 'ema'`
  - `inverse_dop_mode: Literal['margin_repulsion', 'orthogonal_delta', 'negative_guidance_target'] = 'margin_repulsion'`
  - `inverse_dop_multiplier: float = 0.5`
  - `inverse_dop_margin: float = 0.25`
  - `inverse_dop_start_step: int = 50` / `inverse_dop_peer_min_steps: int = 0` (explicit peer readiness gate decoupled from shard rotation)
  - `inverse_dop_min_delta_norm: float = 0.05` (cold-start norm gate)
  - `inverse_dop_snapshot_every: int = 200` (explicit interval when using `periodic_snapshot`)
  - `inverse_dop_preserve_negative: bool = False`, `inverse_dop_preserve_multiplier: float = 0.5`, `inverse_dop_preserve_prob: float = 1.0`
- [x] Extend `toolkit/dataloader_mixins.py`, `toolkit/lazy_file_list.py`, `toolkit/prompt_utils.py`, and `toolkit/data_transfer_object/data_loader.py` to cache peer-substituted captions (`caption_inverse_dop[peer]`) on disk alongside `caption` and `caption_dop`, preserving `AdvancedPromptEmbeds` (`attention_mask`, `image_slot_mask`, `frozen_dtype_keys`) and deterministic `.safetensors` handle closure, plus on-the-fly fallback when `cache_text_embeddings` is false.

### 3C. Bounded Inverse DOP Core & Autograd Verification
- [x] Create architecture-agnostic `toolkit/inverse_dop.py`:
  - Compute class-subtracted prediction residuals (treated explicitly as experimentally testable rather than guaranteed pure identity vectors) and three bounded losses (`margin_repulsion`, `orthogonal_delta`, `negative_guidance_target`), plus cold-start norm gating and diagnostic metrics (`loss/inverse_dop`, `inverse_dop/cosine_to_neg`, `inverse_dop/dist_to_neg`, `inverse_dop/peer_delta_norm`, `inverse_dop/active_fraction`).
- [x] Integrate into `extensions_built_in/sd_trainer/SDTrainer.py` and `jobs/process/BaseSDTrainProcess.py`:
  - Reuse DOP's frozen base prior pass and primary `noise_pred`.
  - Verify `ema.average_parameters()`, `periodic_snapshot`, and `base` (`network.is_active = False`) weight substitutions **never** invalidate the active autograd graph and **always** restore exact active training weights before `.backward()`.
  - Ensure peer predictions are strictly detached (`torch.no_grad()` / `.detach()`).
  - Verify compatibility with `qwen_image_2` and `qwen_image_2:turbo` (`assistant_lora` remains active when `network.is_active = False`, verified on mock Turbo adapter in CPU suite; live cloud GPU check in Phase 5).
  - Support optional isolated `.backward()` for `inverse_dop_preserve_negative` to keep peak activation VRAM flat.
- [x] Add `config/examples/train_lora_qwen_image_21_multichar.yaml`.
- [x] Write CPU unit tests in `testing/test_inverse_dop.py`:
  - Token fallback resolution & per-dataset DOP class override.
  - Gradient direction, margin stopping condition (`margin_repulsion` / `orthogonal_delta` zero grad past margin), and 200-step boundedness (zero NaN/explosion).
  - Autograd graph integrity & weight restoration under `ema` / `periodic_snapshot` / `base` teacher swaps.
  - Cross-architecture/resolution loss scaling sanity and same-class vs mixed-class behavior.
  - Cached `AdvancedPromptEmbeds` (with handle closure check) vs on-the-fly peer embedding resolution.
  - End-to-end `SDTrainer.train_single_accumulation` verification + SD 1.5 `arch` normalization (`sd15` / `sd1.5` -> `sd1`).

---

## Phase 4: Job-Creation Web UI Controls (`ui/`)

- [x] Update TypeScript types in `ui/src/types.ts` (`DatasetConfig`, `DatasetRotationConfig`, `TrainConfig`).
- [x] Update defaults in `ui/src/app/jobs/new/jobConfig.ts`.
- [x] Add UI controls in `ui/src/app/jobs/new/SimpleJob.tsx`:
  - Per-dataset card: `Trigger Word`, `DOP Class Override`, `Custom Peer Tokens`, `Shard Size` / `Num Shards`, and per-dataset `Rotation` settings (`manual` / `fixed_interval` / `plateau` / `slope` / `relative_drop` / `absolute_threshold` / dynamic rebalancing).
  - Dedicated `Inverse DOP (Multi-Concept)` panel: `inverse_dop`, `inverse_dop_auto_peers`, `inverse_dop_mode`, `inverse_dop_teacher_source`, `inverse_dop_multiplier`, `inverse_dop_margin`, gating controls, `inverse_dop_preserve_negative`, live resolved concept & peer preview, and validation warnings with quick fixes.
- [x] Add live `Dataset Rotation` telemetry panel with manual `Rotate` / `Rotate All` controls in `ui/src/components/JobOverview.tsx`.
- [x] Add inline tooltip entries in `ui/src/docs.tsx`.
- [x] Run `npx tsc --noEmit`, `npx tsc -p tsconfig.worker.json --noEmit`, and `npm run build` inside `ui/` to verify UI compilation.

---

## Phase 5: Expanded Cloud Compute Control & Ablation Matrix

Run controlled comparisons using **comparable optimizer-step budgets, dataset exposure, and configs**, starting on **Qwen-Image-2.1** and extending across non-character domains:

| Exp ID | Experiment | Purpose |
| :--- | :--- | :--- |
| **Exp 0** | Standard mixed-dataset training | Unmodified upstream baseline |
| **Exp 1** | Fixed-interval independent shard rotation | Isolate the benefit of refreshing training material |
| **Exp 2** | Adaptive independent shard rotation | Determine whether loss-driven timing improves upon fixed rotation |
| **Exp 3** | Standard DOP without rotation | Establish parent-class preservation baseline |
| **Exp 4** | Inverse DOP without rotation | Isolate contrastive differentiation |
| **Exp 5** | Rotation + standard DOP | Measure interaction between refresh and class preservation |
| **Exp 6** | Rotation + Inverse DOP | Evaluate combined adaptive refresh + contrastive differentiation |
| **Exp 7** | Rotation + Inverse DOP + peer preservation | Evaluate concept retention and cross-dataset interference |
| **Exp 8** | Non-character generalization | Validate on closely related styles, objects, physiology, & fine-grained categories |

### Evaluation Protocol & Metrics
- **Prompts & Seeds:** Retain `seed: 42` for longitudinal visual comparisons, **plus** multiple evaluation seeds and **held-out evaluation prompts** (unseen scenes/poses) to separate true generalization from memorization:
  - Solo concepts (`[tok_A]`, `[tok_B]`)
  - Generic parent class (`"a man..."` / `"a woman..."`)
  - Multi-concept composition (`"[tok_A] standing next to [tok_B]"`)
  - Concept + generic class (`"[tok_A] standing next to a man"`)
- **Success Criteria (Beyond Training Loss):**
  - Identity fidelity & held-out retention
  - Concept bleed / cross-contamination rate
  - Parent-class preservation
  - Multi-concept composition accuracy
  - Rotation data-plane overhead, wall-clock training time, and GPU-hours
  - *(Note: lower aggregate training loss is **not** the sole success criterion; sharper differentiation and held-out generalization at equal or slightly higher loss is a win.)*

---

## Future Compatibility Targets & Open Questions

- [ ] **Pooled & Unbucketed Dataset Support:** Extend `RotationAwareSampler` and shard manifests to `pool_datasets: true` and `buckets: false`.
- [ ] **Optional Exclusive Scheduling Comparison:** Allow an explicit config flag to compare exclusive concept-alternating schedules against independent simultaneous rotation if needed experimentally.
- [ ] **Scaling to $N \ge 5$ Concepts:** Compare uniform 1-peer-per-step sampling against similarity-weighted / hardest-peer selection.
- [ ] **Multi-Reference Edit Datasets:** Validate cached peer `AdvancedPromptEmbeds` when `control_path` vision tokens are present in Qwen-Image-2.1 Edit mode.
