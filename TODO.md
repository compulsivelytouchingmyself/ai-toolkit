# TODO — Multi-Concept Disentangled LoRA Modifications

Roadmap and experiment tracker for extending [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) with **loss-triggered dataset rotation**, **per-dataset DOP token resolution**, and **multi-concept Inverse DOP** (initially targeting **Qwen-Image-2.1 Base & Turbo**, while remaining compatible with all `SDTrainer` architectures).

---

## Phase 0: Repository & Documentation Setup

- [x] Fork `ostris/ai-toolkit` into user GitHub account (`compulsivelytouchingmyself/ai-toolkit`)
- [x] Clone locally, configure `upstream` remote, and branch `exp/adaptive-datasets-and-inverse-dop` off clean `main`
- [x] Preserve original documentation at [`UPSTREAM_README.md`](./UPSTREAM_README.md)
- [x] Author fork [`README.md`](./README.md) with mission overview and draft Qwen-Image-2.1 YAML schema
- [x] Author [`TODO.md`](./TODO.md) phased checklist and cloud ablation matrix
- [x] Author [`AGENTS.md`](./AGENTS.md) architecture map and engineering invariants

---

## Phase 1: Loss-Triggered Dataset Rotation (`dataset_rotation`)

Switch small groups or shards of samples in and out mid-training inside the **same job, optimizer, LR schedule, EMA, step counter, and output directory** when rolling dataset loss declines past a target threshold.

### Configuration & Grouping
- [ ] Add `DatasetRotationConfig` in `toolkit/config_modules.py` and attach `dataset_rotation` to `TrainConfig`:
  - `enabled: bool = False`
  - `trigger_mode: Literal['relative_drop', 'absolute_threshold'] = 'relative_drop'`
  - `loss_averaging: Literal['sma', 'ema'] = 'ema'`
  - `window_size: int = 20` (SMA length or EMA decay span)
  - `warmup_steps: int = 25` (steps after switching before baseline is locked / triggers can fire)
  - `decline_threshold: float = 0.15` (fractional drop below group baseline for `relative_drop`)
  - `loss_threshold: Optional[float] = None` (fixed scalar threshold for `absolute_threshold`)
  - `min_steps_per_group: int = 30` (anti-thrashing residency floor)
  - `max_steps_per_group: Optional[int] = None` (optional ceiling to guarantee periodic rotation)
  - `rotation_order: Literal['interleaved', 'round_robin', 'random_no_repeat', 'highest_last_loss'] = 'interleaved'`
- [ ] Add `rotation_group: Optional[str] = None`, `shard_size: Optional[int] = None`, and `num_shards: Optional[int] = None` to `DatasetConfig` in `toolkit/config_modules.py`.
- [ ] Stamp `rotation_group` in `preprocess_dataset_raw_config()` **before** `resolution` expansion so multi-resolution splits (`[512, 768, 1024]`) of one folder remain in a single logical group.

### Controller & Sharding
- [ ] Create `toolkit/dataset_rotation.py`:
  - [ ] Implement `DatasetRotationController`:
    - Rolling SMA/EMA tracker over dataset reconstruction loss (`loss/normal` when DOP/preservation is active).
    - Warmup baseline capture, `relative_drop` and `absolute_threshold` evaluation, `min_steps_per_group` / `max_steps_per_group` guardrails.
    - Scheduling policies (`interleaved`, `round_robin`, `random_no_repeat`, `highest_last_loss`).
    - `on_group_switch(old_group, new_group, step)` callback hook (used in Phase 2 to snapshot LoRA weights).
    - Full `state_dict()` / `load_state_dict()` serialization for checkpoint resume.
  - [ ] Implement deterministic dataset auto-sharding helper (partitioning large `AiToolkitDataset` / file lists into `shard_size` or `num_shards` subsets with valid aspect-ratio buckets per shard, and ordering interleaved `A1 -> B1 -> A2 -> B2`).

### Trainer & DataLoader Integration (`BaseSDTrainProcess.py` & `data_loader.py`)
- [ ] Build one `DataLoader` per rotation group when `dataset_rotation.enabled` is true; force `persistent_workers=False` under rotation to avoid multiplying worker processes across shards.
- [ ] Ensure latent caching (`cache_latents_to_disk`) and text embedding caching (`cache_text_embeddings`) run across **all** groups up front before VAE offload / text-encoder unload.
- [ ] Exclude regularization steps (`is_reg_step`) and OOM-skipped steps (`did_oom`) from rotation loss tracking and step residency counters.
- [ ] Swap active group iterator in `BaseSDTrainProcess.run()` on controller switch trigger without resetting optimizer, LR scheduler, EMA, or `step_num`.
- [ ] Persist rotation state in `BaseSDTrainProcess.get_training_info()` and restore in `load_training_state_from_metadata()`.
- [ ] Log `dataset_rotation/active_group`, `dataset_rotation/rolling_loss`, `dataset_rotation/baseline_loss`, `dataset_rotation/switch_count`, and `dataset_rotation/steps_in_group` to TensorBoard/WandB and console.

### Phase 1 Verification
- [ ] Write CPU unit tests in `testing/test_dataset_rotation.py`:
  - SMA & EMA rolling averages and `relative_drop` / `absolute_threshold` firing.
  - `warmup_steps`, `min_steps_per_group`, and `max_steps_per_group` guardrails.
  - Ignoring `is_reg_step` and `did_oom` updates.
  - Multi-resolution group preservation in `preprocess_dataset_raw_config()`.
  - Auto-sharding with interleaved `A1 -> B1 -> A2 -> B2` ordering and bucket integrity.
  - `state_dict()` / `load_state_dict()` checkpoint resume equivalence.

---

## Phase 2: Per-Dataset DOP Tokens + Multi-Concept Inverse DOP (`inverse_dop`)

Enable *"is token $T$, is class $C$, and is NOT token $N$"* across multiple characters, styles, objects, or physiological concepts in a single LoRA.

### Per-Dataset Concept Token & DOP Migration
- [ ] Resolve each non-reg dataset's effective concept token cleanly in order:
  1. `dataset.trigger_word`
  2. `dataset.default_caption` *(when non-empty)*
  3. Global `trigger_word`
- [ ] Support per-dataset `diff_output_preservation_class` override: update `jobs/process/BaseSDTrainProcess.py` so global `train.diff_output_preservation_class` only fills empty dataset overrides instead of overwriting them.
- [ ] Update `SDTrainer.__init__()` DOP validation in `extensions_built_in/sd_trainer/SDTrainer.py` to accept per-dataset resolved tokens (including `default_caption`-based datasets) when global `trigger_word` is `None`.

### Inverse DOP Config & Validation
- [ ] Add Inverse DOP options to `TrainConfig` / `DatasetConfig` and `validate_configs()` in `toolkit/config_modules.py`:
  - `inverse_dop: bool = False`
  - `inverse_dop_auto_peers: bool = True` (each dataset automatically excludes other non-reg datasets' resolved tokens)
  - `inverse_dop_tokens: Union[str, List[str]] = []` (global or per-dataset explicit negative tokens)
  - `inverse_dop_teacher_source: Literal['ema', 'rotation_snapshot', 'lora', 'base'] = 'ema'`
  - `inverse_dop_mode: Literal['orthogonal_delta', 'negative_guidance_target', 'margin_repulsion'] = 'orthogonal_delta'`
  - `inverse_dop_multiplier: float = 0.5`
  - `inverse_dop_margin: float = 0.0`
  - `inverse_dop_start_step: int = 0`
  - `inverse_dop_min_delta_norm: float = 0.05` (cold-start gate so untrained peer vectors do not repel noise)
  - `inverse_dop_preserve_negative: bool = False` (optional anti-bleed preservation pass on $p(N)$)
  - `inverse_dop_preserve_multiplier: float = 0.5`
  - `inverse_dop_preserve_prob: float = 1.0` (probabilistic step sub-sampling to bound compute/VRAM)
  - `inverse_dop_pre_carve: bool = False` (optional early-turn base/target contrast before peer $N$ has been seen)

### Text Embedding Caching (`AdvancedPromptEmbeds` / Qwen-Image-2.1 Support)
- [ ] Extend `toolkit/dataloader_mixins.py`, `toolkit/lazy_file_list.py`, and `toolkit/data_transfer_object/data_loader.py` so each `(image, peer_token)` substituted caption (`caption_inverse_dop[peer]`) is cached to disk alongside `caption` and `caption_dop`.
- [ ] Ensure `AdvancedPromptEmbeds` (used by `qwen_image_2` with `attention_mask` and `image_slot_mask`) round-trips cleanly through disk cache and batch collation.
- [ ] Support on-the-fly prompt encoding fallback when `cache_text_embeddings` is false (for models that keep text encoder loaded).

### Core Inverse DOP Math & Trainer Integration
- [ ] Create `toolkit/inverse_dop.py`:
  - Compute class-subtracted concept deltas $d_T(\theta) = \hat{\epsilon}_\theta(p(T)) - \hat{\epsilon}_{\text{base}}(p(C))$ and $d_N = \text{sg}(\hat{\epsilon}_{\text{peer}}(p(N)) - \hat{\epsilon}_{\text{base}}(p(C)))$.
  - Implement bounded loss modes: `orthogonal_delta`, `negative_guidance_target`, and `margin_repulsion`.
  - Implement cold-start norm gating (`||d_N|| >= inverse_dop_min_delta_norm` and `step >= inverse_dop_start_step`) and optional `inverse_dop_pre_carve`.
  - Return structured diagnostics (`loss/inverse_dop`, `inverse_dop/cosine_to_neg`, `inverse_dop/peer_delta_norm`, `inverse_dop/dist_to_neg`, `inverse_dop/gated_skipped`).
- [ ] Wire into `extensions_built_in/sd_trainer/SDTrainer.py`:
  - Reuse DOP's frozen base prior prediction and primary `noise_pred` (avoid duplicate forward passes).
  - Resolve `inverse_dop_teacher_source` cleanly: `ema` via `ema.average_parameters()`, `rotation_snapshot` via lightweight CPU LoRA state dict snapshot updated on dataset switch, `lora` via active detached LoRA, or `base` via `self.network.is_active = False`.
  - Support optional isolated `.backward()` for `inverse_dop_preserve_negative` so peak activation VRAM stays flat on Qwen-Image-2.1.
  - Verify compatibility with `qwen_image_2:turbo` (`assistant_lora` remains active when `self.network.is_active = False`).

### Phase 2 Verification & Config
- [ ] Add `config/examples/train_lora_qwen_image_21_multichar.yaml`.
- [ ] Write CPU unit tests in `testing/test_inverse_dop.py`:
  - Per-dataset token fallback order (`trigger_word` -> `default_caption` -> global `trigger_word`) and per-dataset DOP class override.
  - Gradient direction checks (pushes $d_T$ orthogonal/away from $d_N$ while preserving convergence to $\epsilon^*$).
  - Numerical stability / boundedness over 200 synthetic optimizer steps (zero NaNs or unbounded weight growth).
  - Cold-start norm gate (`||d_N|| < tau` returns zero loss) and coexistence with standard DOP.
  - Cached vs. on-the-fly peer caption replacement.

---

## Phase 3: Web UI Controls (`ui/`)

Expose per-dataset token / DOP class / rotation controls and train-level `dataset_rotation` + `inverse_dop` sections in the Next.js Web UI:

- [ ] Update TypeScript interfaces in `ui/src/types.ts` (`DatasetConfig`, `TrainConfig`, `DatasetRotationConfig`).
- [ ] Update defaults in `ui/src/app/jobs/new/jobConfig.ts`.
- [ ] Add UI controls in `ui/src/app/jobs/new/SimpleJob.tsx`:
  - Per-dataset card: optional `Trigger Word`, optional `DOP Class Override`, `Rotation Group`, and `Shard Size` / `Num Shards`.
  - Training panel: `Dataset Rotation` collapsible settings & `Inverse DOP` controls (`inverse_dop`, `inverse_dop_auto_peers`, `inverse_dop_mode`, `inverse_dop_teacher_source`, `inverse_dop_multiplier`, `inverse_dop_preserve_negative`).
- [ ] Add inline help tooltips in `ui/src/docs.tsx`.
- [ ] Run TypeScript check and UI build (`npm run build` / `tsc --noEmit` inside `ui/`) to confirm zero regressions.

---

## Phase 4: Cloud Compute Ablation & Validation Matrix (Qwen-Image-2.1)

Run controlled experiments on cloud GPU using a fixed seed (`42`), fixed eval prompt set, and shared 2-concept datasets (e.g., `alice_tok` and `beth_tok`, class `"woman"`):

| Exp ID | Dataset Schedule | DOP | Inverse DOP | Peer Preservation | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exp 0** | Standard mixed batches | On | Off | Off | Upstream DOP baseline |
| **Exp 1** | Loss-triggered ping-pong (`A1->B1->A2->B2`) | On | Off | Off | Isolate dataset rotation effect |
| **Exp 2** | Loss-triggered ping-pong | On | `orthogonal_delta` (`ema`) | Off | Test residual orthogonal separation |
| **Exp 3** | Loss-triggered ping-pong | On | `negative_guidance_target` / `margin_repulsion` | Off | Compare bounded loss variants |
| **Exp 4** | Loss-triggered ping-pong | On | `orthogonal_delta` (`ema` vs `rotation_snapshot`) | On (`0.5`) | Full pipeline + anti-bleed test |
| **Exp 5** | Non-character generalization | On | Best config from Exp 2–4 | Best | Styles, objects, & physiology traits |

### Fixed Evaluation Grid
- `[tok_A]` solo prompts (identity fidelity, no bleed from B)
- `[tok_B]` solo prompts (identity fidelity, no bleed from A)
- Generic `[class]` prompts (`"a woman..."` — verify base prior preservation)
- Two-concept composition (`"[tok_A] standing next to [tok_B]"`)
- Concept + generic class composition (`"[tok_A] standing next to a woman"`)
- Monitor TensorBoard curves: `loss/normal`, `loss/preservation`, `loss/inverse_dop`, `inverse_dop/cosine_to_neg`, `dataset_rotation/active_group`, `dataset_rotation/rolling_loss`.

---

## Open Research Questions & Future Ideas

- [ ] **Timestep-bin-normalized rotation loss:** Flow-matching/diffusion loss varies strongly with randomly sampled $t$/$\sigma$; compare raw rolling `loss/normal` against per-timestep-quantile baseline normalization so rotation triggers aren't skewed by random timestep luck.
- [ ] **Cycle 1 pre-carving vs. 1-turn warmup:** Measure whether `inverse_dop_pre_carve` on Cycle 1 improves separation or slows initial convergence compared to waiting until Dataset B has completed one turn.
- [ ] **Scaling to $N \ge 5$ concepts:** Compare uniform random 1-peer-per-step sampling against *hardest-peer* selection (picking the peer with highest `cosine_to_neg` from a small rolling similarity table).
- [ ] **Multi-character Qwen-Image-2.1 Edit (control images):** Verify cached peer `AdvancedPromptEmbeds` when `control_path` / reference vision tokens are present.
