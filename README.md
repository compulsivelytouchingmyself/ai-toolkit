# AI Toolkit — Multi-Concept Disentangled LoRA Fork

An experimental research fork of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) (MIT License) addressing a general problem in diffusion training: **explicitly differentiating closely related concepts without destroying their useful shared representations**.

While **Qwen-Image-2.1** (Base & Turbo) is the initial cloud-compute validation target, the core primitives are architecture-agnostic and apply across characters, artistic styles, similar objects, physiological/anatomical configurations, and fine-grained visual categories.

> [!NOTE]
> **Status: Phases 1–4 Implemented (Data-Plane Dataset Rotation, Per-Dataset Loss Accounting & Automatic Scheduling, Per-Dataset Tokens & Bounded Inverse DOP, Web UI Configuration & Live Telemetry); Phase 5 Cloud GPU Ablations Planned**
> Independent cache-backed dataset rotation, manual runtime controls, per-dataset loss tracking, early timestep normalization, automatic triggers, dynamic `sampling_weight` rebalancing, per-dataset DOP class/token overrides, disk-cached peer `AdvancedPromptEmbeds`, bounded multi-concept Inverse DOP, and full Web UI creation + live monitoring controls (`ui/`) are implemented and verified (`testing/test_dataset_rotation.py`, `testing/test_inverse_dop.py`, UI-to-Python config roundtrip, and `ui` production build). Phase 5 (cloud GPU convergence evaluation on Qwen-Image-2.1) remains in [`TODO.md`](./TODO.md). Upstream AI Toolkit behavior stays intact when opt-in flags are disabled.
>
> For upstream installation, full model support lists, and standard training documentation, see [`UPSTREAM_README.md`](./UPSTREAM_README.md).

---

## Why This Fork Exists

Training a single LoRA to represent multiple distinct concepts inside a shared parent category (e.g., *Tony* and *Jim* both as *"man"*, or two close painterly styles) hits three structural roadblocks in standard pipelines:

1. **Static dataset exposure & manual swap downtime:** Mixed datasets can stagnate or overfit unevenly, while manually stopping a cloud job, swapping subsets on disk, and restarting wastes GPU-hours and disrupts optimizer/EMA momentum.
2. **Global trigger word bottleneck:** Upstream Differential Output Preservation (DOP) centers on a single global `trigger_word` and a single shared class string, making per-dataset differentiation awkward—especially in the Web UI where each dataset primarily configures `default_caption`.
3. **Positive class anchoring without contrastive separation:** Standard DOP lets you state *"Tony IS a man"*, preserving the base `"man"` prior. It does not let you state *"Tony IS Tony, IS a man, and IS NOT Jim"*—suppressing Jim-specific interference when conditioning on Tony while keeping shared parent features intact.

---

## Core Architectural Pillars

### 1. Independent, Cache-Backed Dataset Rotation (Data-Plane Operation) — *Implemented (Phase 1)*

Multiple conceptual datasets remain **active simultaneously** in the same training job. Rotation occurs **independently within each dataset's precomputed shards**, refreshing the training evidence for a concept when it reaches diminishing returns without removing that concept from training or interrupting any other dataset:

| Global Step | Dataset A (Active Shard) | Dataset B (Active Shard) |
| ---: | :--- | :--- |
| 0 | `A1` | `B1` |
| 40 | `A2` *(A rotated independently)* | `B1` *(unchanged)* |
| 65 | `A2` *(unchanged)* | `B2` *(B rotated independently)* |
| 90 | `A3` *(A rotated independently)* | `B2` *(unchanged)* |
| 110 | `A3` *(unchanged)* | `B3` *(B rotated independently)* |

- **Strict Data-Plane Invariant:** Rotation never reloads or requantizes the base model, never resets optimizer/momentum, LR scheduler, EMA, global step, or output directory, and never re-encodes caches. Even before adaptive triggers are evaluated, eliminating manual stop/swap/resume cloud overhead makes this valuable on its own.
- **Cached Sample Eligibility beneath Unpooled, Bucketed `AiToolkitDataset` + `ConcatDataset`:** All latents, masks, and text embeddings (`normal`, `DOP`, and `Inverse DOP` peer captions) are cached once before training without physical file duplication. Each dataset holds precomputed shard manifests and rotates eligibility via a main-process `RotationAwareSampler`, preserving `ConcatDataset.cumulative_sizes` and `persistent_workers=True` across OS platforms. *(Initially targeting unpooled, bucketed datasets; pooled/unbucketed compatibility comes later.)*
- **Manual Rotation First:** Extends AI Toolkit's existing active-job gear menu (`Save Next Step`, `Sample Next Step`) with **`Rotate Dataset Next Step`** (for Dataset A, Dataset B, or All Rotation-Enabled Datasets). Manual and automatic triggers call the exact same backend rotation method at safe post-optimizer-step boundaries.

### 2. Independent Per-Dataset Loss Accounting & Automatic Rotation — *Implemented (Phase 2)*

Each dataset tracks its own reconstruction loss history (captured at the per-sample tensor level before preservation/Inverse DOP terms, excluding regularization, OOM-skipped, and stale prefetched batches):

- **Early Timestep-Normalized Loss:** Normalizes per-sample reconstruction loss against online per-dataset, per-timestep-bin baselines so random timestep/noise variance does not hide real trends—especially important on narrow-loss-band models like Qwen-Image-2.1.
- **Diminishing-Returns Heuristic Suite:** Supports `fixed_interval`, `plateau` (consecutive rolling-window comparisons, `min_improvement`, `patience`), rolling `slope`, `relative_drop`, `absolute_threshold`, optional variance/confidence gating (`max_loss_cv`, `confidence_z`), `min_steps_per_shard` / `max_steps_per_shard` bounds, and optional dynamic per-dataset `sampling_weight` rebalancing (`dynamic_weight`).
- *Important framing:* Loss is treated strictly as a **refresh heuristic** for rotating training evidence, not definitive proof that a concept has been learned or memorized.

### 3. Per-Dataset Tokens & Multi-Concept Inverse DOP (`inverse_dop`) — *Implemented (Phase 3)*

- **Per-Dataset Concept Tokens & DOP Class Override:** Resolves each non-reg dataset's token automatically (`dataset.trigger_word` → `dataset.default_caption` fallback → global `trigger_word`) and allows per-dataset `diff_output_preservation_class` overrides (supporting both same-class pairs like `"woman"`/`"woman"` and mixed-class pairs like `"woman"`/`"man"`).
- **Bounded Contrastive Formulations:** Instead of unbounded negative MSE (which diverges to $-\infty$), supports three bounded formulations:
  - `margin_repulsion`: bounded hinge loss pushing separation past a target margin $m$ and stopping once reached.
  - `orthogonal_delta`: bounded cosine penalty on class-subtracted prediction deltas above margin $m$.
  - `negative_guidance_target`: convex MSE toward a teacher-shifted negative-guidance target.
- **Test-Driven Scientific Framing:** Class-subtracted prediction residuals and orthogonality are treated as **experimentally testable hypotheses** (residuals may still retain correlated pose, lighting, or composition cues; distinct concepts may retain legitimate overlap). Teacher sources (`ema`, `lora`, `periodic_snapshot`, `base`), detached peer predictions, cold-start readiness gates, and optional peer preservation (`inverse_dop_preserve_negative`) are designed for clean ablation.
- **Qwen-Image-2.1 Ready:** Pre-caches peer-substituted `AdvancedPromptEmbeds` under `cache_text_embeddings: true` so the VLM text encoder stays out of VRAM during training, and preserves `assistant_lora` on `qwen_image_2:turbo` when `inverse_dop_teacher_source: "base"` disables the student LoRA.

---

## Target YAML Example (Phases 1–3 Active via CLI / YAML)

> [!TIP]
> **All Phase 1–3 dataset rotation, per-dataset DOP, and `inverse_dop_*` YAML fields below are active now on CPU-verified paths.** See also [`config/examples/train_lora_qwen_image_21_multichar.yaml`](./config/examples/train_lora_qwen_image_21_multichar.yaml). Phase 4 job-creation Web UI forms and Phase 5 cloud GPU experiments are tracked in [`TODO.md`](./TODO.md).

```yaml
---
job: extension
config:
  name: "qwen21_multichar_exp_v1"
  process:
    - type: "sd_trainer"
      training_folder: "output"
      device: cuda:0
      network:
        type: "lora"
        linear: 32
        linear_alpha: 32
      save:
        dtype: bf16
        save_every: 250
        max_step_saves_to_keep: 6
      datasets:
        - folder_path: "/datasets/tony"
          trigger_word: "tony_tok"               # or omit and rely on default_caption
          default_caption: "tony_tok, man"
          diff_output_preservation_class: "man"
          shard_size: 8                          # precomputed cached-index shards
          rotation:
            enabled: true
            trigger_mode: "plateau"              # manual | fixed_interval | plateau | slope | relative_drop | absolute_threshold
            timestep_normalize: true             # normalize loss within per-timestep bins
            loss_averaging: "ema"                # sma | ema
            window_size: 20
            compare_window_size: 20
            min_improvement: 0.01
            patience: 2
            min_steps_per_shard: 40
            max_steps_per_shard: 200
          caption_ext: "txt"
          caption_dropout_rate: 0.05
          cache_latents_to_disk: true
          resolution: [512, 768, 1024]
        - folder_path: "/datasets/jim"
          trigger_word: "jim_tok"
          default_caption: "jim_tok, man"
          diff_output_preservation_class: "man"
          shard_size: 8
          rotation:
            enabled: true
            trigger_mode: "plateau"
            timestep_normalize: true
            loss_averaging: "ema"
            window_size: 20
            compare_window_size: 20
            min_improvement: 0.01
            patience: 2
            min_steps_per_shard: 40
            max_steps_per_shard: 200
          caption_ext: "txt"
          caption_dropout_rate: 0.05
          cache_latents_to_disk: true
          resolution: [512, 768, 1024]
      train:
        batch_size: 1
        steps: 3000
        gradient_accumulation: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        cache_text_embeddings: true              # required for Qwen-Image-2.1 VRAM efficiency
        noise_scheduler: "flowmatch"
        timestep_type: "shift"
        optimizer: "adamw8bit"
        lr: 1e-4
        dtype: bf16
        ema_config:
          use_ema: true
          ema_decay: 0.99

        # Standard DOP ("X is a man")
        diff_output_preservation: true
        diff_output_preservation_multiplier: 1.0
        diff_output_preservation_class: "man"

        # Phase 3: Inverse DOP ("Tony is NOT Jim")
        inverse_dop: true
        inverse_dop_auto_peers: true             # automatically exclude other datasets' tokens
        inverse_dop_teacher_source: "ema"        # ema | lora | periodic_snapshot | base
        inverse_dop_mode: "margin_repulsion"     # margin_repulsion | orthogonal_delta | negative_guidance_target
        inverse_dop_multiplier: 0.5
        inverse_dop_margin: 0.25
        inverse_dop_start_step: 50               # explicit peer readiness gate
        inverse_dop_min_delta_norm: 0.05
        inverse_dop_preserve_negative: true
        inverse_dop_preserve_multiplier: 0.5
        inverse_dop_preserve_prob: 0.5
      model:
        name_or_path: "Comfy-Org/Qwen-Image-2.1"
        arch: "qwen_image_2"
        quantize: true
        qtype: "convrot8"
        quantize_te: true
        qtype_te: "convrot8"
        low_vram: true
      sample:
        sampler: "flowmatch"
        sample_every: 250
        sample_start_step: 0
        width: 1024
        height: 1024
        guidance_scale: 3.0
        sample_steps: 25
        prompts:
          - "tony_tok standing in a sunlit cafe, portrait"
          - "jim_tok standing in a sunlit cafe, portrait"
          - "a man standing in a sunlit cafe, portrait"
          - "tony_tok standing next to jim_tok in a sunlit cafe"
          - "tony_tok standing next to a man in a sunlit cafe"
        neg: ""
        seed: 42
meta:
  name: "[name]"
  version: "1.0"
```

---

## Project Documents

- [`TODO.md`](./TODO.md) — Phased implementation roadmap (starting with manual independent cache-backed rotation), loss-accounting plan, and expanded cloud ablation matrix.
- [`AGENTS.md`](./AGENTS.md) — Traced codebase integration map, hard engineering invariants, git workflow, and CPU/UI test conventions.
- [`UPSTREAM_README.md`](./UPSTREAM_README.md) — Original Ostris AI Toolkit documentation (installation, models, Docker, UI, tutorials).

---

## Syncing with Upstream

Keep `main` mirroring `upstream/main` and do all fork work on feature branches (such as `exp/adaptive-datasets-and-inverse-dop`):

```bash
git fetch upstream
git checkout main
git merge --ff-only upstream/main
git push origin main

git checkout exp/adaptive-datasets-and-inverse-dop
git merge main
```

---

## Credits & License

Built on [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) by Ostris, licensed under the [MIT License](./LICENSE).
