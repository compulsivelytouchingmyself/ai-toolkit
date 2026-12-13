# AI Toolkit — Multi-Concept Disentangled LoRA Fork

An experimental research fork of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) (MIT License) focused on training **multi-concept disentangled LoRAs**—holding multiple distinct characters, styles, objects, or physiological traits inside a single LoRA without concept bleed or parent-class collapse.

> [!NOTE]
> **Status: Phase 0 (Planning & Documentation)**
> The experimental features described below are currently specified in [`TODO.md`](./TODO.md) and [`AGENTS.md`](./AGENTS.md) and are **not yet implemented** in code. Upstream AI Toolkit behavior remains intact.
>
> For upstream installation, full model support lists, and standard training documentation, see [`UPSTREAM_README.md`](./UPSTREAM_README.md).

---

## Why This Fork Exists

Standard LoRA training struggles when you want a single adapter to hold **multiple distinct concepts** that share a parent category—such as two women (`alice_tok` and `beth_tok`) on a high-capacity model like **Qwen-Image-2.1**, two closely related art styles, distinct objects, or fine physiological variations:

1. **Overfitting on static batches:** Mixed batches dilute or average gradients across concepts, while training on one dataset alone overfits quickly.
2. **Global trigger word bottleneck:** Upstream Differential Output Preservation (DOP) centers on a single global `trigger_word` and a single shared class string, making per-dataset differentiation awkward—especially via the Web UI where each dataset primarily exposes `default_caption`.
3. **Positive class anchor without negative separation:** Standard DOP lets you say *"Alice is a woman"*, preserving the base `"woman"` prior. It does not let you say *"Alice is a woman, and Alice is NOT Beth"*.

This fork introduces three tightly coupled experimental modifications (architecture-agnostic across `SDTrainer` models, with **Qwen-Image-2.1 Base & Turbo** as the first-class cloud-compute target).

---

## Planned Experimental Features

### 1. Loss-Triggered Dataset Rotation (`dataset_rotation`) — *Planned*

Monitors the rolling average of the dataset's reconstruction loss (`loss/normal` when preservation is active, excluding regularization and OOM-skipped steps). When the rolling average declines past a configured relative drop or absolute threshold, training seamlessly rotates to another small sample group or shard—**inside the same job, optimizer, LR scheduler, EMA, step counter, and output directory**:

- **Explicit multi-dataset groups & auto-sharding:** Rotate across separate concept folders (`rotation_group`) or automatically shard a larger folder (`shard_size` / `num_shards`) into small subsets with valid aspect-ratio buckets.
- **Interleaved ping-pong scheduling (`A1 -> B1 -> A2 -> B2`):** Alternates across concepts as soon as the model starts getting comfortable with any one subset.
- **Multi-resolution preservation:** Groups are stamped in `preprocess_dataset_raw_config()` *before* resolution expansion so `[512, 768, 1024]` splits stay together in one logical group.
- **Guardrails & checkpoint resume:** Supports `warmup_steps`, `min_steps_per_group`, `max_steps_per_group`, and persists rotation state in `training_info` metadata.

### 2. Per-Dataset Concept Tokens & DOP Migration — *Planned*

Migrates DOP off requiring a single global `trigger_word` so multi-concept datasets work cleanly in both YAML and the Web UI (`ui/`):

- **Automatic token resolution per dataset:**
  1. `dataset.trigger_word` *(explicit per-dataset trigger)*
  2. `dataset.default_caption` *(fallback when no trigger word is set)*
  3. Global `trigger_word` *(backwards-compatible default)*
- **Per-dataset class override:** Optional `dataset.diff_output_preservation_class` (falling back to global `train.diff_output_preservation_class`), enabling both same-class pairs (Alice = `"woman"`, Beth = `"woman"`) and mixed-class pairs (Alice = `"woman"`, Bob = `"man"`).

### 3. Multi-Concept Inverse DOP (`inverse_dop`) — *Planned*

Teaches the LoRA *"this is token $T$, it belongs to class $C$, and it is NOT token $N$"* using **bounded, numerically stable** residual separation rather than raw negative MSE (which diverges to $-\infty$):

- **Auto-peer exclusion (`inverse_dop_auto_peers: true`):** Any sample from Dataset A automatically treats Dataset B's resolved token (and vice versa across $K$ datasets) as a negative peer, alongside optional explicit `inverse_dop_tokens`.
- **Class-subtracted identity residuals:** Reuses standard DOP's frozen base prior $\hat{\epsilon}_{\text{base}}(p(C))$ to isolate pure concept deltas so shared lighting, pose, and composition are left untouched:
  $$d_T(\theta) = \hat{\epsilon}_\theta(z_t, t, p(T)) - \hat{\epsilon}_{\text{base}}(z_t, t, p(C))$$
  $$d_N = \text{sg}\Big(\hat{\epsilon}_{\text{peer}}(z_t, t, p(N)) - \hat{\epsilon}_{\text{base}}(z_t, t, p(C))\Big)$$
- **Teacher sources:** Supports `ema` (via `ema.average_parameters()`), `rotation_snapshot` (lightweight CPU LoRA checkpoint taken at dataset switches), `lora` (current detached LoRA weights), or `base` (for negative concepts already known to the base model, e.g., `"cartoon"` or `"3d render"`).
- **Three bounded loss formulations:**
  - `orthogonal_delta` *(default for multi-concept)*: penalizes positive cosine similarity between $d_T(\theta)$ and $d_N$ above margin $m$.
  - `negative_guidance_target`: convex MSE against $\text{stopgrad}(\epsilon^* - \eta \cdot d_N)$.
  - `margin_repulsion`: bounded hinge loss pushing $\|d_T(\theta) - d_N\|_2$ past margin $m$.
- **Cold-start & anti-bleed safeguards:** Norm-gated cold start (`inverse_dop_min_delta_norm` / `inverse_dop_start_step`) prevents repelling against unlearned random noise on step 0, and optional `inverse_dop_preserve_negative` anchors peer tokens against catastrophic forgetting during rotated runs.
- **Qwen-Image-2.1 ready:** Disk-caches peer-substituted `AdvancedPromptEmbeds` under `cache_text_embeddings: true` so the VLM text encoder stays out of VRAM during training, and works with both `qwen_image_2` and `qwen_image_2:turbo`.

---

## Draft Target YAML Example (Schema Under Development)

> [!WARNING]
> **Target schema only — not yet runnable until Phases 1–2 in [`TODO.md`](./TODO.md) are completed.**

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
        - folder_path: "/datasets/alice"
          trigger_word: "alice_tok"          # or omit and rely on default_caption
          default_caption: "alice_tok, woman"
          diff_output_preservation_class: "woman"
          rotation_group: "alice"
          shard_size: 8                      # optional auto-sharding within concept
          caption_ext: "txt"
          caption_dropout_rate: 0.05
          cache_latents_to_disk: true
          resolution: [512, 768, 1024]
        - folder_path: "/datasets/beth"
          trigger_word: "beth_tok"
          default_caption: "beth_tok, woman"
          diff_output_preservation_class: "woman"
          rotation_group: "beth"
          shard_size: 8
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
        cache_text_embeddings: true          # required for Qwen-Image-2.1 VRAM efficiency
        noise_scheduler: "flowmatch"
        timestep_type: "shift"
        optimizer: "adamw8bit"
        lr: 1e-4
        dtype: bf16
        ema_config:
          use_ema: true
          ema_decay: 0.99

        # Standard DOP ("X is a woman")
        diff_output_preservation: true
        diff_output_preservation_multiplier: 1.0
        diff_output_preservation_class: "woman"

        # Phase 1: Loss-triggered dataset rotation
        dataset_rotation:
          enabled: true
          trigger_mode: "relative_drop"      # relative_drop | absolute_threshold
          loss_averaging: "ema"              # sma | ema
          window_size: 20
          warmup_steps: 25
          decline_threshold: 0.15            # switch when rolling loss drops 15% vs warmup baseline
          min_steps_per_group: 40
          max_steps_per_group: 200
          rotation_order: "interleaved"      # A1 -> B1 -> A2 -> B2

        # Phase 2: Inverse DOP ("X is NOT Y")
        inverse_dop: true
        inverse_dop_auto_peers: true         # automatically exclude other datasets' tokens
        inverse_dop_teacher_source: "ema"    # ema | rotation_snapshot | lora | base
        inverse_dop_mode: "orthogonal_delta" # orthogonal_delta | negative_guidance_target | margin_repulsion
        inverse_dop_multiplier: 0.5
        inverse_dop_margin: 0.0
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
          - "alice_tok standing in a sunlit cafe, portrait"
          - "beth_tok standing in a sunlit cafe, portrait"
          - "a woman standing in a sunlit cafe, portrait"
          - "alice_tok standing next to beth_tok in a sunlit cafe"
          - "alice_tok standing next to a woman in a sunlit cafe"
        neg: ""
        seed: 42
meta:
  name: "[name]"
  version: "1.0"
```

---

## Project Documents

- [`TODO.md`](./TODO.md) — Phased implementation checklist, unit-test plan, and cloud-compute ablation matrix.
- [`AGENTS.md`](./AGENTS.md) — Architecture map, engineering invariants, git workflow, and testing conventions for contributors and coding agents.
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
