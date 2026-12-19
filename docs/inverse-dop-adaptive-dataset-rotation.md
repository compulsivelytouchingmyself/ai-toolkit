# Distinct Within a Shared Class

## Inverse Differential Output Preservation and Loss-Adaptive Dataset Rotation for Multi-Concept LoRA Training

**Status:** Experimental working paper
**Implementation:** `exp/adaptive-datasets-and-inverse-dop` branch of AI Toolkit
**Validation status:** The software path has passed unit and integration tests and has entered a live two-character training run. Claims about identity fidelity, composability, and long-run convergence remain hypotheses until controlled output evaluation is complete.

---

## Abstract

Multi-concept LoRA training asks a small shared adapter to represent several concepts without merging them. The problem is especially sharp when the concepts share a parent class: Amber is a woman; Loren is a woman; Amber is not Loren; and Loren is not Amber. Ordinary caption reconstruction supplies the first two statements but generally leaves the last two implicit. A model can reduce reconstruction loss while allowing identity features to bleed across tokens, particularly when datasets are small, visually related, or uneven in difficulty.

This paper describes complementary experimental mechanisms for that problem. **Inverse Differential Output Preservation (Inverse DOP)** adds bounded, teacher-referenced separation between concept-conditioned predictions. It preserves the useful shared class while explicitly discouraging one concept token from producing the residual associated with a peer token. **Balanced concept batching** places one sample from every logical character in each optimizer batch. **Adaptive Dataset Rotation** divides each logical dataset into deterministic micro-shards and changes the active evidence at optimizer-step boundaries. Rotation may be manual, periodic, or driven by timestep-normalized reconstruction-loss behavior.

The combined proposal is not “negative prompting during training,” nor is it Direct Preference Optimization. It is a multi-objective LoRA training system:

1. learn each concept from its own images;
2. retain the common parent class;
3. separate each concept from explicitly named peers;
4. preserve peer behavior while another concept is active; and
5. refresh the visible evidence before a small dataset becomes the adapter’s entire world.

The central hypothesis is that bounded relational supervision plus controlled forgetting can improve identity separation in a single multi-concept LoRA without requiring comparative image pairs.

---

## 1. Motivation

Subject-driven diffusion training usually binds a token to a small image collection. Prior work established both parameter-efficient adaptation and the value of class preservation: LoRA freezes base weights and learns low-rank updates; DreamBooth binds a unique identifier to a subject while preserving a broader class prior; and Custom Diffusion explicitly considers joint multi-concept customization. These methods make personalization practical, but multi-concept identity collision remains a distinct training problem.

Consider two datasets:

- dataset A contains Amber and uses the token `amber`;
- dataset B contains Loren and uses the token `loren`;
- both subjects belong to the parent class `woman`.

Standard captions can teach:

> Amber is a woman.

and:

> Loren is a woman.

They do not directly teach:

> Amber is not Loren.

or:

> Loren is not Amber.

That missing relation matters because the same low-rank adapter must store both concepts. If the easiest shared explanation of both datasets is “a particular kind of woman,” the optimizer has no inherent obligation to place a clean boundary between the two identities. Different captions, poses, environments, and class descriptors help, but their separation pressure is accidental rather than explicit.

The proposal here treats identity as relational. A concept is learned not only by attraction to its own training target, but also by bounded repulsion from named peers inside the same adapter.

---

## 2. The Core Statement: X Is Y but Not Z

Let:

- \(X\) be the active concept token;
- \(Z\) be a peer concept token;
- \(Y\) be their parent class;
- \(x_t\) be the same noisy latent at diffusion timestep \(t\);
- \(f_\theta\) be the current model with the trainable LoRA;
- \(f_T\) be a detached teacher state.

For an Amber training image, the ordinary reconstruction path evaluates a prompt containing Amber’s token. A peer path constructs a counterfactual caption by replacing the active token with Loren’s token while retaining the rest of the caption. For example:

```text
amber, a woman standing beside a window
```

becomes:

```text
loren, a woman standing beside a window
```

Both paths see the same noisy latent and the same timestep. The changed concept token is therefore the principal semantic difference in the comparison.

Define:

\[
p_X = f_\theta(x_t, c_X, t)
\]

as the current positive prediction and:

\[
p_Z = \operatorname{stopgrad}(f_T(x_t, c_Z, t))
\]

as the detached peer prediction. When a parent-class prediction is available, define:

\[
p_Y = \operatorname{stopgrad}(f_B(x_t, c_Y, t))
\]

and use residuals:

\[
d_X = p_X - p_Y, \qquad d_Z = p_Z - p_Y.
\]

This is best understood as an experimentally useful proxy for concept-specific influence, not a claim that diffusion predictions contain a perfectly separable “identity vector.” The parent-class subtraction asks the separation term to reason about what remains after common class behavior is accounted for.

When no class anchor is configured, the implementation compares the raw predictions. This is supported, but the class-anchored interpretation is the clearer realization of “X is Y but not Z.”

### 2.1 What receives gradients

Only the positive/current prediction receives gradients from the separation loss. The peer teacher and class anchor are detached. This asymmetry prevents the two concepts from simply fleeing each other through a moving, mutually destabilizing objective in the same backward graph.

### 2.2 Peer discovery

Each non-regularization dataset resolves an effective concept token in this order:

1. dataset trigger word;
2. non-empty dataset default caption;
3. global trigger word.

With automatic peers enabled, tokens from other logical concept groups become candidate peers. Matching resolved tokens define one semantic subject even when its evidence is split across several physical folders. Those same-token folders are not made peers merely because they remain separately rotatable sources. Per-dataset peer lists can override automatic discovery, while a global peer list can extend it.

In a two-concept run, the relation is symmetric by construction:

```text
amber -> peer: loren
loren -> peer: amber
```

With more concepts, a ready peer is selected from the active concept’s candidate list. Peer-readiness gates can delay comparisons until the peer has received a minimum amount of ordinary training.

---

## 3. Bounded Inverse DOP Objectives

The implementation supplies three separation modes. All use elementwise root-mean-square measurements so their scale is stable across spatial resolutions and image/video tensor ranks. A minimum peer-residual norm disables the loss when the teacher has no meaningful signal for the peer.

Let:

\[
\operatorname{rms}(v)=\sqrt{\operatorname{mean}(v^2)+\epsilon^2}
\]

and let \(m\) be the configured margin.

### 3.1 Margin repulsion

The default mode penalizes the positive and peer residuals only while they are closer than the desired RMS margin:

\[
L_{\text{margin}} = \left[\max\left(0, m-\operatorname{rms}(d_X-d_Z)\right)\right]^2.
\]

Once the required separation is reached, the gradient becomes exactly zero. This is an important property: the objective asks for enough distinction, not infinite opposition. Shared features are allowed to remain shared.

### 3.2 Orthogonal delta

The second mode limits positive alignment between residual directions:

\[
\cos(d_X,d_Z)=
\frac{\operatorname{mean}(d_Xd_Z)}
{\operatorname{rms}(d_X)\operatorname{rms}(d_Z)}
\]

\[
L_{\text{orth}} = [\max(0, \cos(d_X,d_Z)-m)]^2.
\]

This mode discourages the current concept from reusing too much of the peer’s residual direction. The margin controls how much similarity remains acceptable; a zero margin requests non-positive alignment, while a positive margin permits some shared direction.

### 3.3 Negative-guidance target

The third mode constructs a detached target shifted away from the peer direction. If:

\[
e_Z = d_Z / \operatorname{rms}(d_Z),
\]

the implementation calculates a bounded shift from the positive projection onto \(e_Z\) and any remaining distance-margin violation. The shift magnitude is clamped to \(m\), and the current prediction is trained toward the shifted target with mean-squared error.

This mode behaves more like a local negative-guidance step while still using the teacher’s peer response rather than a free-form negative prompt.

### 3.4 Cold-peer suppression

If:

\[
\operatorname{rms}(d_Z) < \tau,
\]

where \(\tau\) is `inverse_dop_min_delta_norm`, the separation loss is exactly zero. A teacher that does not yet express the peer strongly should not be trusted to define the direction from which the active concept must separate.

### 3.5 Total objective

For ordinary training, the conceptual total is:

\[
L = L_{\text{recon}}
+ \lambda_{\text{DOP}}L_{\text{class-preserve}}
+ \lambda_{\text{inv}}L_{\text{inverse}}
+ \lambda_{\text{peer}}L_{\text{peer-preserve}}.
\]

Not every term must be active. `inverse_dop_multiplier` controls separation strength. The ordinary reconstruction objective remains the primary attraction to the active dataset.

---

## 4. Teacher Sources and Peer Preservation

Inverse DOP supports four detached peer teachers:

- **EMA:** running exponential-moving-average weights provide a smoother reference;
- **periodic snapshot:** a CPU-backed copy of trainable parameters is refreshed at a configured interval;
- **base:** the adapter is disabled, using the frozen base model’s response;
- **current LoRA:** the live adapter is evaluated under `no_grad`.

These sources answer different questions. A base teacher is useful when the peer is already known by the base model. EMA and periodic snapshots are more appropriate when peers are newly learned tokens whose meaning exists primarily inside the current training run. A live-LoRA teacher is maximally current but also moves with the student.

Optional **negative-peer preservation** performs a second check. After separating the active prediction from the detached peer teacher, the live LoRA is evaluated on the peer prompt and anchored back to that teacher with MSE. In plain language:

> While learning that Amber is not Loren, do not accomplish the task by destroying Loren.

This term is probabilistic and separately weighted. It cannot be used with the live LoRA itself as teacher because that would make the preservation target self-referential.

---

## 5. Adaptive Dataset Rotation

Inverse DOP addresses relational identity. Dataset rotation addresses exposure and memorization dynamics.

The motivating workflow comes from practical small-dataset LoRA training: present a limited set of images, observe which features become overemphasized, reduce that evidence, and bring other evidence forward. Forgetfulness is not treated solely as a defect. Within limits, it becomes a control surface that prevents the adapter from settling too comfortably onto one small slice of the concept.

### 5.1 Logical datasets and micro-shards

Semantic identity and physical evidence are tracked separately. The resolved special token defines the logical subject used for batch membership and loss accounting, while every source folder retains its own rotation identity. A source can itself be deterministically divided into micro-shards defined by target size or shard count. The subject's virtual rotation sequence is the ordered combination of all of its physical sources and their local shards. Three partition strategies are available:

- **bucket-stratified:** shuffle within aspect-ratio groups and deal examples across shards;
- **random:** deterministic seeded random assignment;
- **sequential:** sorted contiguous partitioning.

Bucket-stratified partitioning is the default because a shard that accidentally contains only one aspect ratio can distort both batching and loss behavior. Existing latent and text-embedding caches remain usable; rotation changes which cached examples are sampled, not the model weights, optimizer, or training process.

Each logical subject has its own active source/shard pair. Six folders carrying only `amber` and `loren` therefore create two optimizer-batch subjects but six independently preserved evidence sources. Amber can rotate from `amber_0` to `amber_1` while Loren remains on `loren_0`. Rotation refreshes evidence within a concept; it does not require removing the other concept from training.

### 5.2 Balanced concept batches and exact groups

Multi-character separation is easier to reason about when every optimizer batch contains the same concept membership. If a run contains (N) logical characters, balanced batching sets the effective training batch size to (N) and asks the data plane for one geometry-compatible item from each character. Two characters therefore produce a two-item batch: one Amber item and one Loren item. The trainer, loss functions, caches, and model lifecycle remain unchanged; only the final sampler handoff is coordinated.

Each local dataset first manufactures one-item bucket batches. A cross-concept batch sampler intersects their active resolution/aspect buckets and yields one global index per logical character from a common bucket. This keeps the resulting tensors stackable while preventing an ordinary batch size of two from becoming two samples of whichever dataset happened to be selected first.

The reference group size is 24 unique source objects per character. Only complete groups participate. If Amber contains 26 images and Loren contains 50, each active source/shard exposes 24 objects; the remaining objects stay in reserve or in another complete rotation group. If one character cannot supply a complete group, setup stops with a concrete count rather than silently creating a short group. This makes dataset imbalance visible and keeps per-step character exposure equal even when their total source pools are not.

### 5.3 Geometry normalization as dataset preparation

Balanced sampling requires a compatible tensor geometry. The dataset page therefore includes an **Auto Size** preparation operation for still images. It previews the average and worst area removed by a centered square crop, suggests a common square side from the median short edge, and lets the operator choose another resolution before applying anything. FFmpeg performs a largest-possible centered square crop followed by Lanczos scaling. Captions are untouched, files are processed sequentially, and an original is replaced only after its new file has been written successfully. Matching latent, CLIP-vision, and text-embedding cache entries are invalidated so the next training run cannot silently reuse pre-crop tensors.

Square normalization is useful beyond tensor compatibility. Very wide character-training frames often contain peripheral people or unrelated scene evidence; removing those edges can reduce stray identity signals while increasing the fraction of each image devoted to the intended subject. This is a compositional heuristic rather than semantic segmentation, but it couples a necessary geometry operation with a plausible signal-density benefit.

### 5.4 Safe switching

Shard changes occur at optimizer-step boundaries. The sampler is invalidated for the affected dataset and begins drawing from its new active range. With persistent data-loader workers, already-prefetched batches may belong to the previous shard, so strict stale-batch detection drops those batches rather than silently training on evidence that is supposed to have left the stage.

Rotation state—including active shard, switch count, loss history, sampling weights, and timestep-normalization state—is checkpointed so a resumed run does not forget its curriculum.

### 5.5 Rotation order

After a trigger, the next shard may be selected by:

- round-robin order;
- random selection without immediately repeating the current shard;
- highest last observed loss, preferring unvisited shards first.

The last policy turns rotation into a coarse form of hard-evidence revisiting: return to the shard that appears least settled rather than advancing blindly.

---

## 6. Loss-Aware Rotation

Diffusion loss depends strongly on timestep. A raw loss spike may mean “this batch was difficult,” but it may also mean “this batch landed at a noisier part of the schedule.” Using raw loss alone to trigger curriculum changes can therefore confuse timestep difficulty with dataset learning.

### 6.1 Timestep-bin normalization

For each logical dataset, normalized timestep \(t/T\) is assigned to one of several bins. Each bin maintains an exponential moving estimate of its typical raw loss. Once at least two bins are populated, the current loss is scaled relative to the mean populated-bin loss:

\[
s_b = \frac{\mu_b}{\operatorname{mean}_j(\mu_j)},
\qquad
\tilde{\ell}=\ell/s_b.
\]

The scale is clamped to prevent extreme corrections. The normalizer persists across shard changes, allowing a newly activated shard to inherit the logical dataset’s learned timestep-difficulty profile.

This transformation is mean-preserving in intent: it removes systematic timestep bias without erasing uniform improvement across the dataset.

### 6.2 Clean control signal

The rotation controller records per-sample reconstruction loss before Inverse DOP, class-preservation, or peer-preservation penalties are added. This isolation is essential. Increasing a separation multiplier must not make the scheduler believe that the image dataset itself has become harder.

Regularization samples and stale-shard samples are excluded from rotation accounting. Loss records retain dataset and shard provenance, allowing each concept line to advance only when that concept actually contributes training evidence.

### 6.3 Trigger modes

Rotation can be driven by several policies:

- **manual:** rotate only through the UI or command file;
- **fixed interval:** rotate after a fixed number of active steps;
- **plateau:** compare consecutive rolling windows and rotate when relative improvement falls below a threshold;
- **slope:** fit an ordinary least-squares loss slope and rotate when descent becomes too flat;
- **relative drop:** rotate after sufficient improvement from the shard’s warmup baseline;
- **absolute threshold:** rotate when rolling loss falls below a chosen value;
- **maximum steps:** force rotation as a safety ceiling regardless of the primary automatic mode.

Minimum steps, warmup, patience, optional loss-variance gating, and optional confidence bounds prevent a single lucky or noisy batch from causing a switch.

These policies encode different interpretations of “the model is comfortable”:

- plateau and slope detect diminishing returns;
- relative drop and absolute threshold detect sufficient learning;
- fixed interval enforces exposure diversity without interpreting the loss.

No one trigger is universally correct. Their value is empirical and may differ by architecture, scheduler, dataset size, and LoRA capacity.

---

## 7. Dynamic Concept Rebalancing

Shard rotation changes evidence within a concept. Dynamic sampling weights change attention between concepts.

For every participating logical dataset \(d\), the controller compares its persistent EMA loss with its warmup baseline:

\[
r_d = \frac{\operatorname{EMA}_d}{\operatorname{baseline}_d}.
\]

It then normalizes that drift ratio against the mean ratio across participating datasets. A concept whose loss remains high relative to its own baseline receives a higher target sampling weight; a concept that is converging more easily backs off. Temperature controls the response, EMA smoothing prevents abrupt jumps, and minimum/maximum weights bound the result.

This makes the system two-dimensional:

| Mechanism | Question answered |
|---|---|
| Micro-shard rotation | Which evidence for this concept should be visible now? |
| Dynamic sampling weight | How often should this concept appear relative to the others? |

The distinction matters. Rotating Loren’s images does not inherently increase Loren’s share of training, and increasing Loren’s weight does not refresh an overlearned shard.

Exact balanced concept batches deliberately hold the between-concept frequency at one item each. In that mode dynamic sampling weights do not alter character frequency; they remain available to the older unbalanced sampler. This is an intentional trade: balanced mode prioritizes symmetric comparative evidence, while weighted mode prioritizes adaptive attention between concepts.

---

## 8. Why the Two Mechanisms Belong Together

Inverse DOP and adaptive rotation address different failure modes.

Without relational separation, rotating images may still teach two tokens toward overlapping identity solutions. Without evidence rotation, a separation objective may distinguish concepts using incidental details repeated in a fixed small dataset—background, clothing, crop style, or lighting—rather than stable identity.

Together they create a repeated test:

1. reconstruct the active subject from current evidence;
2. preserve the common class;
3. separate the subject from a learned peer;
4. preserve that peer rather than erasing it;
5. replace the evidence and ask whether the distinction survives.

The phrase “keep the model on its toes” can be stated more formally as **non-stationary evidence under persistent relational constraints**. The adapter sees a changing subset of positive examples, while the identity relation remains stable. A distinction based only on one shard’s accidental correlations should become less useful when the shard changes; a distinction that generalizes across the person should continue to reduce the combined objective.

This remains a hypothesis. Rotation can also produce forgetting, oscillation, or underexposure if shards are too small or switches are too aggressive. The mechanism is designed to make that tradeoff observable and controllable, not to declare it solved in advance.

---

## 9. Reference Configuration Pattern

The following abbreviated pattern illustrates two same-class concepts. Exact field placement should follow the AI Toolkit job schema generated by the UI.

```yaml
datasets:
  - folder_path: /data/amber
    trigger_word: amber
    diff_output_preservation_class: woman
    rotation_dataset_id: amber
    rotation_label: Amber
    rotation:
      enabled: true
      shard_size: 24
      shard_strategy: bucket_stratified
      trigger_mode: plateau
      rotation_order: highest_last_loss
      min_steps_per_shard: 30
      window_size: 20
      compare_window_size: 20
      patience: 2
      timestep_normalize: true

  - folder_path: /data/loren
    trigger_word: loren
    diff_output_preservation_class: woman
    rotation_dataset_id: loren
    rotation_label: Loren
    rotation:
      enabled: true
      shard_size: 24
      shard_strategy: bucket_stratified
      trigger_mode: plateau
      rotation_order: highest_last_loss
      min_steps_per_shard: 30
      window_size: 20
      compare_window_size: 20
      patience: 2
      timestep_normalize: true

train:
  inverse_dop: true
  inverse_dop_balanced_batches: true
  inverse_dop_batch_mode: balanced  # balanced | round_robin | standard
  inverse_dop_group_size: 24
  inverse_dop_auto_peers: true
  inverse_dop_teacher_source: ema
  inverse_dop_mode: margin_repulsion
  inverse_dop_multiplier: 0.5
  inverse_dop_margin: 0.25
  inverse_dop_start_step: 50
  inverse_dop_peer_min_steps: 0
  inverse_dop_min_delta_norm: 0.05
  inverse_dop_preserve_negative: true
  inverse_dop_preserve_multiplier: 0.5
  inverse_dop_preserve_prob: 1.0
  ema_config:
    use_ema: true
```

This is an explanatory configuration, not a claim that these defaults are optimal. Balanced mode automatically sets the effective batch size from the number of logical characters and activates independent rotation for their non-regularization datasets. The group size should be selected in relation to aspect-ratio diversity, dataset size, available memory, and the rate at which a model normally begins to overfit the concept.

---

## 10. Evaluation Protocol

A credible result requires more than attractive cherry-picked samples. The first live run can establish that the machinery operates end to end, but the method should be evaluated against ablations.

### 10.1 Minimum ablation matrix

Train from the same base, seed family, datasets, captions, step budget, optimizer, and LoRA configuration:

| Run | Inverse DOP | Rotation | Dynamic weights |
|---|---:|---:|---:|
| A | No | No | No |
| B | Yes | No | No |
| C | No | Yes | No |
| D | Yes | Yes | No |
| E | Yes | Yes | Yes |

If compute permits, repeat with multiple seeds. Comparing one experimental run to memory of a previous workflow is useful for exploration but insufficient for a paper claim.

### 10.2 Prompt families

Evaluation prompts should include:

1. **single-concept identity:** Amber alone and Loren alone;
2. **shared-class prompts:** each token in the same generic “woman” contexts;
3. **matched contexts:** identical prompt templates with only the token changed;
4. **co-occurrence:** both subjects requested together;
5. **attribute transfer:** swap clothing, setting, pose, camera, and style;
6. **adversarial similarity:** prompts that remove dataset-specific background or wardrobe cues;
7. **class-only preservation:** “a woman” without either token;
8. **token omission:** ensure the LoRA does not inject either subject unasked.

### 10.3 Measurements

Useful measurements include:

- blinded human identity classification;
- face-embedding similarity to held-out references, when appropriate and consented;
- cross-identity confusion rate;
- prompt adherence and class preservation;
- diversity within each identity;
- co-occurrence success without face or feature exchange;
- loss trajectory per logical dataset;
- Inverse DOP distance, cosine, active fraction, and preservation loss;
- rotation events, active shard, steps per shard, and sampling weight;
- recovery after switching away from and back to a concept.

The key metric is not simply “does Amber look good?” It is whether Amber looks like Amber more often than Loren, whether Loren looks like Loren more often than Amber, and whether both retain the shared semantics expected of the parent class.

### 10.4 Checkpoint trajectory

Evaluate a sequence of checkpoints rather than only the final adapter. Multi-concept separation may peak before total reconstruction loss bottoms out. Frequent retained checkpoints make it possible to identify:

- onset of recognizable identity;
- best joint separation;
- first evidence of cross-concept contamination;
- overtraining or loss of class flexibility;
- whether rotation restores a drifting concept.

---

## 11. Current Evidence

At the time of this draft, the following have been demonstrated:

- deterministic sharding and independent per-dataset rotation;
- exact complete groups with unmatched source objects held in reserve;
- effective batch-size derivation from logical character count;
- one geometry-compatible sample per logical character in an actual mixed tensor batch;
- dataset-page square-crop preview and atomic FFmpeg replacement with caption preservation;
- manual and loss-driven rotation control paths;
- timestep-bin loss normalization;
- dynamic bounded sampling weights;
- concept-token and peer-token resolution;
- cached peer text embeddings for unloaded text encoders;
- detached base, EMA, live-LoRA, and periodic-snapshot teachers;
- three bounded separation formulations;
- peer-preservation loss;
- checkpoint persistence for rotation and Inverse DOP state;
- CPU tests for loss behavior, gradient isolation, cross-resolution invariance, state restoration, and trainer integration;
- a live BF16 two-character run completing model load, two-dataset cache construction, text-encoder unload, baseline sampling, and entry into optimization.

At the time of this draft, the following have **not** yet been demonstrated:

- statistically reliable improvement over ordinary multi-concept LoRA training;
- a generally optimal loss mode, margin, or multiplier;
- a generally optimal shard size or trigger policy;
- successful composition of more than two closely related identities;
- robustness across model families;
- long-run absence of identity leakage;
- superiority of loss-driven rotation over a simple fixed schedule.

This separation between engineering validation and model-quality validation is intentional.

---

## 12. Failure Modes and Limits

### 12.1 False separation

The adapter may distinguish concepts by clothing, background, photographic style, or caption habits instead of identity. Diverse, balanced shards and matched evaluation prompts are necessary to expose this.

### 12.2 Excessive repulsion

If margin or multiplier is too strong, the model may discard legitimate shared features, reduce prompt flexibility, or produce caricatured differences. Bounded losses stop pushing past a configured condition, but a poor condition can still be harmful.

### 12.3 Weak or stale teacher

A peer teacher that does not yet understand the peer provides a meaningless direction. Readiness counters, minimum residual norm, EMA, and snapshots reduce this risk but do not eliminate it.

### 12.4 Oscillation

Aggressive rotation can cause each concept or shard to improve only while active and decay while absent. Per-concept loss lines and return-to-shard behavior should be examined for sawtooth patterns.

### 12.5 Small-shard bias

Very small shards may have poor aspect-ratio coverage, repeated padded examples, or unusually easy/hard content. Micro-shards should be large enough to remain representative.

### 12.6 Loss is not identity

Reconstruction loss is a training signal, not a complete perceptual identity metric. A falling line does not prove that a subject is recognizable, and a higher line does not necessarily mean worse generations.

### 12.7 Scaling with peer count

The current implementation selects a peer rather than evaluating every peer on every sample. This keeps compute bounded, but it means pairwise coverage becomes sparser as concept count increases. Scheduling and hard-peer mining are natural future work.

---

## 13. Future Work

Promising extensions include:

- hard-peer selection based on measured residual similarity or confusion;
- a pairwise confusion matrix accumulated during training;
- automatic margin adaptation based on peer maturity;
- rotation policies driven by held-out validation rather than training loss;
- concept-specific LoRA subspaces or low-rank allocation;
- explicit co-occurrence training for two named concepts in one image;
- identity-aware sample evaluation at checkpoint time;
- rotation based on feature coverage rather than only loss;
- teacher ensembles combining EMA stability with current peer knowledge;
- controlled studies of random, plateau, slope, and highest-loss revisit policies.

The broader research question is whether controlled non-stationarity can function as regularization for small generative datasets: not merely augmenting an image, but changing which evidence exists in the optimizer’s immediate world.

---

## 14. Conclusion

Multi-concept LoRA training is not only a problem of teaching several names. It is a problem of teaching boundaries inside shared semantics.

The statement:

> Amber is a woman but is not Loren.

contains three pieces of supervision: identity, class membership, and exclusion. Ordinary reconstruction strongly supplies identity, class preservation supplies membership, and Inverse DOP supplies bounded exclusion. Adaptive dataset rotation then repeatedly changes the evidence from which those statements must remain true.

The proposal does not attempt to make concepts unrelated. Amber and Loren should continue sharing the model’s understanding of women, people, faces, poses, clothing, lighting, and scenes. It asks only that the adapter retain enough concept-specific structure to answer the simplest relational test:

> If changing only the name changes who should appear, does the model know the difference?

If controlled experiments confirm that it does, this system offers a practical path from single-subject LoRA personalization toward compact adapters containing multiple distinct, composable concepts.

---

## References

1. Hu, E. J., et al. “LoRA: Low-Rank Adaptation of Large Language Models.” arXiv:2106.09685, 2021. <https://arxiv.org/abs/2106.09685>
2. Ruiz, N., et al. “DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation.” arXiv:2208.12242, 2022. <https://arxiv.org/abs/2208.12242>
3. Kumari, N., et al. “Multi-Concept Customization of Text-to-Image Diffusion.” arXiv:2212.04488, 2022. <https://arxiv.org/abs/2212.04488>

---

## Terminology Note

**Inverse DOP** in this document means Inverse Differential Output Preservation, the implementation name used by this experimental branch. It is not **DPO**, Direct Preference Optimization. No ranked image pairs, chosen/rejected outputs, or preference model are required by this method.
