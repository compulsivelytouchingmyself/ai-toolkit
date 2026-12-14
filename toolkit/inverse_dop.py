from contextlib import contextmanager
import random
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F

from toolkit.dto import DTO


def _unwrap_tensor(x: torch.Tensor) -> torch.Tensor:
    if isinstance(x, DTO):
        return x.tensor
    return x


def resolve_dataset_concept_token(
    dataset_config,
    global_trigger_word: Optional[str] = None,
) -> Optional[str]:
    """Resolve the effective concept token for one dataset.

    Priority order for non-regularization datasets:
      1. dataset.trigger_word
      2. dataset.default_caption (when non-empty)
      3. global trigger_word
    """
    if getattr(dataset_config, 'is_reg', False):
        return None
    for candidate in (
        getattr(dataset_config, 'trigger_word', None),
        getattr(dataset_config, 'default_caption', None),
        global_trigger_word,
    ):
        if candidate is not None:
            stripped = str(candidate).strip()
            if stripped != '':
                return stripped
    return None


def resolve_dataset_peer_tokens(
    dataset_configs: list,
    train_config,
    global_trigger_word: Optional[str] = None,
) -> Dict[str, dict]:
    """Resolve concept tokens and negative peer tokens across datasets.

    Populates `concept_token`, `inverse_dop`, and `inverse_dop_peer_tokens`
    on each DatasetConfig and returns metadata indexed by concept token.
    """
    peer_info: Dict[str, dict] = {}
    for idx, ds in enumerate(dataset_configs):
        if getattr(ds, 'is_reg', False):
            ds.concept_token = None
            ds.inverse_dop = False
            ds.inverse_dop_peer_tokens = []
            continue
        tok = resolve_dataset_concept_token(ds, global_trigger_word=global_trigger_word)
        ds.concept_token = tok
        if tok:
            ds_id = getattr(ds, 'rotation_dataset_id', None) or f"dataset_{idx}"
            entry = peer_info.setdefault(
                tok,
                {
                    'dataset_ids': [],
                    'dop_class': getattr(ds, 'diff_output_preservation_class', '') or '',
                },
            )
            if ds_id not in entry['dataset_ids']:
                entry['dataset_ids'].append(ds_id)
            if not entry['dop_class'] and getattr(ds, 'diff_output_preservation_class', ''):
                entry['dop_class'] = ds.diff_output_preservation_class

    if not getattr(train_config, 'inverse_dop', False):
        for ds in dataset_configs:
            ds.inverse_dop = False
            ds.inverse_dop_peer_tokens = []
        return peer_info

    global_peers = [
        str(t).strip()
        for t in (getattr(train_config, 'inverse_dop_tokens', None) or [])
        if str(t).strip()
    ]
    auto_peers = bool(getattr(train_config, 'inverse_dop_auto_peers', True))

    for idx, ds in enumerate(dataset_configs):
        if getattr(ds, 'is_reg', False):
            continue
        ds.inverse_dop = True
        own_tok = ds.concept_token
        own_group = getattr(ds, 'rotation_dataset_id', None)

        explicit_ds_peers = getattr(ds, 'inverse_dop_tokens', None)
        if explicit_ds_peers is not None:
            candidates = list(explicit_ds_peers)
        else:
            candidates = []
            if auto_peers:
                for j, other in enumerate(dataset_configs):
                    if j == idx or getattr(other, 'is_reg', False):
                        continue
                    other_group = getattr(other, 'rotation_dataset_id', None)
                    if own_group is not None and other_group is not None and own_group == other_group:
                        continue
                    other_tok = getattr(other, 'concept_token', None)
                    if other_tok:
                        candidates.append(other_tok)
            candidates.extend(global_peers)

        deduped: List[str] = []
        seen = set()
        for tok in candidates:
            s = str(tok).strip()
            if not s or s == own_tok or s in seen:
                continue
            seen.add(s)
            deduped.append(s)
        ds.inverse_dop_peer_tokens = deduped

    return peer_info


def build_peer_caption(
    caption: Optional[str],
    concept_token: Optional[str],
    peer_token: str,
) -> str:
    """Substitute the active concept token with a negative peer token."""
    caption_str = '' if caption is None else str(caption)
    if concept_token and concept_token in caption_str:
        return caption_str.replace(concept_token, peer_token)
    if caption_str.strip() == '':
        return peer_token
    if peer_token in caption_str:
        return caption_str
    return f"{peer_token}, {caption_str}"


def compute_inverse_dop_loss(
    pos_pred: torch.Tensor,
    neg_pred: torch.Tensor,
    anchor_pred: Optional[torch.Tensor] = None,
    mode: str = 'margin_repulsion',
    margin: float = 0.25,
    min_delta_norm: float = 0.05,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute a bounded, elementwise RMS-normalized Inverse DOP separation loss.

    When `anchor_pred` (the parent-class or base prediction) is supplied,
    `delta_pos = pos_pred - anchor_pred` and `delta_neg = neg_pred - anchor_pred`
    are used as an experimentally testable proxy for concept-specific residuals
    rather than an assumed pure identity vector; without `anchor_pred`, raw
    predictions are compared directly. `neg_pred` and `anchor_pred` are always
    strictly detached.
    """
    pos = _unwrap_tensor(pos_pred).float()
    neg = _unwrap_tensor(neg_pred).detach().float()
    anchor = _unwrap_tensor(anchor_pred).detach().float() if anchor_pred is not None else None

    batch_size = pos.shape[0]
    if anchor is not None:
        delta_pos = (pos - anchor).reshape(batch_size, -1)
        delta_neg = (neg - anchor).reshape(batch_size, -1)
    else:
        delta_pos = pos.reshape(batch_size, -1)
        delta_neg = neg.reshape(batch_size, -1)

    eps_sq = eps * eps
    pos_rms = torch.sqrt((delta_pos * delta_pos).mean(dim=1) + eps_sq)
    neg_rms = torch.sqrt((delta_neg * delta_neg).mean(dim=1) + eps_sq)
    diff_rms = torch.sqrt(((delta_pos - delta_neg) ** 2).mean(dim=1) + eps_sq)
    cos = (delta_pos * delta_neg).mean(dim=1) / (pos_rms * neg_rms)

    active_mask = neg_rms >= float(min_delta_norm)
    active_fraction = float(active_mask.float().mean().item())

    if not bool(torch.any(active_mask)):
        zero_loss = pos.sum() * 0.0
        diagnostics = {
            'loss/inverse_dop': 0.0,
            'inverse_dop/cosine_to_neg': float(cos.detach().mean().item()),
            'inverse_dop/dist_to_neg': float(diff_rms.detach().mean().item()),
            'inverse_dop/peer_delta_norm': float(neg_rms.detach().mean().item()),
            'inverse_dop/active_fraction': 0.0,
        }
        return zero_loss, diagnostics

    margin_val = float(margin)
    if mode == 'margin_repulsion':
        per_sample = F.relu(margin_val - diff_rms).pow(2)
    elif mode == 'orthogonal_delta':
        per_sample = F.relu(cos - margin_val).pow(2)
    elif mode == 'negative_guidance_target':
        e_neg = delta_neg / neg_rms.unsqueeze(1)
        proj = (delta_pos.detach() * e_neg).mean(dim=1)
        dist_det = diff_rms.detach()
        shift_mag = torch.clamp(F.relu(proj) + F.relu(margin_val - dist_det), max=margin_val)
        target = (pos.detach().reshape(batch_size, -1) - shift_mag.unsqueeze(1) * e_neg).detach()
        per_sample = ((pos.reshape(batch_size, -1) - target) ** 2).mean(dim=1)
    else:
        raise ValueError(f"Unsupported inverse_dop_mode: {mode}")

    mask_f = active_mask.float()
    loss = (per_sample * mask_f).sum() / mask_f.sum().clamp(min=1.0)

    diagnostics = {
        'loss/inverse_dop': float(loss.detach().item()),
        'inverse_dop/cosine_to_neg': float(cos.detach().mean().item()),
        'inverse_dop/dist_to_neg': float(diff_rms.detach().mean().item()),
        'inverse_dop/peer_delta_norm': float(neg_rms.detach().mean().item()),
        'inverse_dop/active_fraction': active_fraction,
    }
    return loss, diagnostics


class PeriodicLoRASnapshot:
    """CPU-backed snapshot of trainable parameters for safe out-of-graph teacher evaluation."""

    def __init__(self):
        self.snapshot_params: Optional[List[torch.Tensor]] = None
        self.last_snapshot_step: Optional[int] = None

    @property
    def has_snapshot(self) -> bool:
        return self.snapshot_params is not None and len(self.snapshot_params) > 0

    def update(self, params: Iterable[torch.nn.Parameter], step: int) -> None:
        self.snapshot_params = [p.detach().cpu().clone() for p in params]
        self.last_snapshot_step = int(step)

    @contextmanager
    def apply_to(self, params: Iterable[torch.nn.Parameter]):
        if not self.has_snapshot:
            raise RuntimeError("PeriodicLoRASnapshot.apply_to called before any snapshot was taken")
        param_list = list(params)
        if len(param_list) != len(self.snapshot_params):
            raise RuntimeError(
                f"PeriodicLoRASnapshot parameter count mismatch: expected {len(self.snapshot_params)}, got {len(param_list)}"
            )
        with torch.no_grad():
            saved = [p.data.detach().clone() for p in param_list]
            try:
                for p, snap in zip(param_list, self.snapshot_params):
                    p.data.copy_(snap.to(device=p.device, dtype=p.dtype))
                yield
            finally:
                for p, orig in zip(param_list, saved):
                    p.data.copy_(orig)
                saved.clear()


class InverseDOPState:
    """Tracks per-concept step readiness and periodic snapshots independently of shard rotation."""

    def __init__(self, seed: int = 42):
        self.concept_steps: Dict[str, int] = {}
        self.snapshot: PeriodicLoRASnapshot = PeriodicLoRASnapshot()
        self._rng = random.Random(seed)

    def record_concept_step(self, batch_list: list) -> None:
        seen = set()
        for batch in batch_list:
            if batch is None:
                continue
            for fi in (getattr(batch, 'file_items', None) or []):
                if getattr(fi, 'is_reg', False):
                    continue
                tok = getattr(fi, 'concept_token', None) or getattr(fi, 'trigger_word', None)
                if tok:
                    s = str(tok).strip()
                    if s:
                        seen.add(s)
        for tok in seen:
            self.concept_steps[tok] = self.concept_steps.get(tok, 0) + 1

    def is_peer_ready(
        self,
        peer_token: str,
        step_num: int,
        start_step: int,
        peer_min_steps: int,
    ) -> bool:
        if int(step_num) < int(start_step):
            return False
        return self.concept_steps.get(peer_token, 0) >= int(peer_min_steps)

    def select_ready_peer(
        self,
        candidates: List[str],
        step_num: int,
        start_step: int,
        peer_min_steps: int,
    ) -> Optional[str]:
        if not candidates or int(step_num) < int(start_step):
            return None
        ready = [
            tok for tok in candidates
            if self.is_peer_ready(tok, step_num, start_step, peer_min_steps)
        ]
        if not ready:
            return None
        if len(ready) == 1:
            return ready[0]
        return self._rng.choice(ready)

    def state_dict(self) -> dict:
        return {
            'version': 1,
            'concept_steps': {str(k): int(v) for k, v in self.concept_steps.items()},
        }

    def load_state_dict(self, state: Optional[dict]) -> None:
        if not state or not isinstance(state, dict):
            return
        raw_steps = state.get('concept_steps', {})
        if isinstance(raw_steps, dict):
            self.concept_steps = {str(k): int(v) for k, v in raw_steps.items()}
