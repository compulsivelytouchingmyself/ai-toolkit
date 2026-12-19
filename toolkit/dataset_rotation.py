import json
import math
import random
from typing import Callable, Dict, List, Optional, Tuple, Union, TYPE_CHECKING

from torch.utils.data import ConcatDataset, Sampler

from toolkit.config_modules import DatasetRotationConfig
from toolkit.print import print_acc

if TYPE_CHECKING:
    from toolkit.data_loader import AiToolkitDataset
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
    from toolkit.dataloader_mixins import Bucket
    from toolkit.lazy_file_list import LazyFileList


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals)


def _sample_var(vals: List[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    m = _mean(vals)
    return sum((v - m) ** 2 for v in vals) / (n - 1)


def _ols_slope_and_se(vals: List[float]) -> Tuple[float, float]:
    n = len(vals)
    if n < 2:
        return 0.0, 0.0
    mean_x = 0.5 * (n - 1)
    mean_y = _mean(vals)
    sxx = 0.0
    sxy = 0.0
    for i, y in enumerate(vals):
        dx = i - mean_x
        sxx += dx * dx
        sxy += dx * (y - mean_y)
    if sxx <= 1e-12:
        return 0.0, 0.0
    beta = sxy / sxx
    if n < 3:
        return beta, 0.0
    sse = sum((y - (mean_y + beta * (i - mean_x))) ** 2 for i, y in enumerate(vals))
    se_beta = math.sqrt(max(0.0, (sse / (n - 2)) / sxx))
    return beta, se_beta


def extract_per_sample_loss_records(
    per_sample_loss,
    batch: Optional['DataLoaderBatchDTO'],
    timesteps=None,
    num_train_timesteps: float = 1000.0,
    item_indices: Optional[List[int]] = None,
) -> List[dict]:
    """Detach per-sample reconstruction losses on CPU and pair them with dataset provenance."""
    if per_sample_loss is None or batch is None:
        return []

    if hasattr(per_sample_loss, 'detach'):
        vals = [float(v) for v in per_sample_loss.detach().float().reshape(-1).cpu().tolist()]
    elif isinstance(per_sample_loss, (list, tuple)):
        vals = [float(v) for v in per_sample_loss]
    else:
        vals = [float(per_sample_loss)]

    if not vals:
        return []

    all_items = getattr(batch, 'file_items', None)
    if all_items and item_indices is not None:
        if len(item_indices) == 1 and len(vals) == len(all_items) and len(vals) > 1:
            sub_i = item_indices[0]
            if 0 <= sub_i < len(all_items):
                vals = [vals[sub_i]]
                file_items = [all_items[sub_i]]
            else:
                file_items = []
        else:
            file_items = [all_items[i] for i in item_indices if 0 <= i < len(all_items)]
    elif all_items:
        file_items = list(all_items)
    else:
        file_items = []

    scale = max(float(num_train_timesteps or 1000.0), 1.0)
    t_norms: List[Optional[float]] = [None] * len(vals)
    if timesteps is not None:
        if hasattr(timesteps, 'detach'):
            t_raw = [float(v) for v in timesteps.detach().float().reshape(-1).cpu().tolist()]
        elif isinstance(timesteps, (list, tuple)):
            t_raw = [float(v) for v in timesteps]
        else:
            t_raw = [float(timesteps)]
        if len(t_raw) == len(vals):
            for idx, tv in enumerate(t_raw):
                if math.isfinite(tv):
                    t_norms[idx] = min(1.0, max(0.0, tv / scale))
        elif len(t_raw) == 1 and math.isfinite(t_raw[0]):
            tn = min(1.0, max(0.0, t_raw[0] / scale))
            t_norms = [tn] * len(vals)

    records: List[dict] = []
    if file_items and len(file_items) == len(vals):
        for idx, fi in enumerate(file_items):
            val = vals[idx]
            if not math.isfinite(val):
                continue
            if getattr(fi, 'is_reg', False):
                continue
            dataset_id = getattr(fi, 'rotation_dataset_id', None)
            if not dataset_id:
                continue
            records.append({
                'dataset_id': dataset_id,
                'shard_id': getattr(fi, 'shard_id', None),
                'num_rotation_shards': getattr(fi, 'num_rotation_shards', None),
                'raw_loss': val,
                'timestep_norm': t_norms[idx],
            })
        return records

    if getattr(batch, 'is_reg', False) or (all_items and any(getattr(fi, 'is_reg', False) for fi in all_items)):
        return []

    dataset_id = getattr(batch, 'rotation_dataset_id', None)
    if not dataset_id:
        return []
    shard_id = getattr(batch, 'shard_id', None)
    num_rotation_shards = getattr(all_items[0], 'num_rotation_shards', None) if all_items else None
    for idx, val in enumerate(vals):
        if not math.isfinite(val):
            continue
        records.append({
            'dataset_id': dataset_id,
            'shard_id': shard_id,
            'num_rotation_shards': num_rotation_shards,
            'raw_loss': val,
            'timestep_norm': t_norms[idx],
        })
    return records


class TimestepBinNormalizer:
    """Mean-preserving per-dataset, per-timestep-bin loss normalizer.

    Persists across shard switches so learned timestep difficulty profiles carry
    immediately into newly activated shards without masking uniform improvement.
    """

    def __init__(
        self,
        num_bins: int = 10,
        ema_decay: float = 0.98,
        min_scale: float = 0.05,
        max_scale: float = 20.0,
    ):
        self.num_bins: int = max(1, int(num_bins))
        self.ema_decay: float = float(ema_decay)
        self.min_scale: float = float(min_scale)
        self.max_scale: float = float(max_scale)
        self.bin_means: List[Optional[float]] = [None] * self.num_bins
        self.bin_counts: List[int] = [0] * self.num_bins

    def normalize_and_update(self, raw_loss: float, timestep_norm: Optional[float]) -> float:
        raw_val = float(raw_loss)
        if not math.isfinite(raw_val) or timestep_norm is None or self.num_bins <= 1:
            return raw_val
        tn = float(timestep_norm)
        if not math.isfinite(tn):
            return raw_val
        t_clamped = min(1.0, max(0.0, tn))
        b = min(self.num_bins - 1, max(0, int(t_clamped * self.num_bins)))

        populated = [m for m in self.bin_means if m is not None and m > 0.0]
        cur_bin = self.bin_means[b]
        if cur_bin is not None and cur_bin > 0.0 and len(populated) >= 2:
            global_mean = max(sum(populated) / len(populated), 1e-8)
            scale = max(self.min_scale, min(self.max_scale, cur_bin / global_mean))
            norm_loss = raw_val / scale
        else:
            norm_loss = raw_val

        self.bin_counts[b] += 1
        if self.bin_means[b] is None:
            self.bin_means[b] = raw_val
        else:
            alpha = max(1.0 - self.ema_decay, 1.0 / self.bin_counts[b])
            self.bin_means[b] = (1.0 - alpha) * float(self.bin_means[b]) + alpha * raw_val

        return norm_loss

    def state_dict(self) -> dict:
        return {
            'num_bins': self.num_bins,
            'ema_decay': self.ema_decay,
            'bin_means': [float(m) if m is not None else None for m in self.bin_means],
            'bin_counts': [int(c) for c in self.bin_counts],
        }

    def load_state_dict(self, state: Optional[dict]) -> None:
        if not state or not isinstance(state, dict):
            return
        if int(state.get('num_bins', self.num_bins)) != self.num_bins:
            return
        bin_means = state.get('bin_means')
        bin_counts = state.get('bin_counts')
        if isinstance(bin_means, list) and len(bin_means) == self.num_bins:
            self.bin_means = [float(m) if m is not None else None for m in bin_means]
        if isinstance(bin_counts, list) and len(bin_counts) == self.num_bins:
            self.bin_counts = [int(c) for c in bin_counts]


def partition_file_list_to_shards(
    file_list: 'LazyFileList',
    rotation_config: DatasetRotationConfig,
) -> Tuple[int, List[int]]:
    """Deterministically partition a LazyFileList into independent shards.

    Copies of the same source media path (from flip_x, flip_y, or num_repeats)
    always share the same shard. Stratification uses the source image's raw
    aspect ratio so multi-resolution splits of a dataset assign identical shard
    membership for every path.
    """
    total_positions = len(file_list)
    if total_positions == 0:
        return 1, []

    pos_paths: List[str] = []
    unique_ar: Dict[str, float] = {}
    for pos in range(total_positions):
        rid = file_list.get_rid(pos)
        path = file_list.path(rid)
        pos_paths.append(path)
        if path not in unique_ar:
            w = int(file_list.width[rid])
            h = int(file_list.height[rid])
            unique_ar[path] = round(w / max(h, 1), 2)

    sorted_paths = sorted(unique_ar.keys())
    num_unique = len(sorted_paths)

    exact_shard_size = bool(
        getattr(rotation_config, 'exact_shard_size', False)
        and rotation_config.shard_size is not None
    )
    if rotation_config.num_shards is not None:
        num_shards = max(1, min(int(rotation_config.num_shards), num_unique))
    elif rotation_config.shard_size is not None:
        shard_size = max(1, int(rotation_config.shard_size))
        if exact_shard_size and num_unique >= shard_size:
            num_shards = max(1, num_unique // shard_size)
        else:
            num_shards = max(1, math.ceil(num_unique / shard_size))
    else:
        num_shards = 1

    if num_shards <= 1 and not (exact_shard_size and num_unique > int(rotation_config.shard_size)):
        return 1, [0] * total_positions

    rng = random.Random(int(rotation_config.shard_seed))
    strategy = rotation_config.shard_strategy

    path_to_shard: Dict[str, int] = {}
    active_capacity = (
        num_shards * int(rotation_config.shard_size)
        if exact_shard_size and num_unique >= int(rotation_config.shard_size)
        else num_unique
    )
    if strategy == 'bucket_stratified':
        ar_groups: Dict[float, List[str]] = {}
        for p in sorted_paths:
            ar_groups.setdefault(unique_ar[p], []).append(p)
        deal_idx = 0
        for ar_key in sorted(ar_groups.keys()):
            group = list(ar_groups[ar_key])
            rng.shuffle(group)
            for p in group:
                path_to_shard[p] = deal_idx % num_shards if deal_idx < active_capacity else -1
                deal_idx += 1
    elif strategy == 'random':
        shuffled = list(sorted_paths)
        rng.shuffle(shuffled)
        for idx, p in enumerate(shuffled):
            path_to_shard[p] = idx % num_shards if idx < active_capacity else -1
    elif strategy == 'sequential':
        q, r = divmod(active_capacity, num_shards)
        cursor = 0
        for sid in range(num_shards):
            size = q + (1 if sid < r else 0)
            for p in sorted_paths[cursor:cursor + size]:
                path_to_shard[p] = sid
            cursor += size
        for p in sorted_paths[cursor:]:
            path_to_shard[p] = -1
    else:
        raise ValueError(f"Unknown shard_strategy: {strategy}")

    pos_to_shard = [path_to_shard[p] for p in pos_paths]
    return num_shards, pos_to_shard


def build_sharded_batch_indices(
    buckets: Dict[str, 'Bucket'],
    batch_size: int,
    pos_to_shard: List[int],
    num_shards: int,
    dataset_label: str = "",
) -> Tuple[List[List[int]], List[int], Dict[int, Tuple[int, int]], int, List[int]]:
    """Build an immutable flat batch_indices list grouped into contiguous shard ranges.

    Empty shards (e.g. if all items were removed as unreadable) are compacted so
    every shard id in 0..actual_num_shards-1 has at least one batch.
    """
    raw_shard_batches: List[List[List[int]]] = [[] for _ in range(max(1, num_shards))]
    padded_warnings: List[Tuple[int, str, int]] = []

    for shard_id in range(max(1, num_shards)):
        for bucket_key, bucket in buckets.items():
            idx = [pos for pos in bucket.file_list_idx if pos_to_shard[pos] == shard_id]
            if not idx:
                continue
            batches = [idx[start_idx:start_idx + batch_size] for start_idx in range(0, len(idx), batch_size)]
            if batches and len(batches[-1]) < batch_size:
                last_batch = batches[-1]
                if batch_size > 1:
                    padded_warnings.append((shard_id, bucket_key, len(last_batch)))
                batches[-1] = last_batch + [
                    last_batch[i % len(last_batch)] for i in range(batch_size - len(last_batch))
                ]
            raw_shard_batches[shard_id].extend(batches)

    old_to_new: Dict[int, int] = {}
    batch_indices: List[List[int]] = []
    batch_shard_ids: List[int] = []
    shard_batch_ranges: Dict[int, Tuple[int, int]] = {}

    for old_sid, batches in enumerate(raw_shard_batches):
        if not batches:
            continue
        new_sid = len(shard_batch_ranges)
        old_to_new[old_sid] = new_sid
        start = len(batch_indices)
        batch_indices.extend(batches)
        batch_shard_ids.extend([new_sid] * len(batches))
        shard_batch_ranges[new_sid] = (start, len(batch_indices))

    actual_num_shards = len(shard_batch_ranges)
    if actual_num_shards == 0:
        actual_num_shards = 1
        shard_batch_ranges = {0: (0, 0)}

    remapped_pos_to_shard = [
        -1 if sid < 0 else old_to_new.get(sid, 0)
        for sid in pos_to_shard
    ]

    if padded_warnings:
        label = dataset_label or "dataset"
        sample_desc = ", ".join(
            f"shard {old_to_new.get(sid, sid)}/{bkey} (n={cnt}<{batch_size})"
            for sid, bkey, cnt in padded_warnings[:3]
        )
        extra = f" (+{len(padded_warnings) - 3} more)" if len(padded_warnings) > 3 else ""
        print_acc(
            f"[DatasetRotation] Warning: {label} padded incomplete bucket batches at batch_size={batch_size}: "
            f"{sample_desc}{extra}. Consider larger shard_size or fewer aspect buckets."
        )

    return batch_indices, batch_shard_ids, shard_batch_ranges, actual_num_shards, remapped_pos_to_shard


class DatasetRotationState:
    """Tracks independent rotation state and loss accounting for one logical dataset."""

    def __init__(
        self,
        dataset_id: str,
        label: str,
        num_shards: int,
        config: DatasetRotationConfig,
        source_shards: Optional[List[Tuple[str, str, int]]] = None,
    ):
        self.dataset_id: str = dataset_id
        self.label: str = label
        self.num_shards: int = max(1, int(num_shards))
        self.config: DatasetRotationConfig = config
        self.active_shard: int = 0
        self.steps_in_shard: int = 0
        self.switch_count: int = 0
        self.last_switch_step: int = 0
        self.base_sampling_weight: float = float(config.sampling_weight)
        self.sampling_weight: float = float(config.sampling_weight)
        self.rotation_order: str = str(config.rotation_order)
        self.strict_stale_drop: bool = bool(config.strict_stale_drop)
        self.source_shards: List[Tuple[str, str, int]] = list(source_shards or [])

        self._max_history: int = max(
            int(config.window_size) + int(config.compare_window_size),
            int(config.warmup_steps),
            64,
        ) * 2

        # Persistent dataset-level state (survives shard switches)
        self.timestep_normalizer: TimestepBinNormalizer = TimestepBinNormalizer(
            num_bins=config.num_timestep_bins,
            ema_decay=config.timestep_bin_ema_decay,
        )
        self.dataset_baseline_loss: Optional[float] = None
        self.dataset_warmup_sum: float = 0.0
        self.dataset_warmup_count: int = 0
        self.dataset_ema_loss: Optional[float] = None
        self.last_shard_losses: Dict[int, float] = {}

        # Shard-local state (reset on shard switch)
        self.shard_raw_losses: List[float] = []
        self.shard_norm_losses: List[float] = []
        self.shard_ema_loss: Optional[float] = None
        self.shard_baseline_loss: Optional[float] = None
        self.shard_warmup_sum: float = 0.0
        self.shard_warmup_count: int = 0
        self.patience_hits: int = 0
        self.last_raw_loss: Optional[float] = None
        self.last_norm_loss: Optional[float] = None
        self.last_rolling_loss: Optional[float] = None
        self.last_slope: Optional[float] = None
        self.last_cv: Optional[float] = None
        self._updated_since_eval: bool = False

    def active_source(self) -> Tuple[str, str, int]:
        if self.source_shards:
            return self.source_shards[self.active_shard % len(self.source_shards)]
        return (self.dataset_id, self.label, self.active_shard)

    def matches_active_source(self, source_id: str, local_shard: Optional[int]) -> bool:
        active_source_id, _, active_local_shard = self.active_source()
        return (
            source_id == active_source_id
            and (local_shard is None or int(local_shard) == int(active_local_shard))
        )

    def _clear_shard_local_stats(self) -> None:
        self.steps_in_shard = 0
        self.shard_raw_losses = []
        self.shard_norm_losses = []
        self.shard_ema_loss = None
        self.shard_baseline_loss = None
        self.shard_warmup_sum = 0.0
        self.shard_warmup_count = 0
        self.patience_hits = 0
        self.last_raw_loss = None
        self.last_norm_loss = None
        self.last_rolling_loss = None
        self.last_slope = None
        self.last_cv = None
        self._updated_since_eval = False

    def reset_shard_stats(self, step: int) -> None:
        self._clear_shard_local_stats()
        self.last_switch_step = int(step)
        self.switch_count += 1

    def record_loss_samples(self, samples: List[Tuple[float, Optional[float]]]) -> None:
        valid = [(float(r), t) for r, t in samples if math.isfinite(float(r))]
        if not valid:
            return

        raw_vals = [r for r, _ in valid]
        if self.config.timestep_normalize:
            norm_vals = [self.timestep_normalizer.normalize_and_update(r, t) for r, t in valid]
        else:
            norm_vals = list(raw_vals)

        mean_raw = _mean(raw_vals)
        mean_norm = _mean(norm_vals)

        self.shard_raw_losses.append(mean_raw)
        if len(self.shard_raw_losses) > self._max_history:
            del self.shard_raw_losses[:-self._max_history]

        self.shard_norm_losses.append(mean_norm)
        if len(self.shard_norm_losses) > self._max_history:
            del self.shard_norm_losses[:-self._max_history]

        active_val = mean_norm if self.config.timestep_normalize else mean_raw
        if self.config.ema_alpha is not None:
            alpha = float(self.config.ema_alpha)
        else:
            alpha = 2.0 / (max(1, int(self.config.window_size)) + 1.0)

        self.shard_ema_loss = (
            active_val if self.shard_ema_loss is None
            else (1.0 - alpha) * self.shard_ema_loss + alpha * active_val
        )
        self.dataset_ema_loss = (
            active_val if self.dataset_ema_loss is None
            else (1.0 - alpha) * self.dataset_ema_loss + alpha * active_val
        )

        warmup_target = max(1, int(self.config.warmup_steps))
        if self.shard_baseline_loss is None:
            self.shard_warmup_sum += active_val
            self.shard_warmup_count += 1
            if self.shard_warmup_count >= warmup_target:
                self.shard_baseline_loss = self.shard_warmup_sum / self.shard_warmup_count

        if self.dataset_baseline_loss is None:
            self.dataset_warmup_sum += active_val
            self.dataset_warmup_count += 1
            if self.dataset_warmup_count >= warmup_target:
                self.dataset_baseline_loss = self.dataset_warmup_sum / self.dataset_warmup_count

        series = self.shard_norm_losses if self.config.timestep_normalize else self.shard_raw_losses
        w = max(1, int(self.config.window_size))
        recent = series[-w:]

        self.last_raw_loss = mean_raw
        self.last_norm_loss = mean_norm
        if self.config.loss_averaging == 'ema':
            self.last_rolling_loss = self.shard_ema_loss
        else:
            self.last_rolling_loss = _mean(recent)

        if len(recent) >= 2:
            slope, _ = _ols_slope_and_se(recent)
            self.last_slope = slope
            recent_mean = _mean(recent)
            recent_std = math.sqrt(_sample_var(recent))
            self.last_cv = recent_std / max(abs(recent_mean), 1e-8)
        else:
            self.last_slope = None
            self.last_cv = None

        if self.last_rolling_loss is not None:
            self.last_shard_losses[self.active_shard] = float(self.last_rolling_loss)

    def evaluate_auto_trigger(self) -> Optional[str]:
        mode = self.config.trigger_mode
        if self.num_shards <= 1 or mode == 'manual':
            return None

        if mode == 'fixed_interval':
            if self.steps_in_shard >= max(1, int(self.config.interval_steps)):
                return "auto:fixed_interval"
            return None

        if self.steps_in_shard < max(0, int(self.config.min_steps_per_shard)):
            return None

        if (
            self.config.max_steps_per_shard is not None
            and self.steps_in_shard >= int(self.config.max_steps_per_shard)
        ):
            return "auto:max_steps_per_shard"

        series = self.shard_norm_losses if self.config.timestep_normalize else self.shard_raw_losses
        w = max(1, int(self.config.window_size))
        cw = max(1, int(self.config.compare_window_size))
        recent = series[-w:]

        if self.config.max_loss_cv is not None:
            if len(recent) < 2:
                self.patience_hits = 0
                return None
            cv = math.sqrt(_sample_var(recent)) / max(abs(_mean(recent)), 1e-8)
            if cv > float(self.config.max_loss_cv):
                self.patience_hits = 0
                return None

        z = (
            float(self.config.confidence_z)
            if (self.config.confidence_z is not None and self.config.confidence_z > 0.0)
            else 0.0
        )
        triggered = False

        if mode == 'plateau':
            if len(series) < cw + w:
                return None
            prev = series[-(cw + w):-w]
            curr = series[-w:]
            prev_mean = _mean(prev)
            curr_mean = _mean(curr)
            denom = max(abs(prev_mean), 1e-8)
            if z > 0.0:
                se_diff = math.sqrt((_sample_var(prev) / len(prev)) + (_sample_var(curr) / len(curr)))
                eff_imp = (prev_mean - curr_mean + z * se_diff) / denom
            else:
                eff_imp = (prev_mean - curr_mean) / denom
            triggered = eff_imp < float(self.config.min_improvement)

        elif mode == 'slope':
            if len(series) < max(3, w):
                return None
            beta, se_beta = _ols_slope_and_se(series[-w:])
            eff_slope = (beta - z * se_beta) if z > 0.0 else beta
            triggered = eff_slope > -float(self.config.min_slope)

        elif mode == 'relative_drop':
            if (
                self.shard_baseline_loss is None
                or len(series) <= int(self.config.warmup_steps)
                or self.last_rolling_loss is None
            ):
                return None
            denom = max(abs(self.shard_baseline_loss), 1e-8)
            if z > 0.0 and len(recent) >= 2:
                se_curr = math.sqrt(_sample_var(recent) / len(recent))
                eff_drop = (self.shard_baseline_loss - self.last_rolling_loss - z * se_curr) / denom
            else:
                eff_drop = (self.shard_baseline_loss - self.last_rolling_loss) / denom
            triggered = eff_drop >= float(self.config.decline_threshold)

        elif mode == 'absolute_threshold':
            if (
                self.config.loss_threshold is None
                or len(series) < w
                or self.last_rolling_loss is None
            ):
                return None
            if z > 0.0 and len(recent) >= 2:
                se_curr = math.sqrt(_sample_var(recent) / len(recent))
                eff_val = self.last_rolling_loss + z * se_curr
            else:
                eff_val = self.last_rolling_loss
            triggered = eff_val <= float(self.config.loss_threshold)

        if triggered:
            self.patience_hits += 1
        else:
            self.patience_hits = 0

        if self.patience_hits >= max(1, int(self.config.patience)):
            return f"auto:{mode}"
        return None

    def choose_next_shard(self, rng: random.Random) -> int:
        if self.num_shards <= 1:
            return self.active_shard
        if self.rotation_order == 'random_no_repeat':
            candidates = [s for s in range(self.num_shards) if s != self.active_shard]
            return rng.choice(candidates)
        if self.rotation_order == 'highest_last_loss' and self.last_shard_losses:
            candidates = [s for s in range(self.num_shards) if s != self.active_shard]
            unvisited = [s for s in candidates if s not in self.last_shard_losses]
            if unvisited:
                return unvisited[0]
            return max(candidates, key=lambda s: self.last_shard_losses.get(s, float('-inf')))
        return (self.active_shard + 1) % self.num_shards

    def to_ui_dict(self) -> dict:
        active_source_id, active_source_label, active_source_shard = self.active_source()
        payload = {
            'dataset_id': self.dataset_id,
            'label': self.label,
            'active_shard': self.active_shard,
            'num_shards': self.num_shards,
            'steps_in_shard': self.steps_in_shard,
            'switch_count': self.switch_count,
            'sampling_weight': self.sampling_weight,
            'trigger_mode': self.config.trigger_mode,
            'active_source_id': active_source_id,
            'active_source_label': active_source_label,
            'active_source_shard': active_source_shard,
            'sources': [
                {'source_id': source_id, 'label': label, 'local_shard': local_shard}
                for source_id, label, local_shard in self.source_shards
            ],
        }
        if self.last_rolling_loss is not None:
            payload['rolling_loss'] = round(float(self.last_rolling_loss), 6)
        if self.last_slope is not None:
            payload['slope'] = round(float(self.last_slope), 6)
        return payload

    def state_dict(self) -> dict:
        return {
            'dataset_id': self.dataset_id,
            'label': self.label,
            'num_shards': self.num_shards,
            'active_shard': self.active_shard,
            'steps_in_shard': self.steps_in_shard,
            'switch_count': self.switch_count,
            'last_switch_step': self.last_switch_step,
            'base_sampling_weight': self.base_sampling_weight,
            'sampling_weight': self.sampling_weight,
            'timestep_normalizer': self.timestep_normalizer.state_dict(),
            'dataset_baseline_loss': self.dataset_baseline_loss,
            'dataset_warmup_sum': self.dataset_warmup_sum,
            'dataset_warmup_count': self.dataset_warmup_count,
            'dataset_ema_loss': self.dataset_ema_loss,
            'last_shard_losses': {int(k): float(v) for k, v in self.last_shard_losses.items()},
            'shard_raw_losses': [float(x) for x in self.shard_raw_losses],
            'shard_norm_losses': [float(x) for x in self.shard_norm_losses],
            'shard_ema_loss': self.shard_ema_loss,
            'shard_baseline_loss': self.shard_baseline_loss,
            'shard_warmup_sum': self.shard_warmup_sum,
            'shard_warmup_count': self.shard_warmup_count,
            'patience_hits': self.patience_hits,
            'last_raw_loss': self.last_raw_loss,
            'last_norm_loss': self.last_norm_loss,
            'last_rolling_loss': self.last_rolling_loss,
            'last_slope': self.last_slope,
            'last_cv': self.last_cv,
            'source_shards': [list(source) for source in self.source_shards],
        }

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        active = int(state.get('active_shard', self.active_shard))
        self.active_shard = max(0, min(active, self.num_shards - 1))
        self.steps_in_shard = int(state.get('steps_in_shard', 0))
        self.switch_count = int(state.get('switch_count', 0))
        self.last_switch_step = int(state.get('last_switch_step', 0))
        if 'base_sampling_weight' in state and state['base_sampling_weight'] is not None:
            bw = float(state['base_sampling_weight'])
            if bw > 0:
                self.base_sampling_weight = bw
        if 'sampling_weight' in state and state['sampling_weight'] is not None:
            weight = float(state['sampling_weight'])
            if weight > 0:
                self.sampling_weight = weight
                self.config.sampling_weight = weight
        if 'timestep_normalizer' in state:
            self.timestep_normalizer.load_state_dict(state.get('timestep_normalizer'))
        self.dataset_baseline_loss = (
            float(state['dataset_baseline_loss'])
            if state.get('dataset_baseline_loss') is not None else None
        )
        self.dataset_warmup_sum = float(state.get('dataset_warmup_sum', 0.0))
        self.dataset_warmup_count = int(state.get('dataset_warmup_count', 0))
        self.dataset_ema_loss = (
            float(state['dataset_ema_loss'])
            if state.get('dataset_ema_loss') is not None else None
        )
        if 'last_shard_losses' in state and isinstance(state['last_shard_losses'], dict):
            self.last_shard_losses = {
                int(k): float(v) for k, v in state['last_shard_losses'].items()
            }
        self.shard_raw_losses = [float(x) for x in state.get('shard_raw_losses', [])][-self._max_history:]
        self.shard_norm_losses = [float(x) for x in state.get('shard_norm_losses', [])][-self._max_history:]
        self.shard_ema_loss = (
            float(state['shard_ema_loss']) if state.get('shard_ema_loss') is not None else None
        )
        self.shard_baseline_loss = (
            float(state['shard_baseline_loss'])
            if state.get('shard_baseline_loss') is not None else None
        )
        self.shard_warmup_sum = float(state.get('shard_warmup_sum', 0.0))
        self.shard_warmup_count = int(state.get('shard_warmup_count', 0))
        self.patience_hits = int(state.get('patience_hits', 0))
        self.last_raw_loss = (
            float(state['last_raw_loss']) if state.get('last_raw_loss') is not None else None
        )
        self.last_norm_loss = (
            float(state['last_norm_loss']) if state.get('last_norm_loss') is not None else None
        )
        self.last_rolling_loss = (
            float(state['last_rolling_loss'])
            if state.get('last_rolling_loss') is not None else None
        )
        self.last_slope = float(state['last_slope']) if state.get('last_slope') is not None else None
        self.last_cv = float(state['last_cv']) if state.get('last_cv') is not None else None
        self._updated_since_eval = False


class DatasetRotationController:
    """Coordinates independent per-dataset shard rotation, loss tracking, and sampling weights."""

    def __init__(
        self,
        states: Dict[str, DatasetRotationState],
        seed: int = 42,
    ):
        self.states: Dict[str, DatasetRotationState] = states
        self.source_to_dataset: Dict[str, str] = {}
        for dataset_id, state in states.items():
            for source_id, _, _ in state.source_shards:
                self.source_to_dataset[source_id] = dataset_id
        self._rng = random.Random(seed)
        self.sampler: Optional['RotationAwareSampler'] = None
        self._on_rotate_callbacks: List[Callable[[dict], None]] = []
        self.last_rebalance_step: int = 0

    def attach_sampler(self, sampler: 'RotationAwareSampler') -> None:
        self.sampler = sampler

    def add_on_rotate_callback(self, callback: Callable[[dict], None]) -> None:
        self._on_rotate_callbacks.append(callback)

    def dataset_ids(self) -> List[str]:
        return list(self.states.keys())

    def get_weight(self, dataset_id: Optional[str]) -> float:
        dataset_id = self.source_to_dataset.get(dataset_id, dataset_id)
        if dataset_id is not None and dataset_id in self.states:
            return self.states[dataset_id].sampling_weight
        return 1.0

    def set_sampling_weight(self, dataset_id: str, weight: float) -> None:
        if weight <= 0:
            raise ValueError(f"sampling_weight must be > 0, got {weight}")
        if dataset_id not in self.states:
            raise KeyError(f"Unknown rotation_dataset_id: {dataset_id}")
        self.states[dataset_id].sampling_weight = float(weight)
        self.states[dataset_id].config.sampling_weight = float(weight)

    def _resolve_targets(self, target: Optional[Union[str, List[str]]]) -> List[str]:
        if target is None:
            return list(self.states.keys())
        if isinstance(target, str):
            stripped = target.strip()
            if stripped == "" or stripped.lower() in ("all", "*"):
                return list(self.states.keys())
            if stripped.startswith("["):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, list):
                        return self._resolve_targets([str(x) for x in parsed])
                except Exception:
                    pass
            if "," in stripped:
                return self._resolve_targets([x.strip() for x in stripped.split(",") if x.strip()])
            target_list = [stripped]
        else:
            target_list = [str(x).strip() for x in target if str(x).strip()]

        if any(t.lower() in ("all", "*") for t in target_list):
            return list(self.states.keys())

        resolved: List[str] = []
        for t in target_list:
            if t in self.states:
                if t not in resolved:
                    resolved.append(t)
            else:
                print_acc(f"[DatasetRotation] Warning: rotation target '{t}' not found in active rotation datasets {list(self.states.keys())}")
        return resolved

    def rotate(
        self,
        target: Optional[Union[str, List[str]]] = None,
        step: int = 0,
        reason: str = "manual",
    ) -> List[dict]:
        events: List[dict] = []
        for dataset_id in self._resolve_targets(target):
            state = self.states[dataset_id]
            if state.num_shards <= 1:
                print_acc(
                    f"[DatasetRotation] Skipping rotation for '{dataset_id}' ({state.label}): only {state.num_shards} shard"
                )
                continue
            old_shard = state.active_shard
            old_source_id, old_source_label, old_source_shard = state.active_source()
            new_shard = state.choose_next_shard(self._rng)
            state.active_shard = new_shard
            new_source_id, new_source_label, new_source_shard = state.active_source()
            state.reset_shard_stats(step)
            if self.sampler is not None:
                self.sampler.invalidate_dataset(dataset_id)
            event = {
                'dataset_id': dataset_id,
                'label': state.label,
                'old_shard': old_shard,
                'new_shard': new_shard,
                'num_shards': state.num_shards,
                'step': int(step),
                'reason': reason,
                'switch_count': state.switch_count,
                'old_source_id': old_source_id,
                'old_source_label': old_source_label,
                'old_source_shard': old_source_shard,
                'new_source_id': new_source_id,
                'new_source_label': new_source_label,
                'new_source_shard': new_source_shard,
            }
            events.append(event)
            for cb in self._on_rotate_callbacks:
                cb(event)
        return events

    def is_stale_batch(self, batch: Optional['DataLoaderBatchDTO']) -> bool:
        if batch is None:
            return False
        file_items = getattr(batch, 'file_items', None) or []
        for fi in file_items:
            dataset_id = getattr(fi, 'rotation_dataset_id', None)
            shard_id = getattr(fi, 'shard_id', None)
            if dataset_id is None or shard_id is None:
                continue
            state = self.states.get(self.source_to_dataset.get(dataset_id, dataset_id))
            if state is None:
                continue
            if not state.matches_active_source(dataset_id, shard_id):
                return True
        return False

    def should_drop_stale_batch(self, batch: Optional['DataLoaderBatchDTO']) -> bool:
        if batch is None:
            return False
        file_items = getattr(batch, 'file_items', None) or []
        for fi in file_items:
            dataset_id = getattr(fi, 'rotation_dataset_id', None)
            shard_id = getattr(fi, 'shard_id', None)
            if dataset_id is None or shard_id is None:
                continue
            state = self.states.get(self.source_to_dataset.get(dataset_id, dataset_id))
            if state is None or not state.strict_stale_drop:
                continue
            if not state.matches_active_source(dataset_id, shard_id):
                return True
        return False

    def record_step(
        self,
        batch_list: List[Optional['DataLoaderBatchDTO']],
        step: int,
        loss_records: Optional[List[dict]] = None,
    ) -> None:
        recorded_from_loss = set()
        if loss_records:
            grouped: Dict[str, List[Tuple[float, Optional[float]]]] = {}
            for rec in loss_records:
                dataset_id = rec.get('dataset_id')
                group_id = self.source_to_dataset.get(dataset_id, dataset_id)
                state = self.states.get(group_id) if group_id is not None else None
                if state is None:
                    continue
                shard_id = rec.get('shard_id')
                if not state.matches_active_source(dataset_id, shard_id):
                    continue
                raw_loss = rec.get('raw_loss')
                if raw_loss is None or not math.isfinite(float(raw_loss)):
                    continue
                grouped.setdefault(group_id, []).append(
                    (float(raw_loss), rec.get('timestep_norm'))
                )
            for dataset_id, samples in grouped.items():
                state = self.states[dataset_id]
                state.record_loss_samples(samples)
                state.steps_in_shard += 1
                state._updated_since_eval = True
                recorded_from_loss.add(dataset_id)

        seen_datasets = set()
        for batch in batch_list:
            if batch is None or self.is_stale_batch(batch):
                continue
            for fi in (getattr(batch, 'file_items', None) or []):
                if getattr(fi, 'is_reg', False):
                    continue
                dataset_id = getattr(fi, 'rotation_dataset_id', None)
                group_id = self.source_to_dataset.get(dataset_id, dataset_id)
                if group_id is not None and group_id in self.states:
                    seen_datasets.add(group_id)
        for dataset_id in seen_datasets:
            if dataset_id not in recorded_from_loss:
                state = self.states[dataset_id]
                state.steps_in_shard += 1
                state._updated_since_eval = True

    def evaluate_auto_rotations(self) -> List[Tuple[str, str]]:
        triggers: List[Tuple[str, str]] = []
        for dataset_id, state in self.states.items():
            if not state._updated_since_eval:
                continue
            state._updated_since_eval = False
            reason = state.evaluate_auto_trigger()
            if reason is not None:
                triggers.append((dataset_id, reason))
        return triggers

    def rebalance_sampling_weights(self, step: int) -> List[dict]:
        participating = [
            state
            for state in self.states.values()
            if state.config.dynamic_weight
            and state.dataset_baseline_loss is not None
            and state.dataset_ema_loss is not None
        ]
        if len(participating) < 2:
            return []
        interval = min(max(1, int(s.config.weight_rebalance_every)) for s in participating)
        if (int(step) - self.last_rebalance_step) < interval:
            return []

        drift_ratios = {
            s.dataset_id: max(0.0, float(s.dataset_ema_loss)) / max(abs(float(s.dataset_baseline_loss)), 1e-8)
            for s in participating
        }
        mean_ratio = max(_mean(list(drift_ratios.values())), 1e-8)
        events: List[dict] = []
        for state in participating:
            r_d = drift_ratios[state.dataset_id]
            rel = max(r_d / mean_ratio, 1e-8)
            temp = float(state.config.weight_temperature)
            target = state.base_sampling_weight * (rel ** temp)
            min_w = float(state.config.min_sampling_weight)
            max_w = float(state.config.max_sampling_weight)
            target = max(min_w, min(max_w, target))
            old_w = state.sampling_weight
            alpha = float(state.config.weight_ema_alpha)
            new_w = (1.0 - alpha) * old_w + alpha * target
            new_w = max(min_w, min(max_w, new_w))
            self.set_sampling_weight(state.dataset_id, new_w)
            if abs(new_w - old_w) > 1e-6:
                events.append({
                    'dataset_id': state.dataset_id,
                    'label': state.label,
                    'old_weight': old_w,
                    'new_weight': new_w,
                    'drift_ratio': r_d,
                    'step': int(step),
                })

        self.last_rebalance_step = int(step)
        return events

    def get_log_metrics(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for dataset_id, state in self.states.items():
            metrics[f"rotation/{dataset_id}/active_shard"] = float(state.active_shard)
            metrics[f"rotation/{dataset_id}/steps_in_shard"] = float(state.steps_in_shard)
            metrics[f"rotation/{dataset_id}/switch_count"] = float(state.switch_count)
            metrics[f"rotation/{dataset_id}/sampling_weight"] = float(state.sampling_weight)
            if state.last_raw_loss is not None:
                metrics[f"rotation/{dataset_id}/raw_loss"] = float(state.last_raw_loss)
            if state.last_norm_loss is not None:
                metrics[f"rotation/{dataset_id}/norm_loss"] = float(state.last_norm_loss)
            if state.last_rolling_loss is not None:
                metrics[f"rotation/{dataset_id}/rolling_loss"] = float(state.last_rolling_loss)
            if state.last_slope is not None:
                metrics[f"rotation/{dataset_id}/slope"] = float(state.last_slope)
            if state.last_cv is not None:
                metrics[f"rotation/{dataset_id}/loss_cv"] = float(state.last_cv)
        return metrics

    def to_ui_state_json(self) -> str:
        payload = {dataset_id: state.to_ui_dict() for dataset_id, state in self.states.items()}
        return json.dumps(payload, separators=(',', ':'))

    def state_dict(self) -> dict:
        return {
            'version': 2,
            'last_rebalance_step': int(self.last_rebalance_step),
            'datasets': {dataset_id: state.state_dict() for dataset_id, state in self.states.items()},
        }

    def load_state_dict(self, state: Optional[dict]) -> None:
        if not state:
            return
        self.last_rebalance_step = int(state.get('last_rebalance_step', 0))
        datasets_state = state.get('datasets', {})
        if not isinstance(datasets_state, dict):
            return
        for dataset_id, ds_state in datasets_state.items():
            if dataset_id in self.states and isinstance(ds_state, dict):
                self.states[dataset_id].load_state_dict(ds_state)
        if self.sampler is not None:
            for dataset_id in self.states:
                self.sampler.invalidate_dataset(dataset_id)


class RotationAwareSampler(Sampler[int]):
    """Main-process PyTorch Sampler driving independent shard eligibility over ConcatDataset.

    Keeps AiToolkitDataset.batch_indices and ConcatDataset.cumulative_sizes immutable so
    DataLoader(persistent_workers=True) works safely across platforms while shard switches
    take effect immediately on the next index drawn for the rotated dataset.
    """

    def __init__(
        self,
        datasets: List['AiToolkitDataset'],
        concat_dataset: ConcatDataset,
        controller: DatasetRotationController,
        seed: int = 42,
    ):
        self.controller = controller
        self._rng = random.Random(seed)
        self._decks: Dict[int, List[int]] = {}

        cumulative_sizes = concat_dataset.cumulative_sizes
        self.sub_datasets: List[dict] = []
        for k, ds in enumerate(datasets):
            offset = 0 if k == 0 else int(cumulative_sizes[k - 1])
            length = len(ds)
            rot_cfg = ds.dataset_config.rotation
            is_rotating = bool(rot_cfg is not None and rot_cfg.enabled)
            num_shards = max(1, int(getattr(ds, 'num_rotation_shards', 1))) if is_rotating else 1
            shard_ranges = dict(getattr(ds, 'shard_batch_ranges', {}) or {})
            if is_rotating and not shard_ranges:
                shard_ranges = {0: (0, length)}
            nominal_batches = max(1, round(length / num_shards)) if is_rotating else max(1, length)
            self.sub_datasets.append({
                'sub_idx': k,
                'offset': offset,
                'length': length,
                'is_rotating': is_rotating,
                'dataset_id': ds.dataset_config.rotation_dataset_id,
                'num_shards': len(shard_ranges) if is_rotating else 1,
                'shard_ranges': shard_ranges,
                'nominal_batches': nominal_batches,
            })

        self.controller.attach_sampler(self)

    def invalidate_dataset(self, dataset_id: str) -> None:
        for sub in self.sub_datasets:
            if sub['dataset_id'] == dataset_id:
                self._decks.pop(sub['sub_idx'], None)

    def _turns_for_sub(self, sub: dict) -> int:
        if sub['length'] == 0:
            return 0
        weight = self.controller.get_weight(sub['dataset_id']) if sub['is_rotating'] else 1.0
        return max(1, round(sub['nominal_batches'] * weight))

    def _draw_index_for_sub(self, sub_idx: int) -> int:
        sub = self.sub_datasets[sub_idx]
        deck = self._decks.get(sub_idx)
        if not deck:
            if sub['is_rotating']:
                state = self.controller.states[sub['dataset_id']]
                effective_shard = state.active_shard % max(1, sub['num_shards'])
                start, end = sub['shard_ranges'][effective_shard]
                local_indices = list(range(start, end))
            else:
                local_indices = list(range(0, sub['length']))
            deck = [sub['offset'] + li for li in local_indices]
            self._rng.shuffle(deck)
            self._decks[sub_idx] = deck
        return deck.pop()

    def __len__(self) -> int:
        return sum(self._turns_for_sub(sub) for sub in self.sub_datasets)

    def __iter__(self):
        schedule: List[int] = []
        for sub in self.sub_datasets:
            turns = self._turns_for_sub(sub)
            if turns > 0:
                schedule.extend([sub['sub_idx']] * turns)
        self._rng.shuffle(schedule)
        for sub_idx in schedule:
            yield self._draw_index_for_sub(sub_idx)


class BalancedConceptBatchSampler(Sampler[List[int]]):
    """Yield one geometry-compatible dataset batch from every logical concept.

    AiToolkitDataset still owns image loading, caching, and bucket membership. This
    sampler only hijacks the final index handoff: every yielded list contains one
    global ConcatDataset index per semantic concept_group_id. Physical
    rotation_dataset_id values remain separate source buckets beneath each concept.
    Local dataset batch size is
    required to be one, so the normal collator receives one FileItemDTO per concept.
    """

    def __init__(
        self,
        datasets: List['AiToolkitDataset'],
        concat_dataset: ConcatDataset,
        controller: DatasetRotationController,
        seed: int = 42,
    ):
        self.controller = controller
        self._rng = random.Random(seed)
        self._decks: Dict[Tuple[str, str, Tuple[int, ...]], List[int]] = {}
        self.groups: Dict[str, List[dict]] = {}

        cumulative_sizes = concat_dataset.cumulative_sizes
        for sub_idx, ds in enumerate(datasets):
            source_id = ds.dataset_config.rotation_dataset_id
            dataset_id = (
                ds.dataset_config.concept_group_id
                or ds.dataset_config.concept_token
                or source_id
            )
            if not dataset_id or dataset_id not in controller.states:
                continue
            if int(getattr(ds, 'batch_size', 1)) != 1:
                raise ValueError(
                    "Balanced concept batching requires each source dataset batch_size=1; "
                    f"'{dataset_id}' has batch_size={ds.batch_size}"
                )
            offset = 0 if sub_idx == 0 else int(cumulative_sizes[sub_idx - 1])
            length = len(ds)
            bucket_keys = list(getattr(ds, 'batch_bucket_keys', []) or [])
            shard_ids = list(getattr(ds, 'batch_shard_ids', []) or [])
            if len(bucket_keys) != length or len(shard_ids) != length:
                raise ValueError(
                    f"Balanced concept batching could not resolve bucket/shard metadata for '{dataset_id}'"
                )
            self.groups.setdefault(dataset_id, []).append({
                'sub_idx': sub_idx,
                'source_id': source_id,
                'offset': offset,
                'length': length,
                'bucket_keys': bucket_keys,
                'shard_ids': shard_ids,
                'num_shards': max(1, int(getattr(ds, 'num_rotation_shards', 1))),
            })

        self.group_ids = list(self.groups.keys())
        if len(self.group_ids) < 2:
            raise ValueError("Balanced concept batching requires at least two logical concept groups")
        self.controller.attach_sampler(self)

    def invalidate_dataset(self, dataset_id: str) -> None:
        for key in [key for key in self._decks if key[0] == dataset_id]:
            self._decks.pop(key, None)

    def _eligible(self) -> Dict[str, Dict[str, List[int]]]:
        eligible: Dict[str, Dict[str, List[int]]] = {}
        for dataset_id in self.group_ids:
            state = self.controller.states[dataset_id]
            active_source_id, _, active_local_shard = state.active_source()
            by_bucket: Dict[str, List[int]] = {}
            for sub in self.groups[dataset_id]:
                if sub['source_id'] != active_source_id:
                    continue
                shard_id = active_local_shard % sub['num_shards']
                for local_idx, (item_shard, bucket_key) in enumerate(
                    zip(sub['shard_ids'], sub['bucket_keys'])
                ):
                    if int(item_shard) == shard_id:
                        by_bucket.setdefault(bucket_key, []).append(sub['offset'] + local_idx)
            eligible[dataset_id] = by_bucket
        return eligible

    def _common_bucket_counts(
        self,
        eligible: Dict[str, Dict[str, List[int]]],
    ) -> Dict[str, int]:
        common = set(eligible[self.group_ids[0]].keys())
        for dataset_id in self.group_ids[1:]:
            common.intersection_update(eligible[dataset_id].keys())
        return {
            bucket_key: min(len(eligible[dataset_id][bucket_key]) for dataset_id in self.group_ids)
            for bucket_key in common
            if all(eligible[dataset_id][bucket_key] for dataset_id in self.group_ids)
        }

    def _shard_signature(self, dataset_id: str) -> Tuple[int, ...]:
        state = self.controller.states[dataset_id]
        return (state.active_shard,)

    def _draw(
        self,
        dataset_id: str,
        bucket_key: str,
        candidates: List[int],
    ) -> int:
        deck_key = (dataset_id, bucket_key, self._shard_signature(dataset_id))
        deck = self._decks.get(deck_key)
        if not deck:
            deck = list(candidates)
            self._rng.shuffle(deck)
            self._decks[deck_key] = deck
        return deck.pop()

    def __len__(self) -> int:
        return sum(self._common_bucket_counts(self._eligible()).values())

    def __iter__(self):
        eligible = self._eligible()
        counts = self._common_bucket_counts(eligible)
        if not counts:
            raise ValueError(
                "Balanced concept batching found no common resolution/aspect bucket across "
                f"{self.group_ids}. Use the same configured resolution and similar aspect-ratio coverage "
                "for every character dataset."
            )

        schedule = [
            bucket_key
            for bucket_key, count in counts.items()
            for _ in range(count)
        ]
        self._rng.shuffle(schedule)
        for requested_bucket in schedule:
            current = self._eligible()
            current_counts = self._common_bucket_counts(current)
            if not current_counts:
                raise ValueError(
                    "Balanced concept batching lost all common buckets after a dataset rotation. "
                    "Use matching resolutions/aspect-ratio coverage across character datasets."
                )
            bucket_key = requested_bucket if requested_bucket in current_counts else self._rng.choice(list(current_counts))
            yield [
                self._draw(dataset_id, bucket_key, current[dataset_id][bucket_key])
                for dataset_id in self.group_ids
            ]


class RoundRobinConceptBatchSampler(BalancedConceptBatchSampler):
    """Yield one logical concept at a time in stable round-robin order.

    Each yielded list contains exactly one global ConcatDataset index, so the
    resulting training batch size is one. ``batches_per_step`` repeats a concept
    when the trainer consumes multiple micro-batches inside one displayed
    training step (the ``gradient_accumulation`` setting).
    """

    def __init__(
        self,
        datasets: List['AiToolkitDataset'],
        concat_dataset: ConcatDataset,
        controller: DatasetRotationController,
        seed: int = 42,
        batches_per_step: int = 1,
    ):
        super().__init__(datasets, concat_dataset, controller, seed=seed)
        self.batches_per_step = max(1, int(batches_per_step))

    def _eligible_count(self, eligible: Dict[str, Dict[str, List[int]]], dataset_id: str) -> int:
        return sum(len(indices) for indices in eligible[dataset_id].values())

    def _cycles_per_epoch(self, eligible: Dict[str, Dict[str, List[int]]]) -> int:
        minimum = min(self._eligible_count(eligible, dataset_id) for dataset_id in self.group_ids)
        return max(1, minimum // self.batches_per_step)

    def __len__(self) -> int:
        eligible = self._eligible()
        if not eligible:
            return 0
        return self._cycles_per_epoch(eligible) * len(self.group_ids) * self.batches_per_step

    def __iter__(self):
        initial = self._eligible()
        empty = [
            dataset_id
            for dataset_id in self.group_ids
            if self._eligible_count(initial, dataset_id) == 0
        ]
        if empty:
            raise ValueError(
                "Round-robin concept batching found no eligible items for: " + ", ".join(empty)
            )

        cycles = self._cycles_per_epoch(initial)
        for _ in range(cycles):
            for dataset_id in self.group_ids:
                for _micro_batch in range(self.batches_per_step):
                    current = self._eligible()
                    candidates = [
                        index
                        for indices in current[dataset_id].values()
                        for index in indices
                    ]
                    if not candidates:
                        raise ValueError(
                            "Round-robin concept batching lost all eligible items for "
                            f"'{dataset_id}' after dataset rotation"
                        )
                    yield [self._draw(dataset_id, '__all__', candidates)]


def build_rotation_controller_and_sampler(
    datasets: List['AiToolkitDataset'],
    concat_dataset: ConcatDataset,
    seed: int = 42,
    balanced_concept_batches: bool = False,
    concept_group_size: int = 24,
    concept_batch_mode: str = 'balanced',
    concept_batches_per_step: int = 1,
) -> Tuple[DatasetRotationController, Sampler]:
    states: Dict[str, DatasetRotationState] = {}
    if balanced_concept_batches:
        # One controller state per semantic subject. Every physical folder stays a
        # distinct source and contributes its local 24-object shards to that
        # subject's virtual rotation sequence.
        grouped_sources: Dict[str, Dict[str, dict]] = {}
        group_configs: Dict[str, DatasetRotationConfig] = {}
        for ds in datasets:
            cfg = ds.dataset_config
            rot_cfg = getattr(cfg, 'rotation', None)
            if rot_cfg is None or not rot_cfg.enabled:
                continue
            source_id = cfg.rotation_dataset_id or f"dataset_{len(grouped_sources)}"
            group_id = cfg.concept_group_id or cfg.concept_token or source_id
            group_configs.setdefault(group_id, rot_cfg)
            sources = grouped_sources.setdefault(group_id, {})
            source = sources.setdefault(source_id, {
                'label': cfg.rotation_label or source_id,
                'num_shards': 1,
            })
            source['num_shards'] = max(
                source['num_shards'],
                max(1, int(getattr(ds, 'num_rotation_shards', 1))),
            )

        for group_id, sources in grouped_sources.items():
            source_shards = [
                (source_id, source['label'], local_shard)
                for source_id, source in sources.items()
                for local_shard in range(source['num_shards'])
            ]
            states[group_id] = DatasetRotationState(
                dataset_id=group_id,
                label=group_id,
                num_shards=len(source_shards),
                config=group_configs[group_id],
                source_shards=source_shards,
            )
    else:
        for ds in datasets:
            cfg = ds.dataset_config
            rot_cfg = getattr(cfg, 'rotation', None)
            if rot_cfg is None or not rot_cfg.enabled:
                continue
            dataset_id = cfg.rotation_dataset_id or f"dataset_{len(states)}"
            label = cfg.rotation_label or dataset_id
            num_shards = max(1, int(getattr(ds, 'num_rotation_shards', 1)))
            if dataset_id not in states:
                states[dataset_id] = DatasetRotationState(
                    dataset_id=dataset_id,
                    label=label,
                    num_shards=num_shards,
                    config=rot_cfg,
                )
            else:
                states[dataset_id].num_shards = max(states[dataset_id].num_shards, num_shards)

    if balanced_concept_batches and len(states) >= 2:

        totals: Dict[str, set] = {dataset_id: set() for dataset_id in states}
        active: Dict[str, set] = {dataset_id: set() for dataset_id in states}
        resolutions: Dict[str, set] = {dataset_id: set() for dataset_id in states}
        for ds in datasets:
            source_id = ds.dataset_config.rotation_dataset_id
            dataset_id = (
                ds.dataset_config.concept_group_id
                or ds.dataset_config.concept_token
                or source_id
            )
            if dataset_id not in states:
                continue
            resolutions[dataset_id].add(int(ds.dataset_config.resolution))
            for pos, shard_id in enumerate(getattr(ds, 'pos_to_shard', []) or []):
                rid = ds.file_list.get_rid(pos)
                path = ds.file_list.path(rid)
                totals[dataset_id].add(path)
                if states[dataset_id].matches_active_source(source_id, shard_id):
                    active[dataset_id].add(path)

        total_counts = {dataset_id: len(paths) for dataset_id, paths in totals.items()}
        active_counts = {dataset_id: len(paths) for dataset_id, paths in active.items()}
        reserve_counts = {
            dataset_id: len(totals[dataset_id] - active[dataset_id])
            for dataset_id in states
        }
        undersized = {
            dataset_id: count
            for dataset_id, count in total_counts.items()
            if count < max(1, int(concept_group_size))
        }
        if undersized:
            raise ValueError(
                "Balanced character batching requires at least "
                f"{int(concept_group_size)} unique source objects per character; found "
                + ", ".join(f"{dataset_id}={count}" for dataset_id, count in undersized.items())
                + ". Add source images or lower Objects Per Rotation Group."
            )
        min_total = min(total_counts.values()) if total_counts else 0
        max_total = max(total_counts.values()) if total_counts else 0
        if min_total > 0 and (
            (max_total - min_total) >= max(1, int(concept_group_size))
            or max_total / min_total >= 1.25
        ):
            print_acc(
                "[BalancedConceptBatch] WARNING: character dataset sizes differ substantially: "
                + ", ".join(f"{k}={v}" for k, v in total_counts.items())
                + ". Equal-size datasets are strongly recommended; excess objects are held in reserve."
            )
        if len({tuple(sorted(v)) for v in resolutions.values()}) > 1:
            print_acc(
                "[BalancedConceptBatch] WARNING: configured resolutions differ: "
                + ", ".join(f"{k}={sorted(v)}" for k, v in resolutions.items())
                + ". Use the same resolution for every character whenever possible."
            )
        effective_batch_size = 1 if concept_batch_mode == 'round_robin' else len(states)
        schedule_description = (
            "one character per training step"
            if concept_batch_mode == 'round_robin'
            else "one item per character"
        )
        print_acc(
            f"[ConceptBatch:{concept_batch_mode}] batch_size={effective_batch_size} "
            f"({schedule_description}), "
            f"group_size={int(concept_group_size)}; "
            + ", ".join(
                f"{dataset_id}: sources={len({source_id for source_id, _, _ in states[dataset_id].source_shards})}, "
                f"rotation_groups={states[dataset_id].num_shards}, active={active_counts[dataset_id]}, "
                f"reserve={reserve_counts[dataset_id]}"
                for dataset_id in states
            )
        )

    controller = DatasetRotationController(states=states, seed=seed)
    if balanced_concept_batches and len(states) >= 2:
        if concept_batch_mode == 'round_robin':
            sampler = RoundRobinConceptBatchSampler(
                datasets=datasets,
                concat_dataset=concat_dataset,
                controller=controller,
                seed=seed,
                batches_per_step=concept_batches_per_step,
            )
        else:
            sampler = BalancedConceptBatchSampler(
                datasets=datasets,
                concat_dataset=concat_dataset,
                controller=controller,
                seed=seed,
            )
    else:
        sampler = RotationAwareSampler(
            datasets=datasets,
            concat_dataset=concat_dataset,
            controller=controller,
            seed=seed,
        )
    return controller, sampler
