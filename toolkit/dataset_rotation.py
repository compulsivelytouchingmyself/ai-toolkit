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

    if rotation_config.num_shards is not None:
        num_shards = max(1, min(int(rotation_config.num_shards), num_unique))
    elif rotation_config.shard_size is not None:
        num_shards = max(1, math.ceil(num_unique / int(rotation_config.shard_size)))
    else:
        num_shards = 1

    if num_shards <= 1:
        return 1, [0] * total_positions

    rng = random.Random(int(rotation_config.shard_seed))
    strategy = rotation_config.shard_strategy

    path_to_shard: Dict[str, int] = {}
    if strategy == 'bucket_stratified':
        ar_groups: Dict[float, List[str]] = {}
        for p in sorted_paths:
            ar_groups.setdefault(unique_ar[p], []).append(p)
        deal_idx = 0
        for ar_key in sorted(ar_groups.keys()):
            group = list(ar_groups[ar_key])
            rng.shuffle(group)
            for p in group:
                path_to_shard[p] = deal_idx % num_shards
                deal_idx += 1
    elif strategy == 'random':
        shuffled = list(sorted_paths)
        rng.shuffle(shuffled)
        for idx, p in enumerate(shuffled):
            path_to_shard[p] = idx % num_shards
    elif strategy == 'sequential':
        q, r = divmod(num_unique, num_shards)
        cursor = 0
        for sid in range(num_shards):
            size = q + (1 if sid < r else 0)
            for p in sorted_paths[cursor:cursor + size]:
                path_to_shard[p] = sid
            cursor += size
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

    remapped_pos_to_shard = [old_to_new.get(sid, 0) for sid in pos_to_shard]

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
    """Tracks independent rotation state for one logical dataset (across its resolutions)."""

    def __init__(
        self,
        dataset_id: str,
        label: str,
        num_shards: int,
        config: DatasetRotationConfig,
    ):
        self.dataset_id: str = dataset_id
        self.label: str = label
        self.num_shards: int = max(1, int(num_shards))
        self.config: DatasetRotationConfig = config
        self.active_shard: int = 0
        self.steps_in_shard: int = 0
        self.switch_count: int = 0
        self.last_switch_step: int = 0
        self.sampling_weight: float = float(config.sampling_weight)
        self.rotation_order: str = str(config.rotation_order)
        self.strict_stale_drop: bool = bool(config.strict_stale_drop)
        # Phase 2 placeholders preserved cleanly across reset/serialization
        self.last_shard_losses: Dict[int, float] = {}

    def reset_shard_stats(self, step: int) -> None:
        self.steps_in_shard = 0
        self.last_switch_step = int(step)
        self.switch_count += 1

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
        return {
            'dataset_id': self.dataset_id,
            'label': self.label,
            'active_shard': self.active_shard,
            'num_shards': self.num_shards,
            'steps_in_shard': self.steps_in_shard,
            'switch_count': self.switch_count,
            'sampling_weight': self.sampling_weight,
        }

    def state_dict(self) -> dict:
        return {
            'dataset_id': self.dataset_id,
            'label': self.label,
            'num_shards': self.num_shards,
            'active_shard': self.active_shard,
            'steps_in_shard': self.steps_in_shard,
            'switch_count': self.switch_count,
            'last_switch_step': self.last_switch_step,
            'sampling_weight': self.sampling_weight,
            'last_shard_losses': dict(self.last_shard_losses),
        }

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        active = int(state.get('active_shard', self.active_shard))
        self.active_shard = max(0, min(active, self.num_shards - 1))
        self.steps_in_shard = int(state.get('steps_in_shard', 0))
        self.switch_count = int(state.get('switch_count', 0))
        self.last_switch_step = int(state.get('last_switch_step', 0))
        if 'sampling_weight' in state and state['sampling_weight'] is not None:
            weight = float(state['sampling_weight'])
            if weight > 0:
                self.sampling_weight = weight
        if 'last_shard_losses' in state and isinstance(state['last_shard_losses'], dict):
            self.last_shard_losses = {
                int(k): float(v) for k, v in state['last_shard_losses'].items()
            }


class DatasetRotationController:
    """Coordinates independent per-dataset shard rotation, stale-batch checks, and state."""

    def __init__(
        self,
        states: Dict[str, DatasetRotationState],
        seed: int = 42,
    ):
        self.states: Dict[str, DatasetRotationState] = states
        self._rng = random.Random(seed)
        self.sampler: Optional['RotationAwareSampler'] = None
        self._on_rotate_callbacks: List[Callable[[dict], None]] = []

    def attach_sampler(self, sampler: 'RotationAwareSampler') -> None:
        self.sampler = sampler

    def add_on_rotate_callback(self, callback: Callable[[dict], None]) -> None:
        self._on_rotate_callbacks.append(callback)

    def dataset_ids(self) -> List[str]:
        return list(self.states.keys())

    def get_weight(self, dataset_id: Optional[str]) -> float:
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
            new_shard = state.choose_next_shard(self._rng)
            state.active_shard = new_shard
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
            state = self.states.get(dataset_id)
            if state is None:
                continue
            sub_shards = getattr(fi, 'num_rotation_shards', None) or state.num_shards
            expected = state.active_shard % max(1, int(sub_shards))
            if int(shard_id) != expected:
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
            state = self.states.get(dataset_id)
            if state is None or not state.strict_stale_drop:
                continue
            sub_shards = getattr(fi, 'num_rotation_shards', None) or state.num_shards
            expected = state.active_shard % max(1, int(sub_shards))
            if int(shard_id) != expected:
                return True
        return False

    def record_step(self, batch_list: List[Optional['DataLoaderBatchDTO']], step: int) -> None:
        seen_datasets = set()
        for batch in batch_list:
            if batch is None or self.is_stale_batch(batch):
                continue
            for fi in (getattr(batch, 'file_items', None) or []):
                dataset_id = getattr(fi, 'rotation_dataset_id', None)
                if dataset_id is not None and dataset_id in self.states:
                    seen_datasets.add(dataset_id)
        for dataset_id in seen_datasets:
            self.states[dataset_id].steps_in_shard += 1

    def get_log_metrics(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for dataset_id, state in self.states.items():
            metrics[f"rotation/{dataset_id}/active_shard"] = float(state.active_shard)
            metrics[f"rotation/{dataset_id}/steps_in_shard"] = float(state.steps_in_shard)
            metrics[f"rotation/{dataset_id}/switch_count"] = float(state.switch_count)
        return metrics

    def to_ui_state_json(self) -> str:
        payload = {dataset_id: state.to_ui_dict() for dataset_id, state in self.states.items()}
        return json.dumps(payload, separators=(',', ':'))

    def state_dict(self) -> dict:
        return {
            'version': 1,
            'datasets': {dataset_id: state.state_dict() for dataset_id, state in self.states.items()},
        }

    def load_state_dict(self, state: Optional[dict]) -> None:
        if not state:
            return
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


def build_rotation_controller_and_sampler(
    datasets: List['AiToolkitDataset'],
    concat_dataset: ConcatDataset,
    seed: int = 42,
) -> Tuple[DatasetRotationController, RotationAwareSampler]:
    states: Dict[str, DatasetRotationState] = {}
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

    controller = DatasetRotationController(states=states, seed=seed)
    sampler = RotationAwareSampler(
        datasets=datasets,
        concat_dataset=concat_dataset,
        controller=controller,
        seed=seed,
    )
    return controller, sampler
