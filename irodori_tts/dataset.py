"""Training data: the JSONL manifest and its index, the dataset that samples a target
window, its history, a reference and captions per read, and the collator that tokenizes
and pads a batch."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .codec import coerce_latent_shape
from .config import SamplingConfig
from .text_normalization import SCOPED_ANNOTATION_TAGS, tag_dropout_text
from .tokenizer import PretrainedTextTokenizer, encode_text_conditions

_MANIFEST_INDEX_CACHE_VERSION = 7
_SCOPED_OPENING_TAGS = tuple(f"<{name}>" for name in SCOPED_ANNOTATION_TAGS)


def _caption_candidates(values: list) -> list[str]:
    texts = (str(value).strip() for value in values if value is not None)
    return [text for text in texts if text]


def sample_window(length: int, cfg: SamplingConfig, rng=random) -> tuple[int, int, int]:
    """Return target start, target length, contiguous prefix length (raw frames).

    Most draws generate the whole clip without history. The rest train
    continuation: a target that starts anywhere, conditioned on the audio before it.
    """
    if not 0 < length <= cfg.max_clip_frames:
        raise ValueError(
            f"Clip length {length} outside [1, {cfg.max_clip_frames}]; do not truncate audio"
        )
    if length <= cfg.min_frames or rng.random() < cfg.full_probability:
        return 0, length, 0
    start = 0 if rng.random() < cfg.start_probability else rng.randint(1, length - cfg.min_frames)
    maximum = length - start
    target = (
        maximum
        if rng.random() < cfg.target_max_probability
        else rng.randint(cfg.min_frames, maximum)
    )
    maximum = min(cfg.max_prefix_frames, start)
    prefix = maximum
    if maximum >= cfg.min_frames and rng.random() >= cfg.prefix_max_probability:
        prefix = rng.randint(cfg.min_frames, maximum)
    return start, target, prefix


def length_repeat_counts(num_frames: torch.Tensor, rules: list[list[int]]) -> torch.Tensor:
    """Reads per epoch for each clip: ``rules`` is [[frames, count], ...], and a clip
    longer than ``frames`` is read ``count`` times (the largest matching threshold wins)."""
    parsed = []
    for rule in rules:
        if not isinstance(rule, (list, tuple)) or len(rule) != 2:
            raise ValueError("length_repeat must be a list of [frames, count] pairs")
        frames, count = int(rule[0]), int(rule[1])
        if frames < 0 or count < 1:
            raise ValueError("length_repeat needs frames >= 0 and count >= 1")
        parsed.append((frames, count))
    parsed.sort()
    if any(a[0] == b[0] for a, b in zip(parsed, parsed[1:], strict=False)):
        raise ValueError("length_repeat thresholds must be distinct")
    repeats = torch.ones(num_frames.shape, dtype=torch.int64)
    for frames, count in parsed:
        repeats[num_frames > frames] = count
    return repeats


class LatentTextDataset(Dataset):
    """
    Manifest format (JSONL), one clip per line:
      {"text": "...", "latent_path": "path/to/latent.pt", "num_frames": 123,
       "voice_captions": ["..."], "style_captions": ["..."], "speaker_id": "..."}
    The last three keys are optional. A row without a caption list has no such condition;
    clips of the same ``speaker_id`` supply the reference audio.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        latent_dim: int,
        sampling: SamplingConfig,
        subset_indices: list[int] | None = None,
        manifest_index: ManifestIndex | None = None,
        show_manifest_progress: bool = False,
        manifest_progress_desc: str | None = None,
        ref_min_frames: int | None = None,
        ref_max_frames: int | None = None,
        duration_only: bool = False,
        base_seed: int = 0,
        tag_dropout: float = 0.0,
        length_repeat: list[list[int]] | None = None,
    ):
        if not 0 <= tag_dropout <= 1:
            raise ValueError("tag_dropout must be in [0, 1]")
        self.tag_dropout = tag_dropout
        self.sampling = sampling
        self.duration_only = duration_only
        self.base_seed = base_seed
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.manifest_path = Path(manifest_path)
        self.manifest_dir = self.manifest_path.parent
        self.latent_dim = latent_dim
        if ref_min_frames is not None and ref_max_frames is not None:
            if int(ref_min_frames) <= 0 or int(ref_max_frames) <= 0:
                raise ValueError(
                    "ref_min_frames and ref_max_frames must be positive when set: "
                    f"got {ref_min_frames=} {ref_max_frames=}"
                )
            if int(ref_min_frames) > int(ref_max_frames):
                raise ValueError(
                    f"ref_min_frames ({ref_min_frames}) must be <= ref_max_frames ({ref_max_frames})"
                )
            self.ref_min_frames: int | None = int(ref_min_frames)
            self.ref_max_frames: int | None = int(ref_max_frames)
        else:
            self.ref_min_frames = None
            self.ref_max_frames = None
        self._manifest_fp = None
        subset_index_tensor: torch.Tensor | None = None
        if subset_indices is not None:
            if isinstance(subset_indices, torch.Tensor):
                subset_index_tensor = subset_indices.detach().to(device="cpu", dtype=torch.int64)
            else:
                subset_index_tensor = torch.tensor(
                    [int(x) for x in subset_indices],
                    dtype=torch.int64,
                )
            subset_index_tensor = subset_index_tensor.contiguous()
            if subset_index_tensor.numel() == 0:
                raise ValueError("subset_indices must contain at least one index.")

        if manifest_index is None:
            manifest_index = ManifestIndex.build(
                manifest_path=self.manifest_path,
                show_progress=show_manifest_progress,
                progress_desc=manifest_progress_desc,
            )
        self.manifest_index = manifest_index

        if subset_index_tensor is None:
            self.sample_indices: torch.Tensor | None = None
            self.num_samples = len(self.manifest_index.offsets)
        else:
            max_index = len(self.manifest_index.offsets) - 1
            invalid_mask = (subset_index_tensor < 0) | (subset_index_tensor > max_index)
            if bool(invalid_mask.any()):
                invalid_indices = subset_index_tensor[invalid_mask][:8].tolist()
                raise ValueError(
                    f"subset_indices contain out-of-range values for manifest: {invalid_indices}"
                )
            self.sample_indices = subset_index_tensor
            self.num_samples = int(subset_index_tensor.numel())

        if self.sample_indices is None:
            self.sample_speaker_codes = self.manifest_index.speaker_codes
            self.sample_num_frames = self.manifest_index.num_frames
        else:
            self.sample_speaker_codes = self.manifest_index.speaker_codes[self.sample_indices]
            self.sample_num_frames = self.manifest_index.num_frames[self.sample_indices]

        valid_speaker_mask = self.sample_speaker_codes >= 0
        self.speaker_group_offsets: torch.Tensor | None = None
        self.speaker_group_indices: torch.Tensor | None = None
        if bool(valid_speaker_mask.any()):
            valid_local_indices = torch.nonzero(valid_speaker_mask, as_tuple=False).flatten()
            valid_codes = self.sample_speaker_codes[valid_local_indices]
            if self.sample_indices is None:
                valid_sample_indices = valid_local_indices
            else:
                valid_sample_indices = self.sample_indices[valid_local_indices]
            num_speakers = len(self.manifest_index.speakers)
            counts = torch.bincount(valid_codes, minlength=num_speakers).to(dtype=torch.int64)
            offsets = torch.empty(num_speakers + 1, dtype=torch.int64)
            offsets[0] = 0
            offsets[1:] = torch.cumsum(counts, dim=0)
            order = torch.argsort(valid_codes, stable=True)
            self.speaker_group_offsets = offsets.contiguous()
            self.speaker_group_indices = valid_sample_indices[order].contiguous()

        if self.num_samples <= 0:
            raise ValueError(f"No valid samples in manifest: {self.manifest_path}")

        # Long clips can be read several times per epoch. Dataset indices then address
        # reads: read i is replica ``read_replica[i]`` of sample ``read_sample[i]``,
        # and every replica draws its own window, reference, captions and tag dropout.
        self.read_sample: torch.Tensor | None = None
        self.read_replica: torch.Tensor | None = None
        self.length_repeat_counts: dict[int, int] = {}
        if length_repeat:
            repeats = length_repeat_counts(self.sample_num_frames, length_repeat)
            values, counts = torch.unique(repeats, return_counts=True)
            self.length_repeat_counts = dict(zip(values.tolist(), counts.tolist(), strict=True))
            if int(repeats.max()) > 1:
                self.read_sample = torch.repeat_interleave(
                    torch.arange(self.num_samples, dtype=torch.int64), repeats
                )
                first = torch.cumsum(repeats, 0) - repeats
                self.read_replica = (
                    torch.arange(self.read_sample.numel(), dtype=torch.int64)
                    - first[self.read_sample]
                ).to(torch.int16)

    def _sample_index(self, index: int) -> int:
        if self.sample_indices is None:
            return int(index)
        return int(self.sample_indices[index])

    def _resolve_latent_path(self, latent_path_raw: str) -> Path:
        latent_path = Path(latent_path_raw).expanduser()
        if not latent_path.is_absolute():
            latent_path = (self.manifest_dir / latent_path).resolve()
        return latent_path

    def _load_latent(self, latent_path_raw: str) -> torch.Tensor:
        latent_path = self._resolve_latent_path(latent_path_raw)
        latent = torch.load(latent_path, map_location="cpu", weights_only=True)
        return coerce_latent_shape(latent, self.latent_dim).float()

    def _sample_ref_concat_indices(
        self,
        target_sample_index: int,
        group_start: int,
        group_end: int,
        ref_min_frames: int,
        ref_max_frames: int,
    ) -> list[int]:
        """
        Pick same-speaker sibling sample indices to concatenate for a long reference.

        Behavior:
        - Exclude the target itself.
        - Skip candidates whose manifest ``num_frames`` is <= 0.
        - Sample a target length uniformly in ``[ref_min_frames, ref_max_frames]``
          and greedily add shuffled candidates until the cumulative length reaches
          or exceeds it. The candidate that causes the crossover is included whole
          (not truncated) to avoid unnatural cut-offs during training.
        - If exhausted before reaching the target, return whatever we have.
        - Return an empty list if no usable candidate exists (caller falls back).
        """
        if self.speaker_group_indices is None:
            return []
        candidates = self.speaker_group_indices[group_start:group_end].tolist()
        candidates = [int(c) for c in candidates if int(c) != int(target_sample_index)]
        if not candidates:
            return []
        random.shuffle(candidates)
        target_frames = random.uniform(float(ref_min_frames), float(ref_max_frames))
        chosen: list[int] = []
        total = 0
        for sample_index in candidates:
            n = int(self.manifest_index.num_frames[sample_index])
            if n <= 0:
                continue
            chosen.append(sample_index)
            total += n
            if total >= target_frames:
                break
        return chosen

    def _build_ref_latent(self, ref_sample_indices: list[int]) -> torch.Tensor:
        """
        Load and concatenate reference latents. Only clamps at the hard
        ``ref_max_frames`` upper bound (model receptive limit); does not truncate
        at the randomly sampled target length.
        """
        pieces: list[torch.Tensor] = []
        for sample_index in ref_sample_indices:
            item = self._read_item_by_sample_index(sample_index)
            pieces.append(self._load_latent(item["latent_path"]))
        ref_latent = torch.cat(pieces, dim=0)
        if self.ref_max_frames is not None and ref_latent.shape[0] > self.ref_max_frames:
            ref_latent = ref_latent[: self.ref_max_frames]
        return ref_latent

    def _manifest_file(self):
        if self._manifest_fp is None or self._manifest_fp.closed:
            self._manifest_fp = self.manifest_path.open("r", encoding="utf-8")
        return self._manifest_fp

    def _read_item(self, index: int) -> dict[str, Any]:
        return self._read_item_by_sample_index(self._sample_index(index))

    def _read_item_by_sample_index(self, sample_index: int) -> dict[str, Any]:
        fp = self._manifest_file()
        fp.seek(int(self.manifest_index.offsets[sample_index]))
        line = fp.readline()
        if line == "":
            raise ValueError(
                f"Unexpected EOF while reading manifest sample_index={sample_index}: {self.manifest_path}"
            )
        item = json.loads(line)
        if "text" not in item or "latent_path" not in item:
            raise ValueError(f"Invalid manifest line (needs text and latent_path): {line.rstrip()}")
        return item

    def __len__(self) -> int:
        return self.num_samples if self.read_sample is None else int(self.read_sample.numel())

    def length_bucket_values(self) -> torch.Tensor:
        lengths = self.sample_num_frames.detach().to(device="cpu", dtype=torch.int64).clone()
        if self.read_sample is not None:
            lengths = lengths[self.read_sample]
        return lengths

    @property
    def epoch(self):
        return int(self._epoch.item())

    @epoch.setter
    def epoch(self, value):
        self._epoch.fill_(int(value))

    def __getstate__(self):
        # Spawned workers open their own manifest handle on first access.
        return {**self.__dict__, "_manifest_fp": None}

    def __del__(self):
        handle = getattr(self, "_manifest_fp", None)
        if handle is not None:
            handle.close()

    def __getitem__(self, index: int) -> dict[str, Any]:
        state = random.getstate()
        replica = 0
        if self.read_sample is not None:
            replica = int(self.read_replica[index])
            index = int(self.read_sample[index])
        seed = f"{self.base_seed}:{self.epoch}:{self._sample_index(index)}"
        random.seed(f"{seed}:{replica}" if replica else seed)
        try:
            return self._get_item(index)
        finally:
            random.setstate(state)

    def _get_item(self, index: int) -> dict[str, Any]:
        item = self._read_item(index)
        latent = self._load_latent(item["latent_path"])

        ref_latent: torch.Tensor | None = None
        has_speaker = False
        if self.speaker_group_offsets is not None:
            speaker_code = int(self.sample_speaker_codes[index])
            if speaker_code >= 0:
                group_start = int(self.speaker_group_offsets[speaker_code])
                group_end = int(self.speaker_group_offsets[speaker_code + 1])
                group_size = group_end - group_start
            else:
                group_start = 0
                group_end = 0
                group_size = 0
            if group_size > 1 and self.speaker_group_indices is not None:
                target_sample_index = self._sample_index(index)
                if self.ref_min_frames is not None and self.ref_max_frames is not None:
                    ref_indices = self._sample_ref_concat_indices(
                        target_sample_index=target_sample_index,
                        group_start=group_start,
                        group_end=group_end,
                        ref_min_frames=self.ref_min_frames,
                        ref_max_frames=self.ref_max_frames,
                    )
                    if ref_indices:
                        ref_latent = self._build_ref_latent(ref_indices)
                        has_speaker = True
                if ref_latent is None:
                    candidate_pos = group_start + random.randrange(group_size - 1)
                    ref_sample_index = int(self.speaker_group_indices[candidate_pos])
                    if ref_sample_index == self._sample_index(index):
                        ref_sample_index = int(self.speaker_group_indices[group_end - 1])
                    ref_item = self._read_item_by_sample_index(ref_sample_index)
                    ref_latent = self._load_latent(ref_item["latent_path"])
                    has_speaker = True

        # A row without a caption list (no key, null or an empty list) has no such
        # condition; the empty string is what the tokenizer masks out.
        captions = {}
        for key in ("voice_captions", "style_captions"):
            values = item.get(key)
            if values is None:
                values = []
            if not isinstance(values, list):
                raise ValueError(f"Row {index}: {key} must be a string array")
            if any(not isinstance(v, str) or not v.strip() for v in values):
                raise ValueError(f"Row {index}: {key} contains a non-string or empty caption")
            captions[key] = _caption_candidates(values) or [""]
        length = latent.shape[0]
        if not 0 < length <= self.sampling.max_clip_frames:
            raise ValueError(f"Row {index}: {length} frames exceeds clip policy")
        if int(item.get("num_frames", length)) != length:
            raise ValueError(f"Row {index}: num_frames differs from full latent length")
        text = item["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Row {index}: empty text")

        start, target, prefix = (
            (0, 1, 0) if self.duration_only else sample_window(length, self.sampling)
        )
        voice = random.choice(captions["voice_captions"])
        style = random.choice(captions["style_captions"])
        tag_dropped = False
        if self.tag_dropout and random.random() < self.tag_dropout:
            stripped = tag_dropout_text(text)
            if stripped is not None:
                text = stripped
                tag_dropped = True
        return {
            "text": text,
            "voice": voice,
            "style": style,
            "latent": latent[start : start + target],
            "prefix_latent": latent[start - prefix : start],
            "target_start": start,
            "num_frames": length,
            "ref_latent": ref_latent if has_speaker else torch.zeros(1, self.latent_dim),
            "has_speaker": has_speaker,
            "tag_dropped": tag_dropped,
        }


@dataclass(frozen=True)
class ManifestIndex:
    """Byte offset, speaker and length of every manifest row, so that rows are read on
    demand. Cached next to the manifest and rebuilt when the manifest's size or
    modification time changes."""

    offsets: torch.Tensor
    speaker_codes: torch.Tensor
    speakers: list[str]
    num_frames: torch.Tensor

    @staticmethod
    def _cache_path(manifest_path: Path) -> Path:
        return manifest_path.with_name(manifest_path.name + ".irodori_index.pt")

    @staticmethod
    def _load_cache(manifest_path: Path) -> ManifestIndex | None:
        cache_path = ManifestIndex._cache_path(manifest_path)
        if not cache_path.exists():
            return None
        stat = manifest_path.stat()
        try:
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("version") != _MANIFEST_INDEX_CACHE_VERSION:
            return None
        if payload.get("manifest_size") != stat.st_size:
            return None
        if payload.get("manifest_mtime_ns") != stat.st_mtime_ns:
            return None

        offsets = payload.get("offsets")
        speaker_codes = payload.get("speaker_codes")
        speakers = payload.get("speakers")
        num_frames = payload.get("num_frames")
        if not isinstance(offsets, torch.Tensor) or offsets.ndim != 1:
            return None
        if not isinstance(speaker_codes, torch.Tensor) or speaker_codes.ndim != 1:
            return None
        if not isinstance(speakers, list):
            return None
        if not isinstance(num_frames, torch.Tensor) or num_frames.ndim != 1:
            return None
        if offsets.numel() != speaker_codes.numel() or offsets.numel() != num_frames.numel():
            return None
        speakers = [str(x) for x in speakers]
        return ManifestIndex(
            offsets=offsets.detach().to(device="cpu", dtype=torch.int64).contiguous(),
            speaker_codes=speaker_codes.detach().to(device="cpu", dtype=torch.int64).contiguous(),
            speakers=speakers,
            num_frames=num_frames.detach().to(device="cpu", dtype=torch.int64).contiguous(),
        )

    def _save_cache(self, manifest_path: Path) -> None:
        cache_path = self._cache_path(manifest_path)
        stat = manifest_path.stat()
        payload = {
            "version": _MANIFEST_INDEX_CACHE_VERSION,
            "manifest_size": stat.st_size,
            "manifest_mtime_ns": stat.st_mtime_ns,
            "offsets": self.offsets.detach().to(device="cpu", dtype=torch.int64).contiguous(),
            "speaker_codes": self.speaker_codes.detach()
            .to(device="cpu", dtype=torch.int64)
            .contiguous(),
            "speakers": self.speakers,
            "num_frames": self.num_frames.detach().to(device="cpu", dtype=torch.int64).contiguous(),
        }
        tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        try:
            torch.save(payload, tmp_path)
            tmp_path.replace(cache_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    @classmethod
    def build(
        cls,
        manifest_path: Path,
        *,
        show_progress: bool = False,
        progress_desc: str | None = None,
    ) -> ManifestIndex:
        cached = cls._load_cache(manifest_path)
        if cached is not None:
            if show_progress:
                print(f"Loaded manifest index cache: {cls._cache_path(manifest_path)}")
            return cached

        offsets: list[int] = []
        speaker_codes: list[int] = []
        speaker_id_to_code: dict[str, int] = {}
        speakers: list[str] = []
        num_frames: list[int] = []
        total_bytes = manifest_path.stat().st_size
        if progress_desc is None:
            progress_desc = f"Index Manifest ({manifest_path.name})"
        pbar = tqdm(
            total=total_bytes,
            unit="B",
            unit_scale=True,
            dynamic_ncols=True,
            desc=progress_desc,
            disable=not show_progress,
            leave=False,
        )
        with manifest_path.open("r", encoding="utf-8") as f:
            try:
                while True:
                    offset = f.tell()
                    line = f.readline()
                    if line == "":
                        break
                    pbar.update(len(line.encode("utf-8")))
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if "text" not in item or "latent_path" not in item:
                        raise ValueError(
                            f"Invalid manifest line (needs text and latent_path): {line.rstrip()}"
                        )
                    offsets.append(offset)
                    speaker_id = item.get("speaker_id")
                    if speaker_id is None:
                        speaker_codes.append(-1)
                    else:
                        speaker_id = str(speaker_id)
                        speaker_code = speaker_id_to_code.get(speaker_id)
                        if speaker_code is None:
                            speaker_code = len(speakers)
                            speaker_id_to_code[speaker_id] = speaker_code
                            speakers.append(speaker_id)
                        speaker_codes.append(int(speaker_code))
                    num_frames.append(max(0, int(item.get("num_frames", 0) or 0)))
            finally:
                pbar.close()
        if not offsets:
            raise ValueError(f"No valid samples in manifest: {manifest_path}")
        index = cls(
            offsets=torch.tensor(offsets, dtype=torch.int64),
            speaker_codes=torch.tensor(speaker_codes, dtype=torch.int64),
            speakers=speakers,
            num_frames=torch.tensor(num_frames, dtype=torch.int64),
        )
        index._save_cache(manifest_path)
        return index


@dataclass
class TTSCollator:
    """Tokenizes text and captions (see ``tokenizer.encode_text_conditions``) and pads the
    latents."""

    tokenizer: PretrainedTextTokenizer
    latent_dim: int
    max_text_len: int
    max_voice_len: int
    max_style_len: int
    # Also encode each text with its annotation tags removed (MeanFlow teacher, tag CFG).
    include_untagged_text: bool = False

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [x["text"] for x in batch]
        bsz = len(batch)
        out = encode_text_conditions(
            self.tokenizer,
            texts,
            [x["voice"] for x in batch],
            [x["style"] for x in batch],
            max_text_len=self.max_text_len,
            max_voice_len=self.max_voice_len,
            max_style_len=self.max_style_len,
            include_untagged_text=self.include_untagged_text,
            tags_already_dropped=[bool(x.get("tag_dropped")) for x in batch],
        )

        latents = [x["latent"] for x in batch]  # each: (T, D)
        latent_batch = torch.zeros(
            (bsz, max(x.shape[0] for x in latents), self.latent_dim), dtype=torch.float32
        )
        latent_mask = torch.zeros(latent_batch.shape[:2], dtype=torch.bool)
        for i, latent in enumerate(latents):
            n = latent.shape[0]
            latent_batch[i, :n] = latent
            latent_mask[i, :n] = True

        ref_latents = [x["ref_latent"] for x in batch]  # each: (T_ref, D)
        ref_batch = torch.zeros(
            (bsz, max(x.shape[0] for x in ref_latents), self.latent_dim), dtype=torch.float32
        )
        ref_mask = torch.zeros(ref_batch.shape[:2], dtype=torch.bool)
        for i, ref_latent in enumerate(ref_latents):
            n = ref_latent.shape[0]
            ref_batch[i, :n] = ref_latent
            # Rows without a reference carry a fully masked placeholder.
            ref_mask[i, :n] = bool(batch[i]["has_speaker"])

        out.update(
            num_frames=torch.tensor([int(x["num_frames"]) for x in batch], dtype=torch.long),
            latent=latent_batch,
            latent_mask=latent_mask,
            ref_latent=ref_batch,
            ref_mask=ref_mask,
        )
        out["prefix_latent"], out["prefix_mask"] = pad_latents([x["prefix_latent"] for x in batch])
        out["target_start"] = torch.tensor([x["target_start"] for x in batch], dtype=torch.long)
        out["tag_dropped"] = torch.tensor(
            [x.get("tag_dropped", False) for x in batch], dtype=torch.bool
        )
        out["has_scoped_tag"] = torch.tensor(
            [any(tag in text for tag in _SCOPED_OPENING_TAGS) for text in texts],
            dtype=torch.bool,
        )
        return out


def pad_latents(values):
    # A masked dummy token keeps all-empty prefixes valid for SDPA and DDP.
    length = max(1, max(len(x) for x in values))
    result = values[0].new_zeros(len(values), length, values[0].shape[-1])
    mask = torch.zeros(len(values), length, dtype=torch.bool)
    for i, value in enumerate(values):
        result[i, : len(value)] = value
        mask[i, : len(value)] = True
    return result, mask
