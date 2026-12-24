"""Named local weight files for Gradio, indexed by component and storage precision."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

from .checkpoint import SAFETENSORS_CONFIG_KEY, read_safetensors_metadata
from .devices import MX_PRECISIONS, RUNTIME_DTYPES
from .packed_weights import FORMAT, PACKED_DTYPES
from .quantization import parse_quantization_metadata

MANUAL = "Manual path or Hugging Face"


def file_precisions(path: Path, component: str) -> tuple[str, ...]:
    """Inspect only safetensors headers. Original checkpoints support runtime casting."""
    if path.suffix.lower() == (".pt" if component == "model" else ".pth"):
        return tuple(RUNTIME_DTYPES)
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"Unsupported {component} file {path}")
    metadata = read_safetensors_metadata(path)
    if "irodori_format" in metadata:
        precision = metadata.get("precision")
        if precision not in (*PACKED_DTYPES, *MX_PRECISIONS):
            raise ValueError(f"Unsupported precision {precision!r} in {path}")
        if metadata["irodori_format"] != FORMAT or metadata.get("component") != component:
            raise ValueError(f"Expected an optimized {component} checkpoint in {path}")
        return (precision,)
    if component != "model" or SAFETENSORS_CONFIG_KEY not in metadata:
        raise ValueError(f"Expected a complete {component} checkpoint in {path}")
    if parse_quantization_metadata(metadata) is not None:
        return ("bf16",)
    return tuple(RUNTIME_DTYPES)


def _index(base: Path, component: str, paths) -> dict[str, str]:
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
        raise ValueError(f"Expected a path or list of paths for {component}")
    result = {}
    for raw in paths:
        path = (base / Path(raw).expanduser()).resolve()
        if not path.is_file():
            warnings.warn(f"Skipping missing {component} file {path}", stacklevel=2)
            continue
        for precision in file_precisions(path, component):
            if precision in result:
                raise ValueError(
                    f"Two {component} files provide {precision}. Give them separate source names."
                )
            result[precision] = str(path)
    return result


@dataclass(frozen=True)
class ModelSources:
    models: dict[str, dict[str, str]]
    codecs: dict[str, dict[str, str]]

    @classmethod
    def read(cls, path: str | Path) -> ModelSources:
        path = Path(path).expanduser().resolve()
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f"{path} must map source names to weight files")
        models, codecs = {}, {}
        for name, entry in entries.items():
            if (
                not name.strip()
                or name == MANUAL
                or not isinstance(entry, dict)
                or not entry
                or set(entry) - {"model", "codec"}
            ):
                raise ValueError(
                    f"Invalid model source {name!r} in {path}. Use model and/or codec paths."
                )
            for kind, items in (("model", models), ("codec", codecs)):
                try:
                    variants = _index(path.parent, kind, entry.get(kind, []))
                except Exception as exc:
                    raise ValueError(f"{path} ({name}, {kind}) {exc}") from exc
                if variants:
                    items[name] = variants
        if not models and not codecs:
            raise ValueError(f"No installed weights found in {path}")
        return cls(models, codecs)

    def variants(self, model_source, codec_source):
        model = self.models[model_source] if model_source != MANUAL else None
        codec = self.codecs[codec_source] if codec_source != MANUAL else None
        return model, codec

    def resolve(self, values: dict) -> dict:
        """Resolve the current selection again for both Load and Generate."""
        values = dict(values)
        model, codec = self.variants(values["model_source"], values["codec_source"])
        for variants, field, role in (
            (model, "checkpoint_source", "model"),
            (codec, "codec_repo", "codec"),
        ):
            precision = values[role + "_precision"]
            if not precision or (variants is not None and precision not in variants):
                raise ValueError(f"Select an available {role} precision for this source and device")
            if variants is not None:
                values[field] = variants[precision]
        return values
