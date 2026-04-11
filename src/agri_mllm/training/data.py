from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


class FeatureBackedMultimodalDataset(Dataset):
    """
    Dataset for adapter training from precomputed modality features.

    Each JSONL record may contain:
    - prompt
    - answer
    - crop_image_feature_path
    - pdf_figure_feature_path
    - audio_feature_path
    """

    def __init__(self, jsonl_path: str | Path, root_dir: str | Path | None = None) -> None:
        self.records = _load_jsonl(jsonl_path)
        self.root_dir = Path(root_dir) if root_dir is not None else Path(jsonl_path).resolve().parent

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_feature_path(self, value: str | None) -> Path | None:
        if not value:
            return None
        path = Path(value)
        if path.is_absolute():
            return path

        if path.exists():
            return path.resolve()

        candidate = (self.root_dir / path).resolve()
        if candidate.exists():
            return candidate

        return candidate

    def _load_feature_tensor(self, value: str | None) -> torch.Tensor | None:
        path = self._resolve_feature_path(value)
        if path is None:
            return None
        tensor = torch.load(path, map_location="cpu")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected tensor at {path}, got {type(tensor)!r}")
        if tensor.dim() not in (1, 2):
            raise ValueError(f"Expected feature tensor to have 1 or 2 dims at {path}, got shape {tuple(tensor.shape)}")
        return tensor.float()

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        return {
            "prompt": record["prompt"],
            "answer": record["answer"],
            "crop_image_features": self._load_feature_tensor(record.get("crop_image_feature_path")),
            "pdf_figure_features": self._load_feature_tensor(record.get("pdf_figure_feature_path")),
            "audio_features": self._load_feature_tensor(record.get("audio_feature_path")),
        }

    def infer_feature_dims(self) -> dict[str, int]:
        dims = {
            "crop_image_dim": 0,
            "pdf_figure_dim": 0,
            "audio_dim": 0,
        }

        for record in self.records:
            if dims["crop_image_dim"] == 0:
                tensor = self._load_feature_tensor(record.get("crop_image_feature_path"))
                if tensor is not None:
                    dims["crop_image_dim"] = tensor.shape[-1]

            if dims["pdf_figure_dim"] == 0:
                tensor = self._load_feature_tensor(record.get("pdf_figure_feature_path"))
                if tensor is not None:
                    dims["pdf_figure_dim"] = tensor.shape[-1]

            if dims["audio_dim"] == 0:
                tensor = self._load_feature_tensor(record.get("audio_feature_path"))
                if tensor is not None:
                    dims["audio_dim"] = tensor.shape[-1]

            if all(value > 0 for value in dims.values()):
                break

        return dims


@dataclass(slots=True)
class MultimodalBatchCollator:
    tokenizer: Any
    max_length: int = 512
    ignore_index: int = -100
    label_pad_token_id: int = -100
    prompt_template: str = "Question:\n{prompt}\n\nAnswer:\n"

    def _build_text_fields(self, prompt: str, answer: str) -> tuple[list[int], list[int]]:
        prompt_text = self.prompt_template.format(prompt=prompt)
        answer_text = answer
        if self.tokenizer.eos_token:
            answer_text = answer_text + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(prompt_text + answer_text, add_special_tokens=False)["input_ids"]
        full_ids = full_ids[: self.max_length]

        labels = list(full_ids)
        prompt_len = min(len(prompt_ids), len(full_ids))
        for idx in range(prompt_len):
            labels[idx] = self.ignore_index

        return full_ids, labels

    def _pad_text_sequences(self, sequences: list[list[int]], pad_value: int) -> torch.Tensor:
        max_seq_len = max(len(seq) for seq in sequences)
        result = torch.full((len(sequences), max_seq_len), pad_value, dtype=torch.long)
        for row_idx, seq in enumerate(sequences):
            result[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return result

    def _ensure_seq(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 1:
            return tensor.unsqueeze(0)
        return tensor

    def _pad_modality(self, tensors: list[torch.Tensor | None]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        present = [tensor for tensor in tensors if tensor is not None]
        if not present:
            return None, None

        present = [self._ensure_seq(tensor) for tensor in present]
        feature_dim = present[0].size(-1)
        max_seq_len = max(tensor.size(0) for tensor in present)
        batch_size = len(tensors)

        values = torch.zeros(batch_size, max_seq_len, feature_dim, dtype=torch.float)
        mask = torch.zeros(batch_size, max_seq_len, dtype=torch.long)

        for row_idx, tensor in enumerate(tensors):
            if tensor is None:
                continue
            tensor = self._ensure_seq(tensor).float()
            seq_len = tensor.size(0)
            values[row_idx, :seq_len] = tensor
            mask[row_idx, :seq_len] = 1

        return values, mask

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor | None]:
        text_pairs = [self._build_text_fields(ex["prompt"], ex["answer"]) for ex in examples]
        input_id_lists = [pair[0] for pair in text_pairs]
        label_lists = [pair[1] for pair in text_pairs]

        if self.tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id before collation.")

        input_ids = self._pad_text_sequences(input_id_lists, self.tokenizer.pad_token_id)
        labels = self._pad_text_sequences(label_lists, self.label_pad_token_id)
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

        crop_values, crop_mask = self._pad_modality([ex["crop_image_features"] for ex in examples])
        figure_values, figure_mask = self._pad_modality([ex["pdf_figure_features"] for ex in examples])
        audio_values, audio_mask = self._pad_modality([ex["audio_features"] for ex in examples])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "crop_image_features": crop_values,
            "crop_image_mask": crop_mask,
            "pdf_figure_features": figure_values,
            "pdf_figure_mask": figure_mask,
            "audio_features": audio_values,
            "audio_mask": audio_mask,
        }
