from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer

from agri_mllm.modeling.architecture import AgricultureMultiInputModel
from agri_mllm.modeling.config import AgricultureModelConfig, ProjectorConfig
from agri_mllm.training.data import FeatureBackedMultimodalDataset, MultimodalBatchCollator

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multimodal adapters/projectors on top of a Hugging Face LLM.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", default=None)
    parser.add_argument("--val-split-ratio", type=float, default=0.1)
    parser.add_argument("--val-split-seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/adapter_training")
    parser.add_argument("--root-dir", default=None)
    parser.add_argument("--crop-image-dim", type=int, default=0)
    parser.add_argument("--pdf-figure-dim", type=int, default=0)
    parser.add_argument("--audio-dim", type=int, default=0)
    parser.add_argument("--projector-hidden-dim", type=int, default=1024)
    parser.add_argument("--projector-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--unfreeze-last-n-layers", type=int, default=0)
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--torch-dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto")
    parser.add_argument("--focus-modality", choices=["all", "image-text"], default="all")
    parser.add_argument("--train-crop-image-adapter", type=int, choices=[0, 1], default=None)
    parser.add_argument("--train-pdf-figure-adapter", type=int, choices=[0, 1], default=None)
    parser.add_argument("--train-audio-adapter", type=int, choices=[0, 1], default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_torch_dtype(name: str):
    if name == "auto":
        return None
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def build_model(
    args: argparse.Namespace,
    crop_image_dim: int,
    pdf_figure_dim: int,
    audio_dim: int,
) -> tuple[AgricultureMultiInputModel, AutoTokenizer]:
    hf_config = AutoConfig.from_pretrained(args.model_name)
    hidden_size = getattr(hf_config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError(f"Could not infer hidden_size from model config for {args.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    if args.focus_modality == "image-text":
        default_train_crop = True
        default_train_pdf = False
        default_train_audio = False
    else:
        default_train_crop = True
        default_train_pdf = True
        default_train_audio = True

    train_crop = default_train_crop if args.train_crop_image_adapter is None else bool(args.train_crop_image_adapter)
    train_pdf = default_train_pdf if args.train_pdf_figure_adapter is None else bool(args.train_pdf_figure_adapter)
    train_audio = default_train_audio if args.train_audio_adapter is None else bool(args.train_audio_adapter)

    modality_order = tuple(
        name
        for name, enabled in (
            ("crop_image", train_crop),
            ("pdf_figure", train_pdf),
            ("audio", train_audio),
        )
        if enabled
    )
    if not modality_order:
        modality_order = ("crop_image",)

    multimodal_config = AgricultureModelConfig(
        llm_hidden_size=hidden_size,
        crop_image=ProjectorConfig(
            input_dim=crop_image_dim,
            hidden_dim=args.projector_hidden_dim,
            output_dim=hidden_size,
            num_layers=args.projector_layers,
            dropout=args.dropout,
        ),
        pdf_figure=ProjectorConfig(
            input_dim=pdf_figure_dim,
            hidden_dim=args.projector_hidden_dim,
            output_dim=hidden_size,
            num_layers=args.projector_layers,
            dropout=args.dropout,
        ),
        audio=ProjectorConfig(
            input_dim=audio_dim,
            hidden_dim=args.projector_hidden_dim,
            output_dim=hidden_size,
            num_layers=args.projector_layers,
            dropout=args.dropout,
        ),
        dropout=args.dropout,
            train_crop_image_adapter=train_crop,
            train_pdf_figure_adapter=train_pdf,
            train_audio_adapter=train_audio,
            modality_order=modality_order,
    )

    model = AgricultureMultiInputModel.from_pretrained_llm(
        args.model_name,
        multimodal_config,
        torch_dtype=resolve_torch_dtype(args.torch_dtype),
    )

    if len(tokenizer) > model.llm.get_input_embeddings().num_embeddings:
        model.llm.resize_token_embeddings(len(tokenizer))

    model.llm.config.pad_token_id = tokenizer.pad_token_id
    model.train_adapters_only()
    if args.unfreeze_last_n_layers > 0:
        model.unfreeze_llm_layers(args.unfreeze_last_n_layers)
    return model, tokenizer


def move_batch_to_device(batch: dict[str, torch.Tensor | None], device: str) -> dict[str, torch.Tensor | None]:
    moved: dict[str, torch.Tensor | None] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def load_jsonl_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def write_jsonl_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")


def resolve_train_val_paths(args: argparse.Namespace, output_dir: Path) -> tuple[Path, Path | None]:
    train_path = Path(args.train_jsonl)

    if args.val_jsonl:
        return train_path, Path(args.val_jsonl)

    if args.val_split_ratio <= 0:
        return train_path, None

    if args.val_split_ratio >= 1:
        raise ValueError("--val-split-ratio must be in [0, 1).")

    lines = load_jsonl_lines(train_path)
    if len(lines) < 2:
        print("[val] Not enough records to create a validation split; continuing without validation.")
        return train_path, None

    shuffled = list(lines)
    random.Random(args.val_split_seed).shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * args.val_split_ratio))
    val_count = min(val_count, len(shuffled) - 1)

    val_lines = shuffled[:val_count]
    train_lines = shuffled[val_count:]

    split_dir = output_dir / "splits"
    split_train_path = split_dir / "train_split.jsonl"
    split_val_path = split_dir / "val_split.jsonl"

    write_jsonl_lines(split_train_path, train_lines)
    write_jsonl_lines(split_val_path, val_lines)

    print(
        f"[val] Created validation split at {split_val_path} "
        f"({len(val_lines)} val / {len(train_lines)} train records)."
    )
    return split_train_path, split_val_path


def evaluate_model(
    model: AgricultureMultiInputModel,
    loader: DataLoader,
    device: str,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    batch_count = 0

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                crop_image_features=batch["crop_image_features"],
                crop_image_mask=batch["crop_image_mask"],
                pdf_figure_features=batch["pdf_figure_features"],
                pdf_figure_mask=batch["pdf_figure_mask"],
                audio_features=batch["audio_features"],
                audio_mask=batch["audio_mask"],
            )
            total_loss += float(outputs.loss.item())
            batch_count += 1

    model.train()

    if batch_count == 0:
        return float("nan"), float("inf")

    avg_loss = total_loss / batch_count
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")
    return avg_loss, perplexity


def save_training_artifacts(
    model: AgricultureMultiInputModel,
    tokenizer,
    args: argparse.Namespace,
    output_dir: Path,
    step: int | None = None,
) -> None:
    if step is None:
        target_dir = output_dir
    else:
        target_dir = output_dir / f"checkpoint-step-{step}"
    target_dir.mkdir(parents=True, exist_ok=True)

    adapter_state = {
        key: value.cpu()
        for key, value in model.state_dict().items()
        if key.startswith("crop_image_projector")
        or key.startswith("pdf_figure_projector")
        or key.startswith("audio_projector")
        or key.startswith("input_layer_norm")
        or key.startswith("modality_embeddings")
    }
    torch.save(adapter_state, target_dir / "adapter_state.pt")

    with (target_dir / "training_args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    tokenizer.save_pretrained(target_dir / "tokenizer")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl_path, val_jsonl_path = resolve_train_val_paths(args, output_dir)
    args.train_jsonl = str(train_jsonl_path)
    args.val_jsonl = str(val_jsonl_path) if val_jsonl_path is not None else None

    train_dataset = FeatureBackedMultimodalDataset(train_jsonl_path, root_dir=args.root_dir)
    inferred_dims = train_dataset.infer_feature_dims()
    base_dim = next((value for value in inferred_dims.values() if value > 0), 0)
    if base_dim <= 0:
        raise ValueError("Could not infer any modality feature dimensions from the dataset.")

    crop_image_dim = args.crop_image_dim or inferred_dims["crop_image_dim"] or base_dim
    pdf_figure_dim = args.pdf_figure_dim or inferred_dims["pdf_figure_dim"] or base_dim
    audio_dim = args.audio_dim or inferred_dims["audio_dim"] or base_dim

    model, tokenizer = build_model(
        args,
        crop_image_dim=crop_image_dim,
        pdf_figure_dim=pdf_figure_dim,
        audio_dim=audio_dim,
    )
    model.to(args.device)
    model.train()

    collator = MultimodalBatchCollator(tokenizer=tokenizer, max_length=args.max_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    val_loader = None
    if val_jsonl_path is not None:
        val_dataset = FeatureBackedMultimodalDataset(val_jsonl_path, root_dir=args.root_dir)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collator,
        )

    optimizer = AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    global_step = 0
    best_val_loss = float("inf")
    best_epoch: int | None = None

    for epoch_idx in range(args.epochs):
        progress = tqdm(train_loader, desc=f"epoch {epoch_idx + 1}/{args.epochs}")
        optimizer.zero_grad(set_to_none=True)
        batch_idx = 0
        epoch_loss_sum = 0.0
        epoch_loss_count = 0

        for batch_idx, batch in enumerate(progress, start=1):
            batch = move_batch_to_device(batch, args.device)
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                crop_image_features=batch["crop_image_features"],
                crop_image_mask=batch["crop_image_mask"],
                pdf_figure_features=batch["pdf_figure_features"],
                pdf_figure_mask=batch["pdf_figure_mask"],
                audio_features=batch["audio_features"],
                audio_mask=batch["audio_mask"],
            )

            batch_loss = float(outputs.loss.item())
            epoch_loss_sum += batch_loss
            epoch_loss_count += 1

            loss = outputs.loss / args.grad_accum_steps
            loss.backward()

            if batch_idx % args.grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                running_avg_loss = epoch_loss_sum / epoch_loss_count
                progress.set_postfix({"avg_loss": f"{running_avg_loss:.4f}"})

                if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    save_training_artifacts(model, tokenizer, args, output_dir, step=global_step)

        if batch_idx > 0 and batch_idx % args.grad_accum_steps != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        epoch_avg_loss = epoch_loss_sum / max(epoch_loss_count, 1)
        epoch_ppl = math.exp(epoch_avg_loss) if epoch_avg_loss < 20 else float("inf")
        epoch_ppl_text = f"{epoch_ppl:.4f}" if math.isfinite(epoch_ppl) else "inf"
        print(f"[train] epoch {epoch_idx + 1}/{args.epochs}: avg_loss={epoch_avg_loss:.4f}, perplexity={epoch_ppl_text}")

        if val_loader is not None:
            val_loss, val_ppl = evaluate_model(model, val_loader, args.device)
            ppl_text = f"{val_ppl:.4f}" if math.isfinite(val_ppl) else "inf"
            print(f"[val] epoch {epoch_idx + 1}/{args.epochs}: loss={val_loss:.4f}, perplexity={ppl_text}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch_idx + 1
                best_dir = output_dir / "best"
                save_training_artifacts(model, tokenizer, args, best_dir)
                with (best_dir / "best_metrics.json").open("w", encoding="utf-8") as handle:
                    json.dump(
                        {
                            "best_epoch": best_epoch,
                            "best_val_loss": best_val_loss,
                            "best_val_perplexity": val_ppl,
                        },
                        handle,
                        indent=2,
                    )
                print(f"[val] new best checkpoint saved at epoch {best_epoch} with val_loss={best_val_loss:.4f}")

    save_training_artifacts(model, tokenizer, args, output_dir)

    if best_epoch is not None:
        print(f"[val] best epoch={best_epoch}, best_val_loss={best_val_loss:.4f}, best_dir={output_dir / 'best'}")


if __name__ == "__main__":
    main()
