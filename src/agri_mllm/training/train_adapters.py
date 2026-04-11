from __future__ import annotations

import argparse
import json
from pathlib import Path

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

    dataset = FeatureBackedMultimodalDataset(args.train_jsonl, root_dir=args.root_dir)
    inferred_dims = dataset.infer_feature_dims()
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
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    optimizer = AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    global_step = 0
    for epoch_idx in range(args.epochs):
        progress = tqdm(train_loader, desc=f"epoch {epoch_idx + 1}/{args.epochs}")
        optimizer.zero_grad(set_to_none=True)
        batch_idx = 0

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

            loss = outputs.loss / args.grad_accum_steps
            loss.backward()

            if batch_idx % args.grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                progress.set_postfix({"loss": f"{loss.item() * args.grad_accum_steps:.4f}"})

                if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    save_training_artifacts(model, tokenizer, args, output_dir, step=global_step)

        if batch_idx > 0 and batch_idx % args.grad_accum_steps != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

    save_training_artifacts(model, tokenizer, args, output_dir)


if __name__ == "__main__":
    main()
