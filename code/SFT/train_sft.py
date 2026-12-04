from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as functional
import yaml
from datasets import Dataset, load_from_disk
from transformers import DataCollatorForSeq2Seq


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from llamafactory.data import SFTDataCollatorWith4DAttentionMask, get_template_and_fix_tokenizer
from llamafactory.data.processor.processor_utils import infer_seqlen
from llamafactory.extras.constants import IGNORE_INDEX, VIDEO_PLACEHOLDER
from llamafactory.hparams import get_train_args
from llamafactory.model import load_model, load_tokenizer
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VideoPerceiver SFT with LlamaFactory components.")
    parser.add_argument("--config", required=True, help="Path to the nested YAML configuration.")
    parser.add_argument("--rebuild-cache", action="store_true", help="Rebuild the tokenized manifest cache.")
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            required = {"full_video", "absent_video", "prompt", "answer"}
            missing = required - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number} is missing fields: {sorted(missing)}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No training examples found in {path}.")
    return rows


def normalize_keywords(row: dict[str, Any]) -> str:
    keywords = row.get("keywords") or []
    if isinstance(keywords, str):
        keyword_text = keywords
    else:
        keyword_text = "; ".join(str(keyword) for keyword in keywords)
    return keyword_text or str(row.get("caption") or row["answer"])


def encode_video_example(
    row: dict[str, Any],
    video_path: str,
    tokenizer: Any,
    processor: Any,
    template: Any,
    cutoff_len: int,
) -> tuple[list[int], list[int], int]:
    prompt = str(row["prompt"])
    if VIDEO_PLACEHOLDER not in prompt:
        prompt = f"{VIDEO_PLACEHOLDER}\n{prompt}"
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": str(row["answer"])},
    ]
    videos = [video_path]
    messages = template.mm_plugin.process_messages(messages, [], videos, [], processor)
    input_ids, labels = template.mm_plugin.process_token_ids([], [], [], videos, [], tokenizer, processor)
    source_ids, target_ids = template.encode_oneturn(tokenizer, messages)
    remaining = cutoff_len - len(input_ids) - (1 if template.efficient_eos else 0)
    source_len, target_len = infer_seqlen(len(source_ids), len(target_ids), max(remaining, 0))
    source_ids = source_ids[:source_len]
    target_ids = target_ids[:target_len]
    input_ids += source_ids + target_ids
    labels += [IGNORE_INDEX] * source_len + target_ids
    representation_index = max(0, len(input_ids) - len(target_ids) - 1)
    if template.efficient_eos and len(input_ids) < cutoff_len:
        input_ids.append(tokenizer.eos_token_id)
        labels.append(tokenizer.eos_token_id)
    return input_ids, labels, representation_index


def encode_text_example(row: dict[str, Any], tokenizer: Any, cutoff_len: int) -> tuple[list[int], list[int]]:
    text = f"Event-action keywords: {normalize_keywords(row)}"
    input_ids = tokenizer.encode(text, add_special_tokens=True)[:cutoff_len]
    if tokenizer.eos_token_id is not None and input_ids and input_ids[-1] != tokenizer.eos_token_id:
        if len(input_ids) == cutoff_len:
            input_ids[-1] = tokenizer.eos_token_id
        else:
            input_ids.append(tokenizer.eos_token_id)
    return input_ids, [IGNORE_INDEX] * len(input_ids)


def cache_fingerprint(
    manifest_path: str, model_name_or_path: str, template_name: str, cutoff_len: int
) -> str:
    payload = {
        "manifest": str(Path(manifest_path).resolve()),
        "manifest_mtime": Path(manifest_path).stat().st_mtime_ns,
        "model": model_name_or_path,
        "template": template_name,
        "cutoff_len": cutoff_len,
        "version": 2,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_encoded_cache(
    rows: list[dict[str, Any]],
    cache_path: Path,
    tokenizer: Any,
    processor: Any,
    template: Any,
    cutoff_len: int,
) -> None:
    records = []
    for index, row in enumerate(rows, start=1):
        full_input_ids, full_labels, full_representation_index = encode_video_example(
            row, row["full_video"], tokenizer, processor, template, cutoff_len
        )
        absent_input_ids, absent_labels, absent_representation_index = encode_video_example(
            row, row["absent_video"], tokenizer, processor, template, cutoff_len
        )
        text_input_ids, text_labels = encode_text_example(row, tokenizer, cutoff_len)
        records.append(
            {
                "sample_id": str(row.get("id", index)),
                "full_video": row["full_video"],
                "absent_video": row["absent_video"],
                "full_input_ids": full_input_ids,
                "full_labels": full_labels,
                "full_representation_index": full_representation_index,
                "absent_input_ids": absent_input_ids,
                "absent_labels": absent_labels,
                "absent_representation_index": absent_representation_index,
                "text_input_ids": text_input_ids,
                "text_labels": text_labels,
            }
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(records).save_to_disk(str(cache_path))


class VideoPerceiverCollator:
    def __init__(self, video_collator: Any, tokenizer: Any) -> None:
        self.video_collator = video_collator
        self.text_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            label_pad_token_id=IGNORE_INDEX,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )

    @staticmethod
    def video_feature(row: dict[str, Any], prefix: str) -> dict[str, Any]:
        return {
            "input_ids": row[f"{prefix}_input_ids"],
            "attention_mask": [1] * len(row[f"{prefix}_input_ids"]),
            "labels": row[f"{prefix}_labels"],
            "images": [],
            "videos": [row[f"{prefix}_video"]],
            "audios": [],
        }

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        full_features = [self.video_feature(row, "full") for row in features]
        absent_features = [self.video_feature(row, "absent") for row in features]
        text_features = [
            {
                "input_ids": row["text_input_ids"],
                "attention_mask": [1] * len(row["text_input_ids"]),
                "labels": row["text_labels"],
            }
            for row in features
        ]
        full_batch = self.video_collator(deepcopy(full_features))
        absent_batch = self.video_collator(deepcopy(absent_features))
        full_batch["representation_indices"] = torch.tensor(
            [row["full_representation_index"] for row in features], dtype=torch.long
        )
        absent_batch["representation_indices"] = torch.tensor(
            [row["absent_representation_index"] for row in features], dtype=torch.long
        )
        return {"full": full_batch, "absent": absent_batch, "text": self.text_collator(text_features)}


def hidden_size_from_config(config: Any) -> int:
    for candidate in (config, getattr(config, "text_config", None)):
        if candidate is not None and getattr(candidate, "hidden_size", None) is not None:
            return int(candidate.hidden_size)
    raise ValueError("Cannot infer the language-model hidden size from the model configuration.")


class ContrastiveHead(nn.Module):
    def __init__(
        self, hidden_size: int, projection_size: int, shared_gradient_scale: float, dropout_probability: float
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, projection_size, bias=False)
        self.shared_gradient_scale = shared_gradient_scale
        self.dropout_probability = dropout_probability

    def forward(self, hidden: torch.Tensor, perturb: bool = False) -> torch.Tensor:
        scaled_hidden = hidden * self.shared_gradient_scale + hidden.detach() * (1.0 - self.shared_gradient_scale)
        if perturb:
            scaled_hidden = functional.dropout(
                scaled_hidden, p=self.dropout_probability, training=self.training
            )
        return functional.normalize(self.projection(scaled_hidden).float(), dim=-1)


class VideoPerceiverTrainer(CustomSeq2SeqTrainer):
    def __init__(
        self,
        *args,
        contrastive_layer: int,
        contrastive_weight: float,
        contrastive_temperature: float,
        contrastive_learning_rate: float,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.contrastive_layer = contrastive_layer
        self.contrastive_weight = contrastive_weight
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_learning_rate = contrastive_learning_rate

    @staticmethod
    def without_labels(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value for key, value in batch.items() if key not in {"labels", "representation_indices"}}

    @staticmethod
    def model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value for key, value in batch.items() if key != "representation_indices"}

    def eos_representation(
        self,
        outputs: Any,
        batch: dict[str, torch.Tensor],
        representation_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("The model did not return hidden states.")
        layer = self.contrastive_layer
        if layer < 0:
            layer = len(hidden_states) + layer
        if layer <= 0 or layer >= len(hidden_states):
            raise IndexError(
                f"contrastive_layer={self.contrastive_layer} is invalid for {len(hidden_states) - 1} LLM blocks."
            )
        hidden = hidden_states[layer]
        attention_mask = batch["attention_mask"]
        if attention_mask.ndim != 2:
            raise ValueError("VideoPerceiver contrastive training requires a 2D attention mask; disable packing.")
        if representation_indices is None:
            eos_indices = attention_mask.long().sum(dim=-1).clamp_min(1) - 1
        else:
            eos_indices = representation_indices.to(hidden.device)
            max_valid_index = attention_mask.long().sum(dim=-1).clamp_min(1) - 1
            eos_indices = torch.minimum(eos_indices, max_valid_index)
        row_indices = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[row_indices, eos_indices]

    def contrastive_loss(
        self,
        full_view: torch.Tensor,
        full_dropout_view: torch.Tensor,
        absent_view: torch.Tensor,
        text_view: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        temperature = self.contrastive_temperature
        batch_size = full_view.shape[0]
        targets = torch.arange(batch_size, device=full_view.device)

        positive_logits = (full_view * full_dropout_view).sum(dim=-1, keepdim=True) / temperature
        absent_logits = full_view @ absent_view.transpose(0, 1) / temperature
        v2v_logits = torch.cat([positive_logits, absent_logits], dim=1)
        v2v_loss = functional.cross_entropy(v2v_logits, torch.zeros_like(targets))

        text_to_full = text_view @ full_view.transpose(0, 1) / temperature
        own_absent = (text_view * absent_view).sum(dim=-1, keepdim=True) / temperature
        t2v_logits = torch.cat([text_to_full, own_absent], dim=1)
        t2v_loss = functional.cross_entropy(t2v_logits, targets)

        v2t_logits = full_view @ text_view.transpose(0, 1) / temperature
        v2t_loss = functional.cross_entropy(v2t_logits, targets)
        total = (v2v_loss + t2v_loss + v2t_loss) / 3.0
        return total, {"v2v": v2v_loss, "t2v": t2v_loss, "v2t": v2t_loss}

    def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs):
        full_batch = inputs["full"]
        absent_batch = inputs["absent"]
        text_batch = inputs["text"]

        full_outputs = model(**self.model_inputs(full_batch), output_hidden_states=True, return_dict=True)
        full_dropout_outputs = model(
            **self.without_labels(full_batch), output_hidden_states=True, return_dict=True, use_cache=False
        )
        absent_outputs = model(
            **self.without_labels(absent_batch), output_hidden_states=True, return_dict=True, use_cache=False
        )
        text_outputs = model(
            **self.without_labels(text_batch), output_hidden_states=True, return_dict=True, use_cache=False
        )

        head = model.videoperceiver_contrastive_head
        full_view = head(
            self.eos_representation(full_outputs, full_batch, full_batch["representation_indices"])
        )
        full_dropout_view = head(
            self.eos_representation(
                full_dropout_outputs, full_batch, full_batch["representation_indices"]
            ),
            perturb=True,
        )
        absent_view = head(
            self.eos_representation(absent_outputs, absent_batch, absent_batch["representation_indices"])
        )
        text_view = head(self.eos_representation(text_outputs, text_batch))
        contrastive_loss, components = self.contrastive_loss(
            full_view, full_dropout_view, absent_view, text_view
        )
        loss = full_outputs.loss + self.contrastive_weight * contrastive_loss

        if self.state.global_step % max(1, self.args.logging_steps) == 0:
            self.log(
                {
                    "sft_loss": float(full_outputs.loss.detach()),
                    "contrastive_loss": float(contrastive_loss.detach()),
                    "v2v_loss": float(components["v2v"].detach()),
                    "t2v_loss": float(components["t2v"].detach()),
                    "v2t_loss": float(components["v2t"].detach()),
                }
            )
        return (loss, full_outputs) if return_outputs else loss

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        decay_parameters = []
        no_decay_parameters = []
        head_decay_parameters = []
        head_no_decay_parameters = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            is_head = name.startswith("videoperceiver_contrastive_head.")
            use_decay = not (name.endswith(".bias") or "norm" in name.casefold())
            if is_head and use_decay:
                head_decay_parameters.append(parameter)
            elif is_head:
                head_no_decay_parameters.append(parameter)
            elif use_decay:
                decay_parameters.append(parameter)
            else:
                no_decay_parameters.append(parameter)
        groups = [
            {"params": decay_parameters, "lr": self.args.learning_rate, "weight_decay": self.args.weight_decay},
            {"params": no_decay_parameters, "lr": self.args.learning_rate, "weight_decay": 0.0},
            {
                "params": head_decay_parameters,
                "lr": self.contrastive_learning_rate,
                "weight_decay": self.args.weight_decay,
            },
            {"params": head_no_decay_parameters, "lr": self.contrastive_learning_rate, "weight_decay": 0.0},
        ]
        groups = [group for group in groups if group["params"]]
        self.optimizer = torch.optim.AdamW(
            groups,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        return self.optimizer


def main() -> None:
    cli_args = parse_args()
    config = yaml.safe_load(Path(cli_args.config).read_text(encoding="utf-8"))
    llama_config = dict(config["llamafactory"])
    vp_config = dict(config["videoperceiver"])

    model_args, data_args, training_args, finetuning_args, generating_args = get_train_args(llama_config)
    if data_args.packing or data_args.neat_packing:
        raise ValueError("Packing must be disabled because VideoPerceiver extracts per-example EOS representations.")

    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    processor = tokenizer_module["processor"]
    if processor is None:
        raise ValueError("Qwen2.5-VL requires a multimodal processor.")
    template = get_template_and_fix_tokenizer(tokenizer, data_args)

    manifest_path = os.path.expandvars(vp_config["manifest_path"])
    fingerprint = cache_fingerprint(
        manifest_path, model_args.model_name_or_path, data_args.template, data_args.cutoff_len
    )
    cache_path = Path(os.path.expandvars(vp_config["cache_dir"])) / fingerprint
    with training_args.main_process_first(desc="building VideoPerceiver SFT cache"):
        if cli_args.rebuild_cache and training_args.should_save and cache_path.exists():
            import shutil

            shutil.rmtree(cache_path)
        if not cache_path.exists():
            build_encoded_cache(
                read_jsonl(manifest_path), cache_path, tokenizer, processor, template, data_args.cutoff_len
            )
    train_dataset = load_from_disk(str(cache_path))

    model = load_model(tokenizer, model_args, finetuning_args, is_trainable=True)
    projection_size = int(vp_config.get("projection_size", 1024))
    contrastive_learning_rate = float(vp_config.get("contrastive_learning_rate", 1e-4))
    shared_gradient_scale = contrastive_learning_rate / float(training_args.learning_rate)
    model.videoperceiver_contrastive_head = ContrastiveHead(
        hidden_size_from_config(model.config),
        projection_size,
        shared_gradient_scale,
        float(vp_config.get("contrastive_dropout", 0.1)),
    )

    video_collator = SFTDataCollatorWith4DAttentionMask(
        template=template,
        model=model,
        processor=processor,
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        label_pad_token_id=IGNORE_INDEX,
        block_diag_attn=model_args.block_diag_attn,
        neat_packing=False,
        attn_implementation=getattr(model.config, "_attn_implementation", None),
        compute_dtype=model_args.compute_dtype,
    )
    collator = VideoPerceiverCollator(video_collator, tokenizer)
    trainer = VideoPerceiverTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        data_collator=collator,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        processor=processor,
        model_args=model_args,
        gen_kwargs=generating_args.to_dict(obey_generation_config=True),
        contrastive_layer=int(vp_config.get("contrastive_layer", 16)),
        contrastive_weight=float(vp_config.get("contrastive_weight", 0.1)),
        contrastive_temperature=float(vp_config.get("contrastive_temperature", 0.07)),
        contrastive_learning_rate=contrastive_learning_rate,
    )

    train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    contrastive_head = model.videoperceiver_contrastive_head
    contrastive_head_state = None
    if training_args.deepspeed is not None:
        import deepspeed

        with deepspeed.zero.GatheredParameters(list(contrastive_head.parameters()), modifier_rank=0):
            if training_args.should_save:
                contrastive_head_state = {
                    key: value.detach().cpu().clone() for key, value in contrastive_head.state_dict().items()
                }
    elif training_args.should_save:
        contrastive_head_state = {
            key: value.detach().cpu().clone() for key, value in contrastive_head.state_dict().items()
        }
    delattr(model, "videoperceiver_contrastive_head")
    trainer.save_model(training_args.output_dir)
    if training_args.should_save:
        torch.save(contrastive_head_state, Path(training_args.output_dir) / "contrastive_head.pt")
        tokenizer.save_pretrained(training_args.output_dir)
        processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
