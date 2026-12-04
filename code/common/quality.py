from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from functools import lru_cache
from typing import Any, Sequence


def parse_solution(solution: Any) -> dict[str, Any]:
    if isinstance(solution, dict):
        return solution
    if solution is None:
        return {}
    try:
        parsed = json.loads(str(solution))
    except json.JSONDecodeError:
        return {"answer": str(solution), "answer_type": "open"}
    return parsed if isinstance(parsed, dict) else {"answer": str(parsed), "answer_type": "open"}


def normalize_answer(text: str) -> str:
    text = str(text).casefold().strip()
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
    text = re.sub(r"[^\w\s.-]", " ", text)
    return " ".join(text.split()).rstrip(".-")


def exact_match(candidate: str, reference: str) -> float:
    return float(normalize_answer(candidate) == normalize_answer(reference))


def token_f1(candidate: str, reference: str) -> float:
    candidate_tokens = normalize_answer(candidate).split()
    reference_tokens = normalize_answer(reference).split()
    if not candidate_tokens or not reference_tokens:
        return float(candidate_tokens == reference_tokens)
    overlap = sum((Counter(candidate_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(reference_tokens)
    return 2.0 * precision * recall / (precision + recall)


class QualityComparator:
    def __init__(self, model_name_or_path: str | None = None, device: str | None = None) -> None:
        self.model_name_or_path = model_name_or_path or os.getenv(
            "VP_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        )
        self.device = device or os.getenv("VP_NLI_DEVICE", "cpu")
        self._tokenizer = None
        self._model = None
        self._entailment_index = None

    def _load(self) -> None:
        if self._model is not None or self.model_name_or_path.casefold() in {"none", "disabled", "fallback"}:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            self.model_name_or_path = "fallback"
            return

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name_or_path)
        self._model.to(self.device).eval()
        id2label = {int(index): str(label).casefold() for index, label in self._model.config.id2label.items()}
        entailment = [index for index, label in id2label.items() if "entail" in label]
        self._entailment_index = entailment[0] if entailment else max(id2label)

    def score_batch(
        self, candidates: Sequence[str], references: Sequence[str], answer_types: Sequence[str]
    ) -> list[float]:
        if not (len(candidates) == len(references) == len(answer_types)):
            raise ValueError("Candidate, reference, and answer-type batches must have equal length.")

        scores = [math.nan] * len(candidates)
        open_indices = []
        for index, answer_type in enumerate(answer_types):
            if str(answer_type).casefold() in {"closed", "exact", "multiple_choice", "count", "boolean"}:
                scores[index] = exact_match(candidates[index], references[index])
            else:
                open_indices.append(index)

        if not open_indices:
            return scores

        self._load()
        if self._model is None:
            for index in open_indices:
                scores[index] = token_f1(candidates[index], references[index])
            return scores

        import torch

        premises = [references[index] for index in open_indices]
        hypotheses = [candidates[index] for index in open_indices]
        encoded = self._tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=int(os.getenv("VP_NLI_MAX_LENGTH", "512")),
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            probabilities = self._model(**encoded).logits.float().softmax(dim=-1)
        entailment = probabilities[:, self._entailment_index].cpu().tolist()
        for index, probability in zip(open_indices, entailment):
            scores[index] = float(probability)
        return scores


@lru_cache(maxsize=1)
def get_quality_comparator() -> QualityComparator:
    return QualityComparator()


def surface_quality(text: str) -> float:
    normalized = " ".join(str(text).split())
    if not normalized:
        return 0.0
    words = normalized.split()
    length_score = min(len(words) / 12.0, 1.0)
    punctuation_score = float(normalized[-1] in ".!?。！？")
    unique_ratio = len(set(word.casefold() for word in words)) / len(words)
    repetition_score = min(unique_ratio / 0.6, 1.0)
    meta_penalty = float(bool(re.search(r"\b(as an ai|cannot view|unable to see)\b", normalized, re.I)))
    return max(0.0, 0.4 * length_score + 0.2 * punctuation_score + 0.4 * repetition_score - meta_penalty)
