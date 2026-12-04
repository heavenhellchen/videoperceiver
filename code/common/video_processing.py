from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass
class DecodedVideo:
    frames: list[Any]
    fps: float


def decode_video(video_path: str | Path) -> DecodedVideo:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required for video preprocessing. Install `av` first.") from exc

    container = av.open(str(video_path), "r")
    stream = next(stream for stream in container.streams if stream.type == "video")
    fps = float(stream.average_rate) if stream.average_rate is not None else 25.0
    frames = [frame.to_image().convert("RGB") for frame in container.decode(stream)]
    container.close()
    if not frames:
        raise ValueError(f"No decodable frames found in {video_path}.")
    return DecodedVideo(frames=frames, fps=fps)


def encode_video(frames: Sequence[Any], output_path: str | Path, fps: float) -> None:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required for video preprocessing. Install `av` first.") from exc

    if not frames:
        raise ValueError("Cannot encode an empty frame sequence.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(output_path), "w")
    try:
        try:
            stream = container.add_stream("libx264", rate=max(1, round(fps)))
        except Exception:
            stream = container.add_stream("mpeg4", rate=max(1, round(fps)))
        stream.width = frames[0].width
        stream.height = frames[0].height
        stream.pix_fmt = "yuv420p"
        for image in frames:
            frame = av.VideoFrame.from_image(image.convert("RGB"))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def normalize_keywords(value: str | Iterable[str]) -> list[str]:
    if isinstance(value, str):
        candidates = re.split(r"[,;|\n]", value)
    else:
        candidates = list(value)
    keywords = []
    seen = set()
    for candidate in candidates:
        keyword = " ".join(str(candidate).strip().split())
        normalized = keyword.casefold()
        if keyword and normalized not in seen:
            keywords.append(keyword)
            seen.add(normalized)
    return keywords


def heuristic_keywords(caption: str, max_keywords: int = 8) -> list[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "before",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "then",
        "this",
        "to",
        "with",
    }
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]+", caption)
    candidates = []
    for token in tokens:
        normalized = token.casefold()
        if normalized not in stopwords and len(normalized) > 2:
            candidates.append(normalized)
    bigrams = [f"{left} {right}" for left, right in zip(candidates, candidates[1:])]
    ranked = bigrams + candidates
    return normalize_keywords(ranked)[:max_keywords]


def local_maxima(scores: Sequence[float], minimum_prominence: float = 0.0) -> list[int]:
    if not scores:
        return []
    if len(scores) == 1:
        return [0]

    maxima = []
    if scores[0] > scores[1] and scores[0] - scores[1] >= minimum_prominence:
        maxima.append(0)
    for index in range(1, len(scores) - 1):
        neighbor = max(scores[index - 1], scores[index + 1])
        if scores[index] > scores[index - 1] and scores[index] > scores[index + 1]:
            if scores[index] - neighbor >= minimum_prominence:
                maxima.append(index)
    if scores[-1] > scores[-2] and scores[-1] - scores[-2] >= minimum_prominence:
        maxima.append(len(scores) - 1)
    return maxima or [max(range(len(scores)), key=scores.__getitem__)]


def replace_key_frames(frames: Sequence[Any], key_frame_indices: Iterable[int]) -> list[Any]:
    key_indices = {int(index) for index in key_frame_indices}
    degraded = list(frames)
    for index in sorted(key_indices):
        if index < 0 or index >= len(degraded):
            raise IndexError(f"Key-frame index {index} is outside [0, {len(degraded) - 1}].")
        if index > 0:
            degraded[index] = frames[index - 1]
    return degraded


def densify_non_key_frames(
    frames: Sequence[Any], key_frame_indices: Iterable[int], max_key_ratio: float
) -> tuple[list[Any], list[int]]:
    if not 0.0 < max_key_ratio <= 1.0:
        raise ValueError("max_key_ratio must lie in (0, 1].")

    key_indices = {int(index) for index in key_frame_indices}
    if not key_indices or len(key_indices) / len(frames) <= max_key_ratio:
        return list(frames), sorted(key_indices)

    non_key_indices = [index for index in range(len(frames)) if index not in key_indices]
    if not non_key_indices:
        return list(frames), sorted(key_indices)

    target_length = math.ceil(len(key_indices) / max_key_ratio)
    repeats_needed = max(0, target_length - len(frames))
    repeat_counts = [1] * len(frames)
    for offset in range(repeats_needed):
        repeat_counts[non_key_indices[offset % len(non_key_indices)]] += 1

    densified = []
    remapped_key_indices = []
    for index, (frame, repeat_count) in enumerate(zip(frames, repeat_counts)):
        if index in key_indices:
            remapped_key_indices.append(len(densified))
        densified.extend([frame] * repeat_count)
    return densified, remapped_key_indices


def _pool_feature(output: Any):
    import torch

    if torch.is_tensor(output):
        tensor = output
    elif getattr(output, "image_embeds", None) is not None:
        tensor = output.image_embeds
    elif getattr(output, "text_embeds", None) is not None:
        tensor = output.text_embeds
    elif getattr(output, "pooler_output", None) is not None:
        tensor = output.pooler_output
    elif getattr(output, "last_hidden_state", None) is not None:
        tensor = output.last_hidden_state
    elif isinstance(output, (tuple, list)) and output:
        tensor = output[0]
    else:
        raise TypeError(f"Cannot extract a feature tensor from {type(output)!r}.")

    if tensor.ndim == 3:
        tensor = tensor.mean(dim=1)
    return tensor


class Blip2FrameScorer:
    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        batch_size: int = 8,
    ) -> None:
        try:
            import torch
            from transformers import AutoProcessor
            try:
                from transformers import Blip2ForImageTextRetrieval as RetrievalModel
            except ImportError:
                from transformers import AutoModel as RetrievalModel
        except ImportError as exc:
            raise RuntimeError("BLIP-2 scoring requires torch and transformers.") from exc

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name_or_path)
        torch_dtype = getattr(torch, dtype) if device != "cpu" else torch.float32
        self.model = RetrievalModel.from_pretrained(model_name_or_path, torch_dtype=torch_dtype)
        self.model.to(device).eval()
        self.device = device
        self.batch_size = batch_size

    def _encode_text(self, text: str):
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            if hasattr(self.model, "get_text_features"):
                output = self.model.get_text_features(**inputs)
            else:
                output = self.model.qformer(
                    input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask")
                )
        return _pool_feature(output).float()

    def _encode_images(self, images: Sequence[Any]):
        inputs = self.processor(images=list(images), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            if hasattr(self.model, "get_image_features"):
                output = self.model.get_image_features(**inputs)
            else:
                output = self.model.vision_model(pixel_values=inputs["pixel_values"])
        return _pool_feature(output).float()

    def score(self, frames: Sequence[Any], keywords: Sequence[str]) -> list[float]:
        import torch.nn.functional as functional

        if not keywords:
            raise ValueError("At least one keyword is required for BLIP-2 scoring.")
        keyword_text = "; ".join(keywords)
        text_feature = None
        scores = []
        for start in range(0, len(frames), self.batch_size):
            batch = frames[start : start + self.batch_size]
            joint_inputs = self.processor(
                images=list(batch), text=[keyword_text] * len(batch), return_tensors="pt", padding=True
            )
            joint_inputs = {key: value.to(self.device) for key, value in joint_inputs.items()}
            joint_output = None
            with self.torch.inference_mode():
                try:
                    joint_output = self.model(**joint_inputs, use_image_text_matching_head=False, return_dict=True)
                except (TypeError, ValueError):
                    try:
                        joint_output = self.model(**joint_inputs, return_dict=True)
                    except (TypeError, ValueError):
                        joint_output = None

            batch_scores = None
            if joint_output is not None:
                logits = getattr(joint_output, "logits_per_image", None)
                if logits is None:
                    logits = getattr(joint_output, "itm_score", None)
                if logits is None:
                    logits = getattr(joint_output, "logits", None)
                if logits is not None:
                    logits = logits.float()
                    if logits.ndim == 2 and logits.shape[0] == logits.shape[1]:
                        batch_scores = logits.diagonal()
                    elif logits.ndim == 2 and logits.shape[-1] == 2:
                        batch_scores = logits.softmax(dim=-1)[:, 1]
                    else:
                        batch_scores = logits.reshape(logits.shape[0], -1).mean(dim=-1)

            if batch_scores is None:
                if text_feature is None:
                    text_feature = functional.normalize(self._encode_text(keyword_text), dim=-1)
                image_features = functional.normalize(self._encode_images(batch), dim=-1)
                if image_features.shape[-1] != text_feature.shape[-1]:
                    raise RuntimeError(
                        "The selected BLIP-2 retrieval checkpoint exposes incompatible image/text dimensions."
                    )
                batch_scores = (image_features @ text_feature.transpose(0, 1)).squeeze(-1)
            scores.extend(batch_scores.cpu().tolist())
        return [float(score) for score in scores]


def build_video_pair(
    source_video: str | Path,
    full_output: str | Path,
    absent_output: str | Path,
    key_frame_indices: Sequence[int],
    max_key_ratio: float | None = None,
) -> dict[str, Any]:
    decoded = decode_video(source_video)
    frames = decoded.frames
    key_indices = sorted({int(index) for index in key_frame_indices})
    if max_key_ratio is not None:
        frames, key_indices = densify_non_key_frames(frames, key_indices, max_key_ratio)
    degraded = replace_key_frames(frames, key_indices)
    encode_video(frames, full_output, decoded.fps)
    encode_video(degraded, absent_output, decoded.fps)
    return {
        "num_frames": len(frames),
        "fps": decoded.fps,
        "key_frame_indices": key_indices,
        "key_frame_ratio": len(key_indices) / len(frames),
    }
