from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.video_processing import (
    Blip2FrameScorer,
    build_video_pair,
    decode_video,
    heuristic_keywords,
    local_maxima,
    normalize_keywords,
)


KEYWORD_SYSTEM_PROMPT = (
    "Extract only fine-grained action and transient-event keywords from the caption. "
    "Return a JSON array of short phrases. Focus on motion, state changes, counts, order, and brief events."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare paired VideoPerceiver SFT and GRPO manifests.")
    parser.add_argument("--input", required=True, help="Raw JSONL metadata.")
    parser.add_argument("--output-dir", required=True, help="Directory for videos and generated manifests.")
    parser.add_argument(
        "--keyword-backend",
        choices=["provided", "heuristic", "openai-compatible"],
        default="provided",
    )
    parser.add_argument("--keyword-model", default=os.getenv("VP_KEYWORD_MODEL", "gpt-4o"))
    parser.add_argument(
        "--keyword-api-base", default=os.getenv("VP_KEYWORD_API_BASE", "https://api.openai.com/v1")
    )
    parser.add_argument("--keyword-api-key", default=os.getenv("VP_KEYWORD_API_KEY"))
    parser.add_argument("--blip2-model", default="Salesforce/blip2-itm-vit-g-coco")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--frame-batch-size", type=int, default=8)
    parser.add_argument("--minimum-prominence", type=float, default=0.0)
    parser.add_argument("--max-keyframes", type=int, default=32)
    parser.add_argument("--transient-max-key-ratio", type=float, default=0.05)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "video" not in row and "source_video" not in row:
                raise ValueError(f"{path}:{line_number} must contain video or source_video.")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def openai_compatible_keywords(caption: str, args: argparse.Namespace) -> list[str]:
    if not args.keyword_api_key:
        raise ValueError("--keyword-api-key or VP_KEYWORD_API_KEY is required for openai-compatible extraction.")
    payload = {
        "model": args.keyword_model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": KEYWORD_SYSTEM_PROMPT},
            {"role": "user", "content": caption},
        ],
    }
    request = urllib.request.Request(
        f"{args.keyword_api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {args.keyword_api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        content = json.loads(response.read().decode("utf-8"))["choices"][0]["message"]["content"]
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        keywords = json.loads(content)
    except json.JSONDecodeError:
        keywords = content
    return normalize_keywords(keywords)


def get_keywords(row: dict[str, Any], args: argparse.Namespace) -> list[str]:
    provided = normalize_keywords(row.get("keywords", []))
    if provided:
        return provided
    caption = str(row.get("caption") or row.get("answer") or "")
    if not caption:
        raise ValueError("Each sample needs keywords or a caption/answer from which to extract them.")
    if args.keyword_backend == "provided":
        raise ValueError("keyword-backend=provided requires a non-empty keywords field.")
    if args.keyword_backend == "openai-compatible":
        return openai_compatible_keywords(caption, args)
    return heuristic_keywords(caption)


def get_annotations(row: dict[str, Any]) -> list[dict[str, str]]:
    annotations = row.get("annotations") or row.get("qa_pairs")
    if annotations:
        normalized = []
        for annotation in annotations:
            normalized.append(
                {
                    "prompt": str(annotation.get("prompt") or annotation.get("question")),
                    "answer": str(annotation.get("answer") or annotation.get("response")),
                    "answer_type": str(annotation.get("answer_type", "open")),
                }
            )
        return normalized

    prompt = row.get("prompt") or row.get("question")
    answer = row.get("answer") or row.get("response") or row.get("caption")
    if answer is None:
        raise ValueError("Each sample needs answer/response/caption or annotations/qa_pairs.")
    return [
        {
            "prompt": str(prompt or "Describe the fine-grained actions and transient events in this video."),
            "answer": str(answer),
            "answer_type": str(row.get("answer_type", "open")),
        }
    ]


def select_key_frames(
    row: dict[str, Any], scorer: Blip2FrameScorer | None, keywords: list[str], args: argparse.Namespace
) -> tuple[list[int], list[float] | None]:
    if row.get("key_frame_indices") is not None:
        return sorted({int(index) for index in row["key_frame_indices"]}), None
    if scorer is None:
        raise RuntimeError("BLIP-2 scorer was not initialized.")
    decoded = decode_video(row.get("video") or row["source_video"])
    scores = scorer.score(decoded.frames, keywords)
    key_indices = local_maxima(scores, minimum_prominence=args.minimum_prominence)
    if args.max_keyframes > 0 and len(key_indices) > args.max_keyframes:
        key_indices = sorted(sorted(key_indices, key=scores.__getitem__, reverse=True)[: args.max_keyframes])
    return key_indices, scores


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    output_dir = Path(args.output_dir)
    full_dir = output_dir / "videos" / "full"
    absent_dir = output_dir / "videos" / "absent"

    needs_scorer = any(row.get("key_frame_indices") is None for row in rows)
    scorer = None
    if needs_scorer:
        scorer = Blip2FrameScorer(
            args.blip2_model,
            device=args.device,
            dtype=args.dtype,
            batch_size=args.frame_batch_size,
        )

    sft_rows = []
    rl_rows = []
    metadata_rows = []
    for row_index, row in enumerate(rows):
        sample_id = str(row.get("id", f"sample_{row_index:06d}"))
        source_video = str(row.get("video") or row["source_video"])
        keywords = get_keywords(row, args)
        key_indices, scores = select_key_frames(row, scorer, keywords, args)
        full_output = full_dir / f"{sample_id}.mp4"
        absent_output = absent_dir / f"{sample_id}.mp4"
        transient = bool(row.get("transient", row.get("source", "").casefold() in {"mm-au", "mm_au"}))

        if args.skip_existing and full_output.exists() and absent_output.exists():
            pair_stats = {"key_frame_indices": key_indices}
        else:
            pair_stats = build_video_pair(
                source_video,
                full_output,
                absent_output,
                key_indices,
                max_key_ratio=args.transient_max_key_ratio if transient else None,
            )

        annotations = get_annotations(row)
        for annotation_index, annotation in enumerate(annotations):
            annotation_id = f"{sample_id}_{annotation_index:02d}"
            common = {
                "id": annotation_id,
                "full_video": str(full_output.resolve()),
                "absent_video": str(absent_output.resolve()),
                "prompt": annotation["prompt"],
                "answer": annotation["answer"],
                "answer_type": annotation["answer_type"],
                "caption": str(row.get("caption") or annotation["answer"]),
                "keywords": keywords,
                "source": str(row.get("source", "unknown")),
            }
            sft_rows.append(common)
            solution = {
                "answer": annotation["answer"],
                "answer_type": annotation["answer_type"],
                "full_video": common["full_video"],
                "absent_video": common["absent_video"],
                "keywords": keywords,
            }
            rl_rows.append(
                {
                    "messages": [
                        {"role": "user", "content": f"<video>\n{annotation['prompt']}"},
                        {"role": "assistant", "content": annotation["answer"]},
                    ],
                    "videos": [common["full_video"]],
                    "solution": json.dumps(solution, ensure_ascii=False),
                }
            )

        metadata_rows.append(
            {
                "id": sample_id,
                "source_video": source_video,
                "full_video": str(full_output.resolve()),
                "absent_video": str(absent_output.resolve()),
                "keywords": keywords,
                "key_frame_indices": pair_stats.get("key_frame_indices", key_indices),
                "scores": scores,
                "transient": transient,
                "key_frame_ratio": pair_stats.get("key_frame_ratio"),
            }
        )

    write_jsonl(output_dir / "sft_train.jsonl", sft_rows)
    write_jsonl(output_dir / "rl_train.jsonl", rl_rows)
    write_jsonl(output_dir / "preprocess_metadata.jsonl", metadata_rows)
    print(f"Prepared {len(rows)} videos, {len(sft_rows)} SFT rows, and {len(rl_rows)} RL rows in {output_dir}.")


if __name__ == "__main__":
    main()
