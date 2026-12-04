from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate VideoPerceiver SFT/RL JSONL manifests.")
    parser.add_argument("--sft", required=True)
    parser.add_argument("--rl", required=True)
    parser.add_argument("--check-files", action="store_true")
    return parser.parse_args()


def load(path: str) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    args = parse_args()
    sft_rows = load(args.sft)
    rl_rows = load(args.rl)
    if len(sft_rows) != len(rl_rows):
        raise ValueError(f"SFT/RL row counts differ: {len(sft_rows)} vs {len(rl_rows)}.")
    for index, (sft_row, rl_row) in enumerate(zip(sft_rows, rl_rows)):
        for key in ["full_video", "absent_video", "prompt", "answer", "keywords"]:
            if not sft_row.get(key):
                raise ValueError(f"SFT row {index} has an empty {key} field.")
        solution = json.loads(rl_row["solution"])
        if solution["full_video"] != sft_row["full_video"] or solution["absent_video"] != sft_row["absent_video"]:
            raise ValueError(f"SFT/RL video pair mismatch at row {index}.")
        if args.check_files:
            for key in ["full_video", "absent_video"]:
                if not Path(sft_row[key]).is_file():
                    raise FileNotFoundError(sft_row[key])
    print(f"Validated {len(sft_rows)} paired examples.")


if __name__ == "__main__":
    main()
