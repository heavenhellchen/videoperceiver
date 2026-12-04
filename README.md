# VideoPerceiver

Code accompanying *VideoPerceiver: Enhancing Fine-Grained Temporal Perception in Video Multimodal Large Language Models* (AAAI 2027) by Fufangchen Zhao, Jian Gao, and Danfeng Yan. [Paper](https://arxiv.org/abs/2511.18823) · [中文复现指南](code/README.md)

VideoPerceiver trains a video-language model to recognize brief actions by comparing a complete video with a version in which key frames have been replaced. Supervised fine-tuning uses an intermediate-layer contrastive loss. A subsequent GRPO stage compares answers generated from the two videos.

## Running the code

The launch scripts expect this checkout at `<workspace>/AAAI2027/VideoPerceiver`, with the external framework checkouts at `<workspace>/LlamaFactory` and `<workspace>/ms-swift`. Use this directory layout when cloning, or adapt the paths in the configuration files. The [setup guide](code/README.md) lists the supported framework revisions and the dependencies for each environment.

1. Prepare videos and JSONL annotations following the [example manifest](code/examples/raw_data.example.jsonl). Replace the example paths with local video paths before running [data preparation](code/tools/prepare_data.py).
2. Use the [manifest validator](code/tools/validate_manifests.py) to check the resulting SFT and RL training files.
3. From the repository root, run `bash code/SFT/scripts/train_7b.sh` in the SFT environment.
4. Switch to the RL environment and run `bash code/RL/scripts/train_7b.sh` using the SFT checkpoint. Each stage also includes a `train_3b.sh` launcher.

The release contains the training and preprocessing implementation and example annotations. Source videos, the full 80K training manifest, and trained checkpoints are separate from this package.
