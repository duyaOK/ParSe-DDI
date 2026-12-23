"""Evaluate the validation-selected checkpoint on the frozen test split."""
import argparse
import json

from parse_ddi.data import build_dataset
from parse_ddi.training.checkpoints import load_checkpoint
from parse_ddi.training.runner import build_model, load_config, test_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["ryu_ddi", "drugbank2025", "twosides"])
    parser.add_argument("--setting", required=True, choices=["S0", "S1", "S2"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root")
    args = parser.parse_args()
    model = build_model(load_config(args.dataset)).to(args.device)
    checkpoint = load_checkpoint(model, args.checkpoint, args.device)
    metadata = checkpoint.get("metadata", {})
    for key in ("dataset", "setting"):
        if key in metadata and metadata[key] != getattr(args, key):
            parser.error(f"Checkpoint {key} mismatch")
    parts, _ = build_dataset(args.dataset, args.setting, args.data_root, partitions=("test",))
    print(json.dumps(test_scores(model, parts["test"], args.device), indent=2))


if __name__ == "__main__":
    main()
