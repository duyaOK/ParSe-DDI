"""Train the formal ParSe-DDI model."""
import argparse
from parse_ddi.training.runner import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["ryu_ddi", "drugbank2025", "twosides"])
    parser.add_argument("--setting", required=True, choices=["S0", "S1", "S2"])
    parser.add_argument("--seed", required=True, type=int, choices=[33, 42, 49])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = train(args.dataset, args.setting, args.seed, args.device,
                   args.output or f"outputs/{args.dataset}/{args.setting}/{args.seed}",
                   data_root=args.data_root)
    print(result["test"])


if __name__ == "__main__":
    main()
