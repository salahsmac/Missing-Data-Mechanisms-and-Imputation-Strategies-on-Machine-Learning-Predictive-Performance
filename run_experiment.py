from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from analysis import analyze, analyze_ablations
from ablations import run_ablations
from experiment import run_main


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the controlled missing-data experiment.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pilot", action="store_true", help="Run a small representative pilot.")
    modes.add_argument("--full", action="store_true", help="Run the complete V2 main grid.")
    modes.add_argument("--ablations-only", action="store_true", help="Run the targeted V2 ablations only.")
    parser.add_argument("--dataset", action="append", help="Limit to an exact dataset name; may repeat.")
    parser.add_argument("--limit-blocks", type=int, help="Stop after N dataset/fold/mechanism/rate blocks.")
    parser.add_argument("--run-tag", help="Name a separate output run, useful for a fresh pilot; letters, numbers, and underscores only.")
    parser.add_argument("--no-analysis", action="store_true", help="Skip summaries and figures after execution.")
    args = parser.parse_args()
    config = json.loads((PROJECT_DIR / "config.json").read_text(encoding="utf-8"))
    root = PROJECT_DIR.parent
    if args.ablations_only:
        if args.run_tag:
            parser.error("--run-tag cannot be used with --ablations-only")
        output_dir = run_ablations(root, config, pilot=False)
        analyze_ablations(output_dir)
        print(f"Ablation outputs saved under: {output_dir}")
        return
    if args.run_tag and not args.pilot:
        parser.error("--run-tag is only supported with --pilot")
    if args.run_tag and not args.run_tag.replace("_", "").isalnum():
        parser.error("--run-tag may contain only letters, numbers, and underscores")
    run_mode = args.run_tag or ("pilot" if args.pilot else "full")
    output_dir = run_main(root, config, pilot=args.pilot, selected_datasets=args.dataset,
                          limit_blocks=args.limit_blocks, run_tag=args.run_tag)
    if not args.no_analysis:
        analyze(output_dir, run_mode)
    if args.full:
        ablation_dir = run_ablations(root, config, pilot=False)
        analyze_ablations(ablation_dir)
    print(f"Outputs saved under: {output_dir}")


if __name__ == "__main__":
    main()
