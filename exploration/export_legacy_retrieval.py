"""Export the original pipeline's literature-only retrieval for the pilot."""

import argparse
import json
from pathlib import Path

from src.config_loader import ROOT, load_config
from src.knowledge import build_retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "config.yaml")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    output = cfg["output_symbol"]
    destination = args.destination or (
        ROOT / "domain_adaptation" / "artifacts" / "legacy_retrieval" / f"{output}.json"
    )
    context = build_retriever(cfg)()
    if not context.strip():
        raise RuntimeError("Legacy retrieval returned no context")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({
        "output": output,
        "input_symbols": cfg["input_symbols"],
        "context": context,
    }, indent=2), encoding="utf-8")
    print(f"Exported literature-only context for {output}")


if __name__ == "__main__":
    main()
