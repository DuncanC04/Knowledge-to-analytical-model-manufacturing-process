"""Offline entry point for inspecting and validating the research inputs."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .domains import scenarios
from .oracle import Oracle
from .smoke import run_gp_smoke


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["list-domains", "validate-oracle", "gp-smoke"])
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    data = config["data"]
    partitions = list(scenarios(data["inputs"], config["domains"]))
    if args.command == "list-domains":
        print(json.dumps([
            {"id": scenario.identifier, "target_volume": scenario.target_volume}
            for scenario in partitions
        ], indent=2))
        return
    workbook = args.config.resolve().parent.parent / data["workbook"]
    oracle = Oracle(workbook, data["inputs"], data["outputs"], config["oracle"])
    if args.command == "gp-smoke":
        scenario_id = config["smoke"]["scenario"]
        scenario = next(item for item in partitions if item.identifier == scenario_id)
        result = run_gp_smoke(config, oracle, scenario)
        destination = args.config.resolve().parent.parent / "results" / "gp_smoke.json"
        destination.parent.mkdir(exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(destination)
        print(json.dumps({"iterations": len(result["metrics"]),
                          "oracle_queries": result["oracle_queries"]}))
        return
    print(json.dumps({"inputs": len(oracle.bounds.low), "outputs": list(oracle.outputs),
                      "scenarios": len(partitions)}))
