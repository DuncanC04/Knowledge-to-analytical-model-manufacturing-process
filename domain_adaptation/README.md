# Domain adaptation

This standalone uv project studies continuous target-domain acquisition using the FLIPMM RBF oracle. The current offline milestone covers the experimental design and GP baseline.

From this directory:

```powershell
uv sync --locked
uv run domain-adaptation list-domains
uv run domain-adaptation validate-oracle
uv run domain-adaptation gp-smoke --config configs/gp_smoke.yaml
uv run pytest
```

The smoke run writes its resolved configuration, metrics, and acquisition history to the ignored `results/gp_smoke.json`. The workbook belongs in `data/original/FLIPMM.xlsx`. Change the YAML mappings for another workbook with the same tabular layout. All paths that contain private inputs, generated artifacts, or credentials are ignored. Local file access follows the workspace's Windows access controls.

The oracle rebuilds the existing thin-plate spline fit from the full workbook with the original standard scaling, smoothing, and polynomial degree. The modeling code receives normalized observations. Evaluation uses its own scrambled Sobol streams and excludes exact matches to observed inputs when computing metrics. The configured box spans the observed minimum and maximum of each input. A documented constraint for feasible combinations has yet to be established.

The analytical studies, live LLM integration, full study manifests, checkpointing, and publication analysis remain pending. Luna with reasoning disabled is recorded as the intended initial model. The current entry points run offline.
