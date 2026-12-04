# Domain adaptation

This standalone uv project studies continuous target-domain acquisition using the FLIPMM RBF oracle. The current offline milestone covers the experimental design, GP baseline, and an analytical pipeline with mocked generation.

From this directory:

```powershell
uv sync --locked
uv run domain-adaptation list-domains
uv run domain-adaptation validate-oracle
uv run domain-adaptation gp-smoke --config configs/gp_smoke.yaml
uv run domain-adaptation analytical-smoke --config configs/analytical_smoke.yaml
uv run domain-adaptation analytical-smoke --config configs/refinement_smoke.yaml
uv run domain-adaptation mrr-pilot --config configs/mrr_pilot.yaml
uv run pytest
```

Each smoke run writes its resolved configuration, metrics, and acquisition history to the ignored `results/<config-name>.json`. The analytical runs also record active equations and fit rejections. The workbook belongs in `data/original/FLIPMM.xlsx`. Analytical runs retrieve from the processed literature JSON files in `data/processed_literature`. Change the YAML mappings for another workbook with the same tabular layout. All paths that contain private inputs, generated artifacts, or credentials are ignored. Local file access follows the workspace's Windows access controls.

The oracle rebuilds the existing thin-plate spline fit from the full workbook with the original standard scaling, smoothing, and polynomial degree. The modeling code receives normalized observations. Evaluation uses its own scrambled Sobol streams and excludes exact matches to observed inputs when computing metrics. The configured box spans the observed minimum and maximum of each input. A documented constraint for feasible combinations has yet to be established.

The analytical path fits physical-unit expressions with bounded multistart least squares. Every observed point contributes equally. Greedy ensemble selection checks canonical tree structure and predictions on unlabeled probes. Canonicalization handles reordered and regrouped sums and products. Probe validation is numerical. General symbolic equivalence and continuous-domain singularity checks remain pending.

The mock provider offers fixed equation batches. The library request receives literature only, initial refinement uses the fixed source data, and sequential refinement receives the current trajectory's observations. Successful generation requests and frozen populations are cached. The mocked equations are software test fixtures.

The MRR pilot uses pulse-energy interpolation and extrapolation, ten acquisitions per trajectory, and 11 prediction configurations sharing three trajectories per domain. Its default invocation uses fixtures. For live generation, run the following from this directory with a valid OpenAI credential:

```powershell
uv run --env-file ../config/.env domain-adaptation mrr-pilot --config configs/mrr_pilot_live.yaml --live
```

Live mode honors `OPENAI_BASE_URL` from the environment, as the legacy SDK does, and checks model access before submitting literature or observations. It uses Luna with reasoning disabled and records usage against the configured $10 budget. Mock and live artifacts have separate directories. The complete study matrix, trajectory checkpointing, and publication analysis remain pending.

### Legacy-style MRR comparison

Run the export from the parent repository using its original retrieval stack, then run the comparison from this directory:

```powershell
# Parent repository
uv run python -m exploration.export_legacy_retrieval

# domain_adaptation directory
uv run --env-file ../config/.env domain-adaptation mrr-pilot --config configs/mrr_pilot_legacy.yaml --live
```

Add `--initial-only` to generate and refine fresh equation populations and score both scenarios at iteration zero. This mode saves separate comparison results and uses the same cached populations as the full legacy-profile run.

Use `configs/mrr_pilot_refinement_comparison.yaml` with `--live` to refine on all three acquisition trajectories. GP uncertainty follows GP posterior standard deviation. Coefficient disagreement follows the coefficient-only ensemble while a separate analytical branch refines on the same acquired points. Refinement disagreement follows the structurally refined ensemble. Each refined branch starts from the same frozen population within a scenario. Add `--resume` to reuse completed trajectories with the same resolved configuration and workbook. An interrupted trajectory is rebuilt using cached generation responses.

### Coefficient-study execution

```powershell
uv run domain-adaptation coefficient-study --config configs/coefficient_benchmark.yaml
uv run domain-adaptation coefficient-study --config configs/coefficient_study.yaml --dry-run
```

The benchmark runs GP uncertainty, coefficient disagreement, and uniform-random acquisition for the two cached MRR splits at 25 and 50 source points. It reports each completed trajectory and saves its results immediately. Re-running the same configuration reuses completed trajectories. The full matrix crosses the 20 random seeds with each source design, while GP uncertainty and coefficient disagreement run once per source design. It requires a compatible frozen population for each output and scenario before execution.

The first MRR replication batch uses ten source-coverage seeds at 50 points and shares the original 25 points and frozen equations across seeds. Its random baseline uses the same random seed on each source design, so this batch measures variation across source coverage. From this directory, run `uv run domain-adaptation coefficient-study --config configs/coefficient_mrr_replications.yaml`. From the parent repository, run `uv run python domain_adaptation/report_mrr.py --replications` to produce paired comparisons and mean learning curves with pointwise bootstrap intervals.

The export runs the original literature query, embedding retrieval, and reranking. It writes an ignored literature-only artifact independent of measured observations. The legacy profile uses the original refinement approach of summarizing the top error-ranked parents, retaining successful terms, and proposing new terms and operations. It allows up to 12 coefficients so the archived nine-coefficient quadratic and richer surfaces fit within the grammar. Source adjusted R² describes the fit on observed source points. Ordinary MSE controls ranking, and the final committees still use diversity checks. The same scenarios, source observations, evaluation designs, and acquisition settings apply. The refinement comparison saves current results to `results/mrr_pilot_live_legacy_ordinary`.
