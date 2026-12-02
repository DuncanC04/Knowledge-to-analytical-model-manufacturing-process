# **Implementation Specification: Literature-Informed Analytical Model Disagreement for Expensive Experimental Domain Adaptation**

## **1\. Project objective**

Develop a complete, reproducible experimental framework to investigate whether disagreement between literature-informed analytical models can guide expensive experimental data acquisition when adapting predictive models to previously unobserved input domains.

The framework should investigate three primary research questions:

1. Does analytical model disagreement identify more informative experiments than Gaussian process posterior uncertainty?  
2. Can literature-informed analytical models adapt to new input domains more efficiently than Gaussian process regression?  
3. Does LLM-based structural refinement improve acquisition and predictive performance beyond analytical coefficient updating alone?

The existing four-dimensional RBF surrogate will serve as the experimental ground truth throughout the study. Treat it as a continuous experimental environment in which new experiments can be conducted at arbitrary feasible input configurations.

This is intended to become the primary research codebase for a publication. Prioritize methodological correctness, reproducibility, modularity, computational efficiency, and interpretability over rapid exploratory development.

## **2\. Repository migration and organization**

Create a new, clean, self-contained directory named `domain_adaptation`.

Before implementing anything, inspect the existing repository to identify reusable components, including:

* Existing four-dimensional RBF surrogates.  
* Original experimental input bounds and variable definitions.  
* Literature documents and processed literature.  
* Existing RAG and literature retrieval infrastructure.  
* Analytical equation generation prompts.  
* Equation parsing and validation utilities.  
* Analytical coefficient fitting methods.  
* Previous model refinement implementations.  
* Existing acquisition and evaluation utilities.  
* Useful visualization and statistical analysis code.

Reuse validated components where appropriate, but refactor them into the new architecture. Do not blindly copy exploratory scripts, outdated experiments, or redundant implementations.

The new directory must be independently executable. It must not import code from old exploration directories or rely on their relative paths, intermediate results, notebooks, or temporary files.

Do not delete any existing work during migration. At the end, produce a migration report identifying which old directories and files can safely be deleted.

Use approximately the following repository structure:

```
domain_adaptation/
    README.md
    METHODOLOGY.md
    MIGRATION_REPORT.md
    pyproject.toml
    .env.example
    .gitignore

    configs/
        base.yaml
        pilot.yaml
        coefficient_study.yaml
        refinement_study.yaml
        weighting_ablation.yaml
        refinement_sensitivity.yaml

    data/
        original/
        literature/
        processed_literature/
        oracle/
        manifests/

    src/
        domain_adaptation/
            oracle/
            domains/
            sampling/
            literature/
            generation/
            equations/
            fitting/
            diversity/
            refinement/
            acquisition/
            regression/
            evaluation/
            experiments/
            analysis/
            visualization/
            storage/
            utils/

    prompts/
        initial_generation.md
        initial_refinement.md
        sequential_refinement.md

    scripts/
        prepare_oracle.py
        prepare_literature.py
        generate_equations.py
        run_experiments.py
        analyze_results.py
        generate_figures.py
        validate_pipeline.py

    tests/

    artifacts/
        equation_libraries/
        initial_populations/
        llm_cache/
        evaluation_sets/

    results/
        pilot/
        coefficient_study/
        refinement_study/
        ablations/

    figures/
        exploratory/
        publication/

    logs/
```

Adjust the structure if necessary, but maintain a clear separation between reusable pipeline code, experiment configurations, persistent artifacts, experimental results, and figures.

Do not commit API keys, credentials, private experimental data, or restricted literature to a public repository.

## **3\. Experimental ground truth**

Use the existing four-dimensional RBF surrogate as the experimental oracle.

Inputs:

* Laser energy.  
* Frequency.  
* Scanning speed.  
* Water speed.

Outputs:

* Channel width.  
* Channel depth.  
* Material removal rate (MRR).  
* Heat-affected zone (HAZ).

Use the exact variable names, units, and physical bounds defined in the existing dataset and surrogate implementation.

Preserve the existing validated RBF models. Do not retrain or modify them unless necessary to reproduce the existing oracle. If modification is necessary, document and validate it explicitly.

The RBF must provide all:

* Initial source-domain training observations.  
* Sequentially acquired target-domain observations.  
* Ground-truth evaluation observations.

The experimental environment should be deterministic, with no added measurement noise in the primary experiments.

Restrict the experimental domain to the minimum and maximum physical input values represented in the original experimental dataset. Inspect whether the rectangular domain includes physically infeasible combinations and enforce any documented feasibility constraints.

Create a controlled oracle interface that accepts feasible input configurations and returns the requested output.

The acquisition algorithms, regression models, and LLM generation pipeline must not directly access the RBF implementation, coefficients, gradients, or unobserved predictions.

Evaluation-set generation may access the oracle, but evaluation labels must remain isolated from all training, acquisition, equation selection, and refinement procedures.

Record the number of simulated experimental queries separately from evaluation queries.

## **4\. Input normalization and domain partitioning**

Normalize each input using the original experimental bounds:

\[  
z\_i \= \\frac{x\_i-x\_{i,\\min}}{x\_{i,\\max}-x\_{i,\\min}}  
\]

All normalized inputs should lie within \[0,1\].

Use normalized coordinates for sampling, acquisition optimization, and distance calculations.

Analytical equations should preferably operate in physical units to preserve their relationship to the literature. Handle numerical conditioning internally without changing the mathematical meaning of the equations.

### **Single-variable holdout**

For each input variable, define the domain score:

\[  
s(\\mathbf{x})=z\_i  
\]

Create one holdout scenario for each of the four input variables.

### **Two-variable holdout**

For each of the six unique pairs of input variables, define:

\[  
s(\\mathbf{x})=\\frac{z\_i+z\_j}{2}  
\]

This is equivalent to summing min-max-normalized inputs and rescaling the result to \[0,1\].

### **Interpolation**

Define the target domain as:

\[  
0.4\\leq s(\\mathbf{x})\\leq0.6  
\]

The source domain consists of all remaining feasible configurations.

### **Upper-bound extrapolation**

Define the target domain as:

\[  
0.8\\leq s(\\mathbf{x})\\leq1.0  
\]

The source domain consists of feasible configurations with scores below 0.8.

Implement all combinations:

* Four single-variable interpolation scenarios.  
* Four single-variable extrapolation scenarios.  
* Six two-variable interpolation scenarios.  
* Six two-variable extrapolation scenarios.

This produces 20 domain scenarios.

Assign each scenario a stable, descriptive identifier.

Record the actual source and target domain volumes. Under uniform sampling of the unconstrained normalized hypercube, the target-domain volumes are 20% for single-variable holdouts, 36% for two-variable interpolation, and 8% for two-variable extrapolation.

Do not incorrectly assume that a 20% interval in the combined score represents 20% of the physical input space.

## **5\. Initial source-domain datasets**

For each of the 20 domain scenarios, generate a fixed, reproducible set of 25 source-domain observations.

Use a scrambled Sobol sequence with rejection sampling or another validated progressive space-filling sampling procedure.

These 25 observations constitute the model-generation dataset.

Use the same 25 input configurations for all four outputs within a domain scenario.

The initial 25 observations must remain fixed across:

* Initial coefficient-fitting sizes.  
* Acquisition methods.  
* Regression methods.  
* Weighting ablations.  
* Structural refinement comparisons.

For coefficient-fitting experiments, use the following initial training sizes:

```
initial_training_sizes: [25, 50, 75, 100]
```

Construct nested source-domain datasets. Every larger dataset must contain the original 25 observations.

For each coverage seed, generate a progressive sequence of additional source observations so that:

* The 50-point dataset is contained in the 75-point dataset.  
* The 75-point dataset is contained in the 100-point dataset.

Additional observations provide greater coverage of the source domain but must not be used for initial equation generation or structural refinement.

Vary the additional source observations across coverage seeds.

At the 25-point training size, do not repeat deterministic experiments unnecessarily. Identical runs are not independent statistical repetitions.

Clearly distinguish:

* Model-generation dataset seed.  
* Additional source-coverage seed.  
* Acquisition optimization seed.  
* Random acquisition seed.  
* LLM generation seed, where supported.

Use the same source datasets across all methods being compared.

## **6\. Literature-only initial equation generation**

Generate four initial analytical equation libraries, one for each output.

Each library should contain 50 literature-informed candidate analytical equations.

The initial generation stage must use literature and physical process information only. It must not use experimental output observations, RBF predictions, previous experimental results, or equations previously refined using experimental data.

This allows the same initial library to be reused across all 20 domain scenarios.

Reuse the existing literature retrieval pipeline where appropriate. Inspect and improve it only where necessary.

For each candidate equation, store:

* Unique equation identifier.  
* Mathematical expression.  
* Input variables.  
* Adjustable parameters.  
* Parameter initialization suggestions.  
* Parameter bounds where physically justified.  
* Physical interpretation.  
* Literature references or supporting passages.  
* Known mathematical or physical restrictions.  
* Generation provenance.

Allow equations to include physically justified nonlinear relationships, interactions, polynomial terms, power laws, rational expressions, exponential relationships, and other supported mathematical forms.

Encourage structural diversity during generation. Do not generate dozens of minor variations of the same underlying equation.

Use a strict structured response schema.

Cache all generation responses.

The expected initial generation workload is four libraries containing 200 total candidate equations.

## **7\. Domain-specific initial model refinement**

For each output and domain scenario, independently adapt the corresponding literature-only equation library using the fixed 25 source-domain observations.

There should be:

\[  
20\\times4=80  
\]

domain-specific initial refinement pipelines.

### **Initial fitting**

Fit all 50 candidate equations using the 25 source-domain observations.

Reject invalid, unstable, redundant, or unidentifiable equations.

Rank valid equations by source-domain fitting MSE.

Retain the top 20 accurate and structurally diverse equations.

### **Initial structural refinement**

Perform exactly three refinement rounds.

During each round:

1. Provide the LLM with the current retained equations, literature context, fitted coefficients, fitting errors, and source-domain residual diagnostics.  
2. Generate 20 new candidate equations.  
3. Combine the 20 previous equations with the 20 new equations.  
4. Fit all candidate structures using only the original 25 source observations.  
5. Validate mathematical behavior and physical admissibility.  
6. Remove redundant equations.  
7. Rank by source-domain fitting MSE.  
8. Retain the best 20 sufficiently diverse equations.

Allow the LLM to introduce new equations, remove unnecessary terms, modify mathematical relationships, and introduce physically justified interactions.

Do not require new equations to replace existing equations. Retain previous equations when they perform better.

After three rounds, freeze the resulting population of up to 20 valid equation structures.

Save the frozen population as a persistent artifact associated with its output, domain scenario, original training observations, literature version, generation settings, and refinement history.

This population must be reusable across all subsequent coefficient-fitting experiments.

Expected workload, assuming one successful batched request per generation or refinement round:

* Four initial literature-only generation calls.  
* 240 domain-specific initial refinement calls.  
* 244 total initial LLM calls.  
* 5,000 generated candidate equations before sequential refinement.

Do not repeat completed initial generation or refinement pipelines unnecessarily.

## **8\. Analytical coefficient fitting**

Use bounded nonlinear least squares or an equivalent validated optimization procedure.

For each coefficient-fitting experiment, independently refit all frozen equation structures using the corresponding initial source dataset of 25, 50, 75, or 100 observations.

Do not introduce new equation structures during coefficient-only experiments.

Use ordinary source-domain MSE before the first acquisition.

After acquiring at least one target-domain observation, use the fixed domain-weighted objective:

\[  
\\mathcal L(\\theta)=  
0.8\\frac{1}{N\_s}\\sum\_{i=1}^{N\_s}  
(y\_i-f\_\\theta(\\mathbf{x}*i))^2*  
*\+*  
*0.2\\frac{1}{N\_t}\\sum*{j=1}^{N\_t}  
(y\_j-f\_\\theta(\\mathbf{x}\_j))^2  
\]

Where:

* (N\_s) is the number of initial source observations.  
* (N\_t) is the number of acquired target observations.

The source observations must collectively contribute 80% of the fitting objective.

The acquired observations must collectively contribute 20% of the fitting objective, regardless of the number of initial observations or acquisitions.

Do not assign 20% weight to each acquired observation individually.

Apply the same weighting to:

* Coefficient optimization.  
* Equation ranking.  
* Active ensemble selection.  
* Structural refinement evaluation.

Implement weighted least squares correctly by scaling individual residuals by the square root of their observation weights.

Do not use BIC or AIC in the primary methodology.

Use reasonable safeguards against overparameterization, including configurable maximum parameter counts, coefficient bounds, and identifiability checks.

Suggested starting settings:

```
fitting:
    initial_multistarts: 10
    sequential_additional_multistarts: 5
    warm_start: true
    maximum_parameters: 8
    ranking_metric: weighted_mse
    use_bic: false
```

These are configurable engineering defaults.

Ensure that poorly optimized coefficients do not artificially inflate model disagreement.

## **9\. Equation validity and structural diversity**

The active ensemble must contain five genuinely different analytical relationships.

Selecting the five lowest-MSE equations without considering redundancy is not acceptable.

Implement three complementary diversity checks.

### **Symbolic equivalence**

Canonicalize mathematical expressions using a safe symbolic representation.

Ignore fitted coefficient values and arbitrary parameter names when comparing equation structures.

Identify equivalent equations resulting from algebraic rearrangement, reordered terms, or renamed coefficients.

### **Structural similarity**

Extract structural features including:

* Additive terms.  
* Multiplicative terms.  
* Input-variable dependencies.  
* Interaction terms.  
* Polynomial powers.  
* Nonlinear function families.  
* Rational relationships.  
* Expression-tree structure.

Use an appropriate structural similarity metric, such as weighted Jaccard similarity.

Reject equations that represent essentially the same relationship with minor term modifications, additional intercepts, or different fitted coefficients.

### **Predictive similarity**

Generate a fixed set of approximately 2,048 unlabeled Sobol probe points across the feasible experimental domain.

Evaluate candidate analytical models at these locations without querying the RBF.

Calculate normalized prediction differences between models.

Use this to identify functionally redundant equations even when their symbolic structures differ.

Do not use evaluation-set labels for diversity selection.

Do not select models solely because they produce large target-domain disagreement. This could artificially inflate the acquisition function.

### **Ensemble selection**

Rank valid equations by the appropriate fitting objective.

Select the highest-ranked equation first.

Proceed through the ranked population, accepting additional equations only if they are sufficiently structurally and functionally distinct from all previously selected equations.

Use the following initial configurable thresholds:

```
diversity:
    maximum_structural_similarity: 0.80
    minimum_normalized_prediction_difference: 0.05
    probe_points: 2048
    retained_population: 20
    active_ensemble_size: 5
```

Validate these thresholds during the pilot and freeze them before the main study.

If fewer than five valid diverse models are available, record the actual ensemble size and failure reason.

Never silently fill the ensemble with duplicate or near-duplicate equations.

### **Mathematical validity**

Reject equations that exhibit:

* Undefined mathematical operations.  
* Singularities within the feasible domain.  
* Nonfinite predictions.  
* Numerical instability.  
* Documented hard physical constraint violations.

Use mathematical checks and unlabeled domain probes where possible.

Do not reject equations merely because their predictions extend beyond the observed output range.

Ensure that acquisition optimization cannot exploit mathematical singularities to generate artificially high disagreement.

## **10\. Analytical prediction methods**

Implement two analytical prediction strategies.

### **Best equation**

Use the highest-ranked valid analytical equation based exclusively on observed training data.

\[  
\\hat y\_{\\text{best}}(\\mathbf{x})=f\_{\\text{best}}(\\mathbf{x})  
\]

### **Ensemble mean**

Use the unweighted mean prediction of the active diverse ensemble.

\\frac{1}{K}\\sum\_{k=1}^{K}f\_k(\\mathbf{x})  
\]

The intended ensemble size is five.

Evaluate both prediction strategies independently.

Do not retrospectively select whichever prediction strategy performs better on the evaluation set.

## **11\. Gaussian process regression**

Implement a strong, conventional Gaussian process regression baseline.

Use:

* Normalized inputs.  
* Standardized outputs.  
* ARD Matérn 5/2 kernel.  
* Appropriate signal variance.  
* Small numerical jitter or nugget.  
* Hyperparameter optimization with reproducible restarts.

Refit or update the GPR after each acquired observation.

Use the same GPR implementation for GP acquisition and GPR prediction wherever possible.

GPR should use conventional likelihood-based fitting in the primary experiments.

Document that analytical regression uses fixed domain weighting while the conventional GPR baseline does not.

Include an unweighted analytical ablation to investigate the contribution of weighting independently.

## **12\. Acquisition strategies**

All acquisition strategies must select new experiments exclusively from the target domain.

Each trajectory starts with the same initial source observations but maintains its own independently acquired target observations.

Do not introduce a common initial target observation.

### **Acquisition A: GP posterior uncertainty**

Select the feasible target-domain point with maximum GP posterior predictive standard deviation.

\\arg\\max\_{\\mathbf{x}\\in\\Omega\_{\\text{target}}}  
\\sigma\_{\\text{GP},t}(\\mathbf{x})  
\]

Use latent-function posterior uncertainty rather than adding observational noise to the acquisition score.

### **Acquisition B: Analytical coefficient disagreement**

Maintain the fixed initial population of analytical equation structures.

After each acquisition:

* Refit coefficients.  
* Rerank equations.  
* Reselect the five diverse active equations.

Calculate sample variance across analytical predictions:

\\frac{1}{K-1}  
\\sum\_{k=1}^{K}  
(f\_{k,t}(\\mathbf{x})-\\bar f\_t(\\mathbf{x}))^2  
\]

Select:

\\arg\\max\_{\\mathbf{x}\\in\\Omega\_{\\text{target}}}  
D\_t(\\mathbf{x})  
\]

No new analytical structures may be introduced in this acquisition branch.

### **Acquisition C: Analytical structural-refinement disagreement**

Use the same disagreement function.

However, after each acquired observation, perform LLM-based structural refinement before selecting the next experiment.

The active ensemble may therefore change both its coefficients and mathematical structures.

### **Acquisition D: Random acquisition**

Implement uniform random sampling within the feasible target domain as a supplementary baseline.

Use reproducible random seeds.

Apply the same duplicate prevention and experimental constraints as other acquisition methods.

## **13\. Continuous acquisition optimization**

The experimental environment is continuous. Do not restrict acquisition to a fixed pool of candidate experiments.

For GP uncertainty and analytical disagreement:

1. Generate 16,384 Sobol candidate configurations.  
2. Filter candidates to the feasible target domain.  
3. Exclude previously observed configurations and near duplicates.  
4. Evaluate the acquisition function.  
5. Select the ten highest-scoring feasible starting points.  
6. Perform constrained continuous local optimization using SLSQP or another appropriate optimizer.  
7. Compare optimized solutions and the original feasible candidate solutions.  
8. Select the highest-scoring feasible configuration.  
9. Query the RBF once at the selected configuration.

Use a configurable minimum normalized Euclidean distance of 0.001 from existing observations.

If local optimization fails, use the highest-scoring feasible Sobol candidate.

Never query the RBF during acquisition optimization.

Use common candidate-generation and optimizer settings across acquisition methods.

Record acquisition scores, optimization diagnostics, fallback events, selected coordinates, and observed outputs.

## **14\. Sequential structural refinement**

Structural refinement experiments use only the 25-point initial source dataset.

After each newly acquired observation:

1. Append the observation to the trajectory-specific training dataset.  
2. Refit all existing analytical equations using the fixed 80/20 weighted objective.  
3. Calculate source and target residual diagnostics.  
4. Construct the LLM refinement context.  
5. Generate ten new analytical equations by default.  
6. Combine the existing population of 20 equations with the ten new equations.  
7. Fit and validate all candidate equations.  
8. Rank using weighted training MSE.  
9. Retain the best 20 valid, sufficiently diverse equations.  
10. Select the five diverse active equations.  
11. Update best-equation and ensemble-mean predictions.  
12. Use the updated ensemble for subsequent acquisition where applicable.

Provide the LLM with:

* Current retained equation structures.  
* Fitted coefficients.  
* Literature context.  
* Original source observations or compact residual diagnostics.  
* All acquired target observations.  
* Predictions and residuals at acquired observations.  
* Source and target domain definitions.  
* Mathematical validity requirements.  
* Instructions to avoid redundant or unnecessarily complicated equations.

Explicitly emphasize the newly acquired experimental evidence.

Encourage both incremental improvements and genuinely different physical relationships.

Do not require structural modifications when the existing equations remain preferable.

Never expose unacquired RBF outputs or evaluation-set labels.

Keep sequentially refined equation populations isolated to their own acquisition trajectories.

Implement the number of new equations per round as configurable, with supported values of 5, 10, and 20\.

Use ten as the initial default. Conduct a small pilot sensitivity analysis before deciding whether a larger refinement population is justified.

## **15\. Experimental method matrix**

Implement acquisition and regression as independent components.

The primary experimental matrix is:

| ID | Acquisition | Regression |
| ----- | ----- | ----- |
| M1 | GP posterior SD | GPR |
| M2 | GP posterior SD | Analytical coefficient update |
| M3 | GP posterior SD | Analytical structural refinement |
| M4 | Coefficient disagreement | GPR |
| M5 | Coefficient disagreement | Analytical coefficient update |
| M6 | Refinement disagreement | GPR |
| M7 | Refinement disagreement | Analytical structural refinement |

For analytical regression methods, evaluate both best-equation and ensemble-mean predictions.

This produces 11 primary acquisition-prediction configurations.

Also implement random acquisition with GPR and analytical coefficient updating.

Architect the framework so additional acquisition-regression combinations can be enabled through configuration.

### **Efficient trajectory reuse**

Do not independently execute an acquisition trajectory for every regression method.

For example:

* M1, M2, and M3 share the same GP-selected observations.  
* M4 and M5 share the same coefficient-disagreement-selected observations.  
* M6 and M7 share the same refinement-disagreement-selected observations.

Fit the required regression methods to the observations from their corresponding trajectory.

Reuse fitted models whenever their training data, equation population, and fitting configuration are identical.

At iteration zero, coefficient disagreement and refinement disagreement should use the same initial analytical population. Their first acquisitions should therefore be identical under deterministic optimization.

They may diverge after the first structural refinement.

## **16\. Main coefficient-update study**

Run the primary statistical investigation without sequential LLM refinement.

Configuration:

```
study: coefficient_update

domain_scenarios: all_20
outputs: all_4

model_generation_size: 25
initial_fitting_sizes: [25, 50, 75, 100]

coverage_seeds: 20
random_acquisition_seeds: 20

acquisition_budget: 10

acquisition_methods:
    - gp_uncertainty
    - coefficient_disagreement
    - random

prediction_methods:
    - gpr
    - analytical_best
    - analytical_ensemble

weighting:
    source: 0.80
    target: 0.20

sequential_structural_refinement: false
```

Reuse the 80 frozen domain-specific analytical populations.

Do not make additional LLM calls during the coefficient-update study.

Avoid repeated deterministic experiments at the 25-point initial fitting size.

Ensure that statistical analysis does not count duplicated deterministic results as independent repetitions.

## **17\. Structural-refinement study**

Investigate whether sequential LLM refinement provides additional acquisition and prediction benefits.

Use:

```
study: structural_refinement

model_generation_size: 25
initial_fitting_size: 25

acquisition_budget: 10

initial_equations: 50
initial_refinement_rounds: 3
initial_refinement_candidates: 20

sequential_refinement_candidates: 10
retained_population: 20
active_ensemble_size: 5

source_weight: 0.80
target_weight: 0.20
```

Initially select four representative domain scenarios:

* Single-variable interpolation.  
* Single-variable extrapolation.  
* Two-variable interpolation.  
* Two-variable extrapolation.

Select these scenarios before examining comparative performance.

Evaluate all four outputs where the computational budget permits.

Use the complete seven-method experimental matrix.

The infrastructure must support all 20 scenarios, but do not automatically execute the full structural-refinement matrix before measuring API costs.

If conducting repeated LLM refinement runs, distinguish stochastic LLM variation from variation in the initial experimental dataset.

## **18\. Weighting ablation**

Implement a supplementary coefficient-only study comparing:

* Ordinary MSE.  
* Fixed 80/20 domain-weighted MSE.

Optionally support minimum-20% target weighting as a secondary configuration.

Evaluate weighting under both GP acquisition and coefficient-disagreement acquisition.

Distinguish two types of weighting experiments:

1. Fixed acquisition trajectory: isolates the effect of weighting on prediction.  
2. Independently updated acquisition trajectory: measures the combined effect of weighting on model disagreement and subsequent experiment selection.

No additional LLM generation should be required.

## **19\. Evaluation datasets**

For each domain scenario, generate fixed and independently sampled evaluation datasets.

Recommended sizes:

```
evaluation:
    overall_points: 10000
    target_points: 5000
    source_points: 5000
```

The overall evaluation dataset should represent uniform coverage of the complete feasible experimental domain.

The target evaluation dataset should represent uniform coverage of the target domain.

The source evaluation dataset is a supplementary diagnostic for measuring preservation of original-domain predictive performance.

Use fixed evaluation sets across all methods, initial fitting sizes, and coverage seeds for the same domain scenario.

Evaluation labels must never influence model generation, coefficient fitting, equation ranking, diversity selection, acquisition optimization, or structural refinement.

Keep evaluation data behind a separate evaluation interface.

Check for accidental overlap between acquired observations and evaluation observations. Regenerate or exclude exact numerical duplicates using a predefined deterministic policy.

## **20\. Predictive performance metrics**

Evaluate all prediction methods before any acquisitions and after each subsequent acquisition.

Required iterations:

```
evaluation_iterations: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
```

Required primary metrics:

* Overall-domain RMSE.  
* Overall-domain MAE.  
* Overall-domain R².  
* Target-domain RMSE.  
* Target-domain MAE.  
* Target-domain R².

Also record source-domain RMSE, MAE, and R² as supplementary diagnostics.

Do not clip negative R² values.

For cross-output comparisons, calculate normalized RMSE using a fixed normalization factor derived from the original 25 source observations for that output and scenario.

Do not change the normalization factor across fitting sizes or acquisition iterations.

Handle near-zero normalization factors explicitly.

Record raw physical-unit metrics for individual-output analysis.

## **21\. Experimental efficiency and statistical analysis**

The primary paper outcome is predictive performance as a function of the number of newly acquired experiments.

Calculate target-domain RMSE area under the learning curve using trapezoidal integration over acquisition iterations zero through ten.

Also calculate:

* Early-stage AULC over iterations zero through three.  
* Overall-domain RMSE AULC.  
* Performance after 1, 3, 5, and 10 acquisitions.  
* Absolute and relative improvement from iteration zero.  
* Paired differences between methods.  
* Win rates across scenarios and outputs.  
* Confidence intervals where independent repetitions exist.

Use paired comparisons because methods share source datasets and evaluation sets.

Do not treat different outputs, overlapping domain scenarios, or repeated deterministic runs as independent identically distributed samples.

Clearly distinguish variation across additional source coverage, random acquisition, LLM stochasticity, and domain scenarios.

Avoid making unsupported statistical significance claims.

### **Disagreement reliability analysis**

Retrospectively evaluate whether analytical model disagreement correlates with actual prediction error.

On locked evaluation points, calculate:

* Ensemble disagreement.  
* Absolute ensemble prediction error.  
* Squared ensemble prediction error.  
* Spearman rank correlation.  
* Prediction error grouped by disagreement quantile.

Perform analogous uncertainty-error analysis for GP posterior standard deviation.

These diagnostics must never feed back into acquisition or model selection.

## **22\. Result storage and reproducibility**

Use structured, machine-readable storage rather than relying on printed output or notebooks.

Prefer Parquet or CSV for tabular results and JSON for equation artifacts and metadata.

Store at least the following result tables:

### **Experiment metrics**

One row per experiment, prediction method, and acquisition iteration.

Required fields:

```
run_id
scenario_id
holdout_variables
holdout_dimensionality
shift_type
output
model_generation_size
initial_fitting_size
generation_seed
coverage_seed
acquisition_seed
acquisition_method
prediction_method
weighting_method
iteration
rmse_overall
mae_overall
r2_overall
rmse_target
mae_target
r2_target
rmse_source
mae_source
r2_source
nrmse_overall
nrmse_target
active_ensemble_size
runtime_seconds
status
```

### **Acquisition history**

Store:

* Trajectory identifier.  
* Acquisition iteration.  
* Physical input configuration.  
* Normalized input configuration.  
* Domain score.  
* Observed output.  
* Acquisition score.  
* Optimization diagnostics.  
* Fallback status.  
* Oracle query count.

### **Equation history**

Store:

* Equation identifier.  
* Parent equation identifiers.  
* Mathematical expression.  
* Fitted coefficients.  
* Parameter count.  
* Source fitting error.  
* Acquired fitting error.  
* Weighted fitting error.  
* Structural similarity diagnostics.  
* Predictive similarity diagnostics.  
* Population membership.  
* Active ensemble membership.  
* Generation and refinement iteration.  
* Validity status.  
* Rejection reason.

### **LLM usage**

Store:

* Exact model identifier.  
* Prompt and response.  
* Retrieved literature context.  
* Generation parameters.  
* Input and output token counts.  
* Estimated API cost.  
* Retry count.  
* Cache identifier.  
* Request status.

### **Experiment manifest**

For every run, store the complete resolved configuration, source-data identifiers, evaluation-set identifiers, code version, dependency versions, random seeds, and artifact identifiers.

Use stable identifiers and content hashes to prevent accidental reuse of incompatible artifacts.

## **23\. LLM cost management**

The initial API spending target is approximately \$10.

Implement:

* Global configurable API budget.  
* Cost estimation before requests.  
* Actual token usage tracking.  
* Persistent request caching.  
* Checkpointing after every successful generation and refinement round.  
* Configurable retry limits.  
* Graceful stopping when the budget is reached.  
* Resumption without repeating completed requests.

The initial 244 batched generation and refinement calls should be reusable across all subsequent experiments.

Use the existing LLM provider and retrieval pipeline where appropriate, but make the model configurable.

Do not assume outdated API pricing. Obtain pricing from explicit configuration and report the assumptions used.

Keep refinement context compact while preserving relevant physical information and residual diagnostics.

Do not send the entire literature corpus on every request.

Do not execute expensive sequential refinement experiments until the cost of representative requests has been measured.

The agent must provide an estimated cost breakdown for:

* Initial literature-only generation.  
* All 80 domain-specific initial refinement pipelines.  
* Pilot sequential refinement.  
* Proposed main sequential refinement study.

If the estimated total exceeds the budget, stop before incurring additional charges and report the proposed reduction in experimental scope.

## **24\. Failure handling**

Implement explicit, reproducible failure policies.

* Invalid equation: reject and record reason.  
* Failed coefficient optimization: retry according to configuration, then reject if necessary.  
* Fewer than five diverse equations: use available valid equations and record reduced ensemble size.  
* Fewer than two valid equations: use a predefined GP-uncertainty fallback and flag the iteration.  
* Invalid LLM response: perform limited retries, then retain the existing population.  
* No valid newly generated equations: retain the previous valid population.  
* Failed acquisition optimization: use the best feasible Sobol candidate.  
* Failed GPR optimization: retry with increased numerical jitter.  
* Exhausted API budget: checkpoint and stop.  
* Interrupted experiment: resume from the latest valid checkpoint.

Never silently remove poorly performing experiments.

Do not selectively rerun experiments because their predictive results are unfavorable.

Treat LLM-generated equations as untrusted input. Parse them using a restricted symbolic grammar and allowlisted mathematical operations. Never execute arbitrary generated Python code.

## **25\. Required figures**

Create reproducible visualization scripts that consume saved experimental results.

Generate publication-quality figures with consistent colors, labels, legends, units, and method naming.

Required figures include:

1. Single-variable and two-variable domain partition visualizations.  
2. Target-domain RMSE versus acquisition count.  
3. Overall-domain RMSE versus acquisition count.  
4. Target-domain MAE and R² learning curves.  
5. Overall-domain MAE and R² learning curves.  
6. Initial fitting dataset size versus target-domain AULC.  
7. Acquisition comparison using GPR prediction.  
8. Regression comparison using common GP-selected observations.  
9. Coefficient updating versus structural refinement.  
10. Best-equation versus ensemble-mean prediction.  
11. Interpolation versus extrapolation performance.  
12. Single-variable versus two-variable holdout performance.  
13. Analytical disagreement versus actual prediction error.  
14. GP posterior uncertainty versus actual prediction error.  
15. Acquisition locations projected onto held-out variables.  
16. Equation structural diversity across iterations.  
17. Equation complexity across refinement iterations.  
18. Weighting ablation results.  
19. Performance improvement versus computational cost.  
20. LLM usage and cost summaries.

Produce individual-output figures and normalized aggregate figures.

Use uncertainty bands only where meaningful independent repetitions exist.

Do not generate fabricated illustrative results in the publication results directory.

Save publication figures in PDF or SVG and high-resolution PNG formats.

Keep exploratory figures separate from publication figures.

## **26\. Configuration-driven execution**

All experimental settings must be controlled through configuration files.

Avoid hardcoded experiment-specific settings inside pipeline modules.

The repository should support commands approximately equivalent to:

```
python scripts/validate_pipeline.py --config configs/pilot.yaml

python scripts/prepare_oracle.py

python scripts/prepare_literature.py

python scripts/generate_equations.py --config configs/base.yaml

python scripts/run_experiments.py --config configs/pilot.yaml

python scripts/run_experiments.py --config configs/coefficient_study.yaml

python scripts/run_experiments.py --config configs/refinement_study.yaml

python scripts/run_experiments.py --config configs/weighting_ablation.yaml

python scripts/analyze_results.py --study coefficient_study

python scripts/generate_figures.py --study coefficient_study
```

Support filtering experiments by:

* Output.  
* Domain scenario.  
* Holdout dimensionality.  
* Shift type.  
* Initial fitting size.  
* Coverage seed.  
* Acquisition method.  
* Regression method.  
* Maximum number of acquisitions.

Support dry-run execution, resumption, and estimated workload reporting.

The user should be able to modify a YAML configuration and launch a new experiment without editing pipeline source code.

## **27\. Validation and testing**

Implement automated tests for:

* Oracle reproduction and physical input bounds.  
* Input normalization and inverse transformation.  
* All 20 domain partitions.  
* Source and target domain separation.  
* Nested source datasets.  
* Fixed 25-point model-generation datasets.  
* Correct 80/20 weighting.  
* Analytical expression parsing.  
* Symbolic equivalence detection.  
* Structural redundancy detection.  
* Predictive redundancy detection.  
* Coefficient fitting on known synthetic equations.  
* Analytical ensemble variance calculations.  
* GP posterior uncertainty.  
* Continuous acquisition feasibility.  
* Duplicate acquisition prevention.  
* Evaluation metric correctness.  
* Evaluation-data isolation.  
* Trajectory independence.  
* Shared trajectory reuse.  
* Artifact caching.  
* Checkpointing and resumption.  
* API budget enforcement.

Use small deterministic synthetic fixtures for unit tests.

Test the complete pipeline with mocked LLM responses before making real API requests.

Include a specific leakage audit verifying that equation structures are never reused in experiments that lack access to the observations used to generate them.

## **28\. Execution plan**

Execute the project in stages.

### **Stage 1: Repository inspection and migration**

Inspect the existing codebase.

Identify reusable components.

Create the new self-contained repository structure.

Document migration decisions.

### **Stage 2: Core infrastructure**

Implement the oracle, domain partitioning, sampling, evaluation isolation, configuration system, and result storage.

Validate these components before proceeding.

### **Stage 3: Analytical model pipeline**

Implement literature-only generation, domain-specific initial refinement, equation fitting, mathematical validation, diversity selection, and artifact caching.

Test using mocked LLM responses.

### **Stage 4: Acquisition and regression**

Implement GPR, analytical prediction, all acquisition strategies, and continuous optimization.

Validate on small synthetic problems.

### **Stage 5: End-to-end pilot**

Run a limited pilot using:

* One output.  
* One single-variable interpolation scenario.  
* One extrapolation scenario.  
* 25 initial observations.  
* Ten sequential acquisitions.  
* All seven primary methods where budget permits.

Inspect:

* Equation quality.  
* Ensemble diversity.  
* Numerical stability.  
* Acquisition behavior.  
* Learning curves.  
* API cost.  
* Local computation time.  
* Checkpointing.  
* Result completeness.

Use the pilot to finalize configurable engineering thresholds.

Do not tune thresholds solely to make the proposed method outperform baselines.

### **Stage 6: Initial equation artifact generation**

Generate the four shared literature-only equation libraries.

Complete the 80 domain-specific initial refinement pipelines within the API budget.

Cache and validate all completed populations.

### **Stage 7: Main coefficient-update study**

Run the coefficient-update study across the configured domain scenarios, outputs, initial fitting sizes, and coverage seeds.

Use parallel local computation where appropriate, without creating redundant LLM requests.

Benchmark computational requirements before launching the full matrix.

### **Stage 8: Structural-refinement study**

Estimate the remaining API budget.

Run the selected structural-refinement experiments.

Conduct the refinement candidate-count sensitivity analysis if affordable.

Checkpoint and stop if the configured budget is exhausted.

### **Stage 9: Analysis and figures**

Aggregate completed experiments.

Generate statistical summaries and publication-quality figures.

Produce a research results summary that distinguishes supported findings, inconclusive findings, and observed failure modes.

### **Stage 10: Repository cleanup audit**

Verify that the new repository can operate independently of all old exploratory directories.

Perform a clean-environment installation and execution test.

Check for imports, absolute paths, symbolic links, data dependencies, or configuration references pointing outside the new repository.

Produce the final migration report.

Do not delete old work automatically.

## **29\. Final deliverables**

At completion, provide:

1. A clean, self-contained research repository.  
2. A documented and reproducible experimental pipeline.  
3. All experiment configurations.  
4. Cached literature-informed equation libraries.  
5. Domain-specific initial analytical populations.  
6. Completed experimental results.  
7. Acquisition and equation histories.  
8. Publication-quality figures.  
9. Statistical analysis scripts.  
10. Automated validation tests.  
11. API cost and runtime reports.  
12. A methodology document suitable as the basis of the paper's methods section.  
13. A README explaining installation, configuration, execution, and reproduction.  
14. A migration report identifying obsolete exploratory code that can safely be deleted.  
15. A limitations and outstanding-work summary.

The README must explain how to:

* Reproduce existing results.  
* Run a small pilot.  
* Generate missing equation artifacts.  
* Run additional domain scenarios.  
* Change initial fitting sizes.  
* Change acquisition methods.  
* Enable structural refinement.  
* Change the API budget.  
* Resume interrupted experiments.  
* Regenerate figures from saved results.

## **30\. Non-negotiable methodological requirements**

* The RBF is the experimental oracle, not an acquisition or regression model.  
* Initial equation generation uses literature only.  
* Domain-specific initial structural refinement uses exactly 25 source observations.  
* Larger coefficient-fitting datasets contain those same 25 observations.  
* Additional source observations do not influence initial equation structures.  
* All analytical methods use fixed 80/20 source-target weighting after acquisition.  
* Coefficient-only methods never introduce new equation structures.  
* Active ensembles contain up to five genuinely diverse analytical relationships.  
* BIC is disabled.  
* Acquisitions occur only within the target domain.  
* Acquisition optimization never accesses unobserved oracle outputs.  
* Evaluation labels never influence training or acquisition.  
* Acquisition and regression methods remain separable.  
* Shared acquisition trajectories are not redundantly executed.  
* Identical deterministic runs are not treated as independent repetitions.  
* API calls are cached, checkpointed, and budget controlled.  
* Old exploratory code is not deleted until independence of the new repository has been verified.  
* Experimental results must be reported regardless of whether the proposed method outperforms the baselines.

Begin by inspecting the existing repository and producing a concise implementation and migration plan. Then proceed with implementation, validation, and the pilot experiments. Continue to the full experimental stages only when the relevant validation checks pass and the computational and API budgets permit.

