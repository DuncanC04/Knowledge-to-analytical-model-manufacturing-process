# Migration report

- The continuous RBF implementation in `exploration/active_learning_uncertainty.py` supplies the legacy oracle settings. The column mappings come from `config/config.yaml`.
- The migrated oracle matched the legacy implementation on all four outputs at 256 deterministic interior points per output, with absolute and relative tolerances of `1e-12`.
- Private workbook, literature PDFs, and processed JSON were copied into ignored local directories. The workbook hash matched the original. The old pickle cache and credentials were left in place.
- The standalone installed package has no imports from the legacy project. The new GP smoke entry point uses the copied inputs directly.
- The analytical pipeline adapts the candidate fitting, predictive-distance selection, and refinement pattern from `src/modeling.py` and `src/active_learning/adaptation.py`. It uses an allowlisted expression parser, bounded weighted fitting, and unlabeled diversity probes.
- The local retrieval adapter reads the JSON cache format produced by `src/knowledge.py` and ranks passages with TF–IDF. Retrieval parity with the previous embedding and reranking pipeline has yet to be established.
- The legacy comparison uses an explicit, literature-only export from the original BGE embedding and reranking path. The standalone runner loads the exported passages locally. The original pipeline is required only to regenerate this export.
- Keep the legacy files during the migration. The exploratory outputs are still needed to verify parity and document earlier results. No files have been approved for deletion.
