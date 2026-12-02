# Migration report

- The continuous RBF implementation in `exploration/active_learning_uncertainty.py` supplies the legacy oracle settings. The column mappings come from `config/config.yaml`.
- The migrated oracle matched the legacy implementation on all four outputs at 256 deterministic interior points per output, with absolute and relative tolerances of `1e-12`.
- Private workbook, literature PDFs, and processed JSON were copied into ignored local directories. The workbook hash matched the original. The old pickle cache and credentials were left in place.
- The standalone installed package has no imports from the legacy project. The new GP smoke entry point uses the copied inputs directly.
- Keep the legacy files during the migration. The exploratory outputs are still needed to verify parity and document earlier results. No files have been approved for deletion.
