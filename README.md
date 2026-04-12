# NMA Quantum Shock

A high-integrity Network Meta-Analysis (NMA) engine designed to audit the resilience of treatment rankings against reliability shocks and evidence voids.

This project merges the matrix factorization logic of `novel-nma-tournament` with the "retraction gravity" of `retraction-gravity` and the topological mapping of `tda-meta`.

## Features
- **NMA Ranking Collapse:** Simulates how the retraction of a single trial node shatters the SUCRA rankings across a treatment network.
- **7D Persistence Voids:** Identifies "Topological Fractures" in the evidence network where transportability fails under shock.
- **Quantum Collapsar Normalization:** Uses density matrices to shrink hazard ratios toward the null when dependent on low-reliability nodes.
- **TruthCert Auditing:** Every shock event and ranking update is cryptographically signed.

## Project Structure
- `core/nma_math.py`: Matrix factorization and SUCRA calculation.
- `core/shock_engine.py`: Gravity propagation and topological void analysis.
- `core/pipeline.py`: Omni-Audit runner.
- `data/shock_results.js`: inline browser bundle for static loading.
- `index.html`: NMA Stress-Test Dashboard.

## Run

```bash
python core/pipeline.py
```
