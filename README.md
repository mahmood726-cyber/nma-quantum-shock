# NMA Stress-Audit (Shock Engine)

A high-integrity Network Meta-Analysis (NMA) engine designed to audit the resilience of treatment rankings against reliability shocks and evidence voids.

This project uses matrix-based SUCRA calculations and graph-theoretic shock propagation to stress-test NMA stability.

## Features
- **NMA Ranking Stability:** Simulates how the retraction of a single trial node affects SUCRA rankings across a treatment network.
- **Topological Connectivity Audit:** Identifies "Fracture Points" in the evidence network where connectivity fails under shock.
- **Reliability-Weighted Shrinkage:** Shrinks Hazard Ratios toward the null (1.0) when they depend on low-reliability nodes.
- **TruthCert Auditing:** Every shock event and ranking update is cryptographically signed.

## Project Structure
- `core/nma_math.py`: SUCRA calculation and HR shrinkage.
- `core/shock_engine.py`: Graph-based shock propagation and fracture analysis.
- `core/pipeline.py`: Stress-Audit runner.
- `data/shock_results.js`: inline browser bundle for static loading.
- `index.html`: NMA Stress-Test Dashboard.

## Run

```bash
python core/pipeline.py
```
