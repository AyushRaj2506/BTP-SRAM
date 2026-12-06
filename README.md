# Automated 6T SRAM Fault Injection, PVT Simulation & Diagnostic Framework

[![Tests](https://img.shields.io/badge/tests-pytest-blue.svg)](#2-run-test-suite)
[![Technology](https://img.shields.io/badge/Technology-180nm%20CMOS-blue.svg)](PROJECT_DOCUMENTATION.md#3-circuit-implementation--sizing-definitions)
[![Simulator](https://img.shields.io/badge/Simulator-LTspice-orange.svg)](#ltspice-configuration)
[![PVT Corners](https://img.shields.io/badge/PVT%20Corners-45%20Grid-purple.svg)](PROJECT_DOCUMENTATION.md#51-pvt-sweep-grid-45-corners)

This project injects parametric defects into a 6T SRAM cell, simulates them across 45 process-voltage-temperature (PVT) corners, and computes reference-normalized features for leave-one-corner-out (LOCO) diagnosis. The stored benchmark has 1,350 configuration–corner observations. The anonymous INDIACom 2027 paper describes the benchmark and its limitations. [Six-page PDF](INDIACom-2027/INDIACom-2027.pdf) · [Word manuscript](INDIACom-2027/INDIACom-2027.docx) · [LaTeX source](INDIACom-2027/INDIACom-2027.tex)

---

## Key Features

1. **Decoupled Netlist Architecture.** The 6T core template (`circuits/core/`) and operational stimulus fragments (`circuits/testbenches/`) are stored separately.
2. **5-Class Fault Taxonomy**
   - **Class 0 (Healthy).** Unmodified cell at each operating corner.
   - **Class 1 (Resistive Open).** A series resistance on one access path, $M_5$ or $M_6$ ($200\,\Omega$ to $10\,\text{k}\Omega$).
   - **Class 2 (Bridging Fault).** Shunt resistance between internal storage nodes $Q$ and $\bar{Q}$ ($500\,\Omega$ to $10\,\text{k}\Omega$).
   - **Class 3 ($V_{th}$ Drift Storage).** Increase $|V_{\mathrm{TO}}|$ by 5%, 10%, 15%, 20%, 25%, or 30% on $M_1$–$M_4$. PMOS $V_{\mathrm{TO}}$ becomes more negative.
   - **Class 4 ($V_{th}$ Drift Access).** Apply the same six magnitude increases to access NMOS $M_5$ and $M_6$.
3. **Multi-Operation Simulation**
   - **Dynamic Transients.** `hold`, `write` (Write 1), `write_0` (Write 0), `read` (Read 1), `read_0` (Read 0).
   - **Static DC Butterfly Curve.** `snm_hold` and `snm_read` use a numerical inscribed-square search with piecewise-linear interpolation.
4. **45-Corner PVT Operating Envelope**
   - **Process Corners (3).** Typical-Typical (TT), Fast-Fast (FF), Slow-Slow (SS).
   - **Supply Voltages (3).** $0.9\,\text{V}$ ($-10\%$), $1.0\,\text{V}$ (nominal), $1.1\,\text{V}$ ($+10\%$).
   - **Temperatures (5).** $-40^\circ\text{C}$ (industrial cold), $0^\circ\text{C}$, $27^\circ\text{C}$ (room nominal), $75^\circ\text{C}$, $125^\circ\text{C}$.
   - Total PVT corners = $3 \times 3 \times 5 = 45$ corners.
5. **Reference normalization.** Compares five target measurements with a simulated healthy cell at the same corner and adds three ratios within the target measurements. For a fixed $5\,\text{k}\Omega$ open on $M_5$, write-delay coefficient of variation (CV) falls from **15.05% to 3.66%** and bitline-swing CV from **36.38% to 2.28%** across 43 observations marked converged. Normalized read SNM retains **15.65% CV** in the same subset. [Fig. 3](INDIACom-2027/figures/fig1_feature_dispersion_comparison.png)
6. **Cross-PVT evaluation.**
   - The manuscript compares Random Forest, HistGradientBoosting, Decision Tree, and Logistic Regression. Each of the 45 LOCO folds trains on 44 corners and tests one corner.
   - Random Forest accuracy rises from **75.11%** on raw features to **99.33%** on the normalized feature set. Its worst-corner accuracy rises from 50.00% to 90.00%. HistGradientBoosting reaches 99.41% with the normalized set.
   - [Fig. 8](INDIACom-2027/figures/fig6_reference_mismatch_sensitivity.png) shows shared row-wise perturbations applied to all eight ratio features in both training and test data. The Random Forest is refitted at each noise level.

---

## Quickstart

### 1. Prerequisites & Environment Setup

Install dependencies:
```bash
pip install PyLTSpice pyyaml pandas numpy scipy scikit-learn matplotlib seaborn pytest
```

### 2. Run Test Suite

```bash
pytest -v
```
The suite includes LTspice integration tests. Configure the executable path before running those tests.

### 3. Reproduce manuscript checks

Use the checked-in dataset to reproduce the Table II statistics and regenerate the validation report.
```bash
python scripts/reproduce_manuscript_checks.py
python scripts/reproduce_manuscript_checks.py --benchmark
python scripts/verify_checkpoints.py
```

Use `python scripts/reproduce_manuscript_checks.py --rf --shap` to refit the Random Forest controls and recompute the SHAP rankings. Use `python scripts/run_joint_holdout_experiment_c.py` (`--write-report` to update its CSV) to recompute the joint corner-and-parameter holdout. The conference checks were rerun with scikit-learn 1.9.1 and SHAP 0.51.0. The [current Table III summary](reports/final_results/indiacom_table3_loco_benchmark.csv) uses training-fold standardization for Logistic Regression. The [earlier unstandardized comparison](reports/final_results/table3_loco_benchmark.csv) is preserved for traceability.

The anonymous Word manuscript uses the six-page US Letter layout specified in the INDIACom technical guidelines. The conference registration page lists A4. [Technical guidelines](https://bvicam.ac.in/indiacom/Technical%20Guidelines.asp) · [Registration](https://bvicam.ac.in/indiacom/Registration.asp)

### 4. Generate the 45-Corner Dataset

```bash
python src/generate_dataset.py --output-csv data/local_runs/sram_fault_dataset.csv
```
The full sweep schedules 9,765 SPICE analyses across 9,450 target operation decks and 315 healthy reference decks. The default worker limit is eight concurrent LTspice processes. Pass `--workers 1` for serial execution. Table VI reports a separate 35-deck nominal-corner timing pilot. One worker had the lowest median batch time, **52.11 s**, compared with **81.82 s** at eight workers. [Timing results](reports/final_results/ltspice_timing_pilot.json)

The repository benchmark uses these three CSVs.

- `data/sram_fault_dataset.csv` (1,350 rows $\times$ 34 columns, 0 NaNs)
- `data/sram_fault_dataset_indist.csv` (30 rows, nominal corner: TT, 1.0V, 27°C)
- `data/sram_fault_dataset_ood.csv` (1,320 rows across the 44 non-nominal corners)

`--output-csv` places the two splits beside the specified output. `--pilot` and partial process sweeps default to separate CSVs under `data/pilot_batch/`. Replacing existing benchmark CSVs requires an intentional full-grid run with `--overwrite-master`. Separate outputs also use separate work directories and warning logs.

---

## Development experiments

`python src/ml_pipeline.py --dataset data/sram_fault_dataset.csv` refreshes the development models and summaries. Each saved LOCO model represents the first sorted fold. The 3-sigma detector and Linear SVM belong to this pipeline. The [Table III results](reports/final_results/indiacom_table3_loco_benchmark.csv) come from the conference's four-classifier protocol.

The [analytical dataset](data/sram_fault_dataset_45corner_analytical_archive.csv) is a read-only historical snapshot of projected process variation. The conference benchmark uses the LTspice dataset. Legacy evaluations and development plots write independent results under `reports/experiments/`.

## Repository Structure

```
btp-sram-fault-diagnosis/
├── circuits/
│   ├── core/              # cell_core_healthy.net (M1-M6 180nm core)
│   ├── reference/         # Golden reference Hold & Read SNM decks
│   └── testbenches/       # Stimulus fragments (hold, write, read, snm)
├── src/
│   ├── fault_injection.py      # Open, Bridge, and Vth Drift injection
│   ├── testbench_composer.py   # Netlist composer & PVT scaling engine
│   ├── simulation_runner.py    # Headless LTspice batch runner
│   ├── snm_extraction.py       # Pure NumPy largest inscribed square search
│   ├── feature_extractor.py    # Dynamic timing, sense voltage & SNM extraction
│   ├── generate_dataset.py     # 45-corner dataset generation orchestrator
│   ├── baseline_detector.py    # Development 3-sigma rule-based detector
│   ├── ml_pipeline.py          # Development classifiers and LOCO evaluation
│   └── cross_pvt_analysis.py   # Development dispersion analysis and plots
├── data/
│   ├── sram_fault_dataset.csv         # Master dataset (1350 x 34, zero NaNs)
│   ├── sram_fault_dataset_indist.csv  # Nominal in-distribution split
│   ├── sram_fault_dataset_ood.csv     # Non-nominal export (44 corners, 1320 samples)
│   └── sram_fault_dataset_45corner_analytical_archive.csv  # Historical projection
├── INDIACom-2027/                     # Anonymous six-page paper and its figures
├── scripts/
│   ├── reproduce_manuscript_checks.py # Recompute dispersion, RF checks, and SHAP
│   ├── benchmark_ltspice_batch.py     # Time the 35-deck LTspice pilot
│   ├── verify_checkpoints.py          # Regenerate the validation report
│   ├── verify_dataset_physics.py      # Descriptive checks of stored measurements
│   ├── demo_feature_extraction.py     # 25-sim dynamic transient benchmark
│   └── demo_snm_features.py           # Butterfly-curve demonstration
├── tests/                             # Unit and LTspice integration checks
├── config.example.yaml                # Committed template for local config
└── PROJECT_DOCUMENTATION.md           # Exhaustive technical documentation
```

---

## LTspice Configuration

LTspice is required for running new SPICE simulations. Path resolution is automatic on first execution:
`src/simulation_runner.py` automatically scans standard paths on Windows across all drive letters (`C:\Program Files\ADI\LTspice\LTspice.exe`, `C:\Program Files\LTC\LTspiceXVII\XVIIx64.exe`, etc.) and writes the discovered executable path to `config.yaml`.

If you have a custom install location, create `config.yaml` from `config.example.yaml`:
```yaml
ltspice_path: 'C:\Program Files\ADI\LTspice\LTspice.exe'
```

---

## Interactive Streamlit Workbench

Launch the multi-page interactive web dashboard (6T SRAM fault schematic, live Raw vs. Reference-Normalized predictor with per-sample Tree SHAP, 45-corner PVT heatmap explorer, and netlist viewer):

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

---

## License

This project was developed for the B.Tech Project (BTP) on SRAM Fault Diagnosis.
