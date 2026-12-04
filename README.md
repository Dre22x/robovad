# Which robot failure detectors generalize?

CS230 (Stanford, Fall 2026) project by Andre Gonzaga. Compares failure detectors on the
[RoboVAD](https://arxiv.org/abs/2609.17843) benchmark across inputs (joint signals vs. video)
and training (labeled failures vs. normal behavior only), on tasks and failure types the
models never saw.

## Layout

| Folder | What lives there | In git? |
| --- | --- | --- |
| `data/` | The RoboVAD dataset, unzipped. Never edited by code. | No: large, and the license forbids redistribution |
| `src/robovad/` | Reusable code: data loading, models, metrics | Yes |
| `scripts/` | Entry points you run: training, evaluation, checks | Yes |
| `configs/` | One YAML file per experiment: the record of what was run | Yes |
| `runs/` | Outputs per run: metrics, checkpoints, plots | No: regenerated from config + code |
| `notebooks/` | Looking at data and results; never the source of truth | Yes |
| `proposal/` | Project proposal (LaTeX) | Source only |
| `milestone/` | Milestone report (LaTeX) | Source and PDF |
| `final_report/` | Final report (LaTeX), generated tables and vector figures | Source and PDF |
| `features/` | Cached frozen DINOv2 ViT-S/14 features (`.npz`) | No: regenerated from `data/` |

## Setup (macOS, Apple silicon)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[notebooks]"
nbstripout --install --attributes .gitattributes
pip freeze > requirements.lock.txt
python scripts/check_env.py
```

`requirements.lock.txt` records the exact versions installed, so results can be reproduced later.

`nbstripout` strips notebook outputs when they are staged, so rendered dataset frames (which the license
forbids redistributing) never reach git. Its filter lives in `.git/config`, so rerun the install line in
every fresh clone.

## Dataset

Download **RoboVAD** (Zenodo record `22754659`, CC BY-NC-ND 4.0) and unzip it under `data/RoboVAD/` so `annotations.json`, `splits/`, `evaluation/`, `proprioception/`, and `videos/` are at their default paths expected by `src/robovad/data.py`. Do not commit raw data or video frames.

## Reproducing the Experiments

Run all commands from the repository root with `.venv` activated (`source .venv/bin/activate`).

### 1. Sanity checks & evaluation verification
```bash
python scripts/check_env.py
python scripts/check_evaluate.py
```

### 2. Feature extraction (frozen DINOv2 ViT-S/14, 10 fps)
```bash
# Train and validation splits (e.g., --device mps on Apple Silicon or --device cuda on GPU)
python scripts/extract_dinov2.py --splits train validation --device mps

# Test split (extracted on AWS g4dn.xlarge Tesla T4; 629 episodes; must go to its own sealed folder)
python scripts/extract_dinov2.py --splits test --device cuda --out features/dinov2_vits14_test

# Optional cross-device parity check (re-extracts 10 test + 3 train episodes locally on MPS)
python scripts/check_feature_device.py
```

### 3. No-learning references & label-shifted leak checks
```bash
python scripts/run_baselines.py
python scripts/train_mlp.py configs/mlp_state.yaml --shift-labels
python scripts/train_mlp.py configs/mlp_state_action.yaml --shift-labels
python scripts/probe_video.py --shift-labels --variants raw
```

### 4. Training finalist models (3 seeds: 0, 1, 2)
Train each config on the full training split (omit `--proxy`), unseen-task proxy (`--proxy task`), and unseen-type proxy (`--proxy type`):
```bash
# Supervised temporal transformers (joint state, joint s+c, video raw, video raw+diff)
for cfg in configs/transformer_*.yaml; do
  for seed in 0 1 2; do
    python scripts/train_mlp.py "$cfg" --seed "$seed"
    python scripts/train_mlp.py "$cfg" --seed "$seed" --proxy task
    python scripts/train_mlp.py "$cfg" --seed "$seed" --proxy type
  done
done

# Normal-only forecasting MLPs (joint state/s+c h=10,30; video PCA-32 h=3,10)
for cfg in configs/forecast_*.yaml; do
  for seed in 0 1 2; do
    python scripts/train_forecaster.py "$cfg" --seed "$seed"
    python scripts/train_forecaster.py "$cfg" --seed "$seed" --proxy task
    python scripts/train_forecaster.py "$cfg" --seed "$seed" --proxy type
  done
done
```

### 5. Pre-freeze video tuning grid & proxy comparisons
```bash
python scripts/tune_video_transformer.py train
python scripts/tune_video_transformer.py select
python scripts/compare_finalists.py
```
(Optional single-frame logistic probe comparison: `python scripts/probe_video.py`; architecture & 10-fps hold ablations: `compare_architectures.py`, `compare_video_transformer.py`.)

### 6. Sealed test evaluation (run once after freeze)
```bash
# Dry run with random scores before unsealing
python scripts/test_run.py --dry-run

# Score all 12 finalists + references on the 4 official test populations
python scripts/test_run.py --unseal --score-only --run-dir runs/2026-11-29_test_run
for pop in in_domain cross_anomaly cross_task cross_task+anomaly; do
  python scripts/test_run.py --unseal --population "$pop" --run-dir runs/2026-11-29_test_run
done
```
Note: `FINALISTS` in `scripts/test_run.py` maps each finalist to its dated `runs/` checkpoint folder; update those folder paths if retraining on a different date.

### 7. Post-test breakdowns, error analysis, and report assets
```bash
for pop in cross_anomaly cross_task cross_task+anomaly; do
  python scripts/test_breakdown.py --population "$pop" --out-dir runs/2026-11-29_test_breakdown
done
python scripts/test_error_analysis.py --out-dir runs/2026-12-01_test_error_analysis
# Optional (~10-20 min single-threaded, n=2000 bootstrap): regenerate diagnostics.json
# (pouring by failure type, post-removed-failure buffer masking, clean vs. mixed validation check)
python scripts/test_error_analysis.py --out-dir runs/2026-12-01_test_error_analysis --diagnostics

# Regenerate LaTeX tables (final_report/tables/) and vector PDF figures (final_report/figures/)
python scripts/make_report_tables.py
python scripts/make_report_figures.py

# Build the final report PDF (TeX Live)
cd final_report
pdflatex main_final.tex && bibtex main_final && pdflatex main_final.tex && pdflatex main_final.tex
```
