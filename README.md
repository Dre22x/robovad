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
