#!/usr/bin/env bash
# Run ON the AWS instance, from ~/robovad, after `scripts/aws/sync.sh code` from the Mac.
# Usage: scripts/aws/setup_instance.sh <timezone>, the Mac's timezone (e.g. America/New_York), so run folders
# named by date agree between the machines (the instance defaults to UTC).
# Sets the timezone, creates .venv, installs the project with the Mac's pinned versions of the core
# packages, and checks that PyTorch sees the GPU. Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")/../.."

TIMEZONE="${1:?pass the Mac timezone, e.g. America/New_York}"
sudo timedatectl set-timezone "$TIMEZONE"
echo "timezone: $(timedatectl show -p Timezone --value), today is $(date +%F)"

python3 -c 'import sys; assert sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}: pinned numpy/pandas need 3.11+; use the Ubuntu 24.04 Deep Learning AMI"'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --quiet --upgrade pip

# Same versions as the Mac for the packages that touch results; the rest of the lock file is Jupyter tooling.
CORE='^(torch|numpy|pandas|pyarrow|scikit-learn|scipy|transformers|av|pyyaml|PyYAML|tqdm|matplotlib)=='
grep -E "$CORE" requirements.lock.txt > /tmp/robovad_core.txt
cat /tmp/robovad_core.txt
pip install --quiet -r /tmp/robovad_core.txt
pip install --quiet --no-deps -e .

python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch does not see the GPU (driver too old for this wheel?)"
x = torch.randn(4096, 4096, device="cuda")
torch.cuda.synchronize()
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}: matmul ok, "
      f"sum {float((x @ x).sum()):.1f}")
PY
echo "setup done. Next: python scripts/check_env.py (if data is present), then the jobs in scripts/aws/README.md"
