# Running jobs on AWS

The Mac keeps everything light: analysis, comparison scripts, figures and quick overfit checks. The
instance takes the heavy jobs: test-set feature extraction and batches of training runs. The code
reaches the instance by rsync, not git, because the repo is private and this avoids putting GitHub
credentials on the instance.

## 1. Launch (once)

In the EC2 console, in the region where the GPU quota was granted:
- **AMI:** "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)". It provides the NVIDIA driver
  and Python 3.12. `setup_instance.sh` installs PyTorch itself, at the Mac's pinned version.
- **Instance type:** g4dn.xlarge (T4 16 GB, 4 vCPUs, 16 GB RAM, about $0.53/hour).
- **Storage:** 100 GB gp3 root volume. The dataset is 6.4 GB, but the PyTorch wheels and caches are large.
- **Key pair:** create one (e.g. `robovad.pem`), save it to `~/.ssh/` and run `chmod 400` on it.
- **Security group:** SSH (port 22) from "My IP" only.

Add this to `~/.ssh/config` on the Mac, so `ssh robovad` and the sync script work:

```
Host robovad
    HostName <the instance's public DNS or IP>
    User ubuntu
    IdentityFile ~/.ssh/robovad.pem
```

The public address changes every time a stopped instance starts again. Update `HostName` after
each start, or attach an Elastic IP, which is free while the instance runs.

## 2. Set up the instance (once)

From the repo root on the Mac:

```bash
scripts/aws/sync.sh code
```

```bash
ssh robovad "cd robovad && scripts/aws/setup_instance.sh $(readlink /etc/localtime | sed 's|.*/zoneinfo/||')"
```

The argument is the Mac's timezone. Run folders are named by date, and the instance defaults to UTC, so
without it a run made in the evening would be dated tomorrow.

```bash
scripts/aws/sync.sh data
```

```bash
scripts/aws/sync.sh features
```

`sync.sh data` uploads the 6.4 GB dataset from the Mac. With the original Zenodo link, it is faster to
download straight onto the instance into `~/robovad/data/RoboVAD/`. A copy on your own instance for
your own research is not redistribution under the CC BY-NC-ND license. Never put the dataset or
features in a public bucket or AMI.

## 3. Run a job

Always run jobs inside `tmux`, so they survive a dropped SSH connection:

```bash
ssh robovad
```

```bash
tmux new -s jobs
```

```bash
cd robovad && source .venv/bin/activate && mkdir -p runs
```

Detach with `Ctrl-b d`. Reattach later with `tmux attach -t jobs`.

**Before any job, sync the code** if it changed on the Mac: `scripts/aws/sync.sh code`.

### First job: test-set DINOv2 features

Smoke test on one episode first. It tells you how long one takes, and decoding two 1080p videos on
4 vCPUs may turn out slower than the GPU:

```bash
python scripts/extract_dinov2.py --device cuda --splits test --out features/dinov2_vits14_test --episodes h_pickandplace_ep9
```

`h_pickandplace_ep9` is the first test episode in `data/RoboVAD/splits/test.csv`. If the timing looks right,
start the full run. It skips episodes already done, so it can be restarted after any interruption:

```bash
python scripts/extract_dinov2.py --device cuda --splits test --out features/dinov2_vits14_test 2>&1 | tee runs/extract_dinov2_test.log
```

**The seal.** Test features live in their own folder, `features/dinov2_vits14_test`. The script refuses
to write a test episode anywhere else, to write a non-test episode there, or to mix test and non-test
episodes in one run, however they are selected (`--splits` or `--episodes`). No training or probe script
reads that folder. Extracting features is not scoring; nothing touches
test labels until the Nov 29 freeze.

### Training batches

Configs with `device: auto` use the T4 (the transformers). The MLP and forecaster configs say
`device: cpu`; they ran faster on the M4's CPU than on this instance's 4 vCPUs, so they can stay on the
Mac. Example batch:

```bash
for i in state state_action; do for p in task type; do python scripts/train_mlp.py configs/transformer_$i.yaml --proxy $p; done; done 2>&1 | tee runs/batch.log
```

In zsh, `$p` inside quotes is passed as one argument (`"--proxy task"`), which argparse rejects.
Write `--proxy $p` as above.

To stop the instance when a long batch finishes, add `; sudo shutdown -h now` at the end of the line.
Shutting down stops the instance rather than terminating it, as long as "Shutdown behavior" is left at its
default, Stop (Advanced details, at launch), so nothing is lost.

## 4. Bring results back and stop

On the Mac:

```bash
scripts/aws/sync.sh pull
```

Then stop the instance in the console (Instance state → Stop). A stopped instance costs nothing per
hour. Its 100 GB volume costs about $8 a month until the instance is terminated after the project.
Terminating deletes the volume and everything on it, so pull everything first.

Runs made on the instance land in `runs/` with the same folder names as on the Mac. `pull` never overwrites
a local file: if the same config ran on both machines on the same day, it keeps the Mac's copy and lists the
files it skipped. Rename one folder and pull again to keep both. Note CUDA vs MPS
in the research log: the same seed gives slightly different numbers on different hardware.
