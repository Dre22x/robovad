#!/usr/bin/env bash
# Run ON THE MAC, from anywhere. Moves files between this repo and ~/robovad on the instance.
#   scripts/aws/sync.sh code       code and configs (gitignored files are skipped: no data, runs, features, notes)
#   scripts/aws/sync.sh features   cached DINOv2 features for train and validation (about 200 MB)
#   scripts/aws/sync.sh data       the dataset (6.4 GB; only if not downloaded on the instance directly)
#   scripts/aws/sync.sh pull       runs/ and features/ back to the Mac; never deletes or overwrites a local file,
#                                  and lists files kept because the instance has a different version
# The instance is the SSH host "robovad" (see the runbook), or set ROBOVAD_HOST.
set -euo pipefail
HOST="${ROBOVAD_HOST:-robovad}"
cd "$(dirname "$0")/../.."

case "${1:-}" in
  code)     rsync -az --filter=':- .gitignore' --exclude .git ./ "$HOST:robovad/" ;;
  features) rsync -az features/ "$HOST:robovad/features/" ;;
  data)     rsync -az --progress data/ "$HOST:robovad/data/" ;;
  pull)     for dir in runs features; do
              conflicts=$(rsync -anc --existing --out-format='%n' "$HOST:robovad/$dir/" "$dir/" | grep -v '/$' || true)
              if [ -n "$conflicts" ]; then
                echo "kept the Mac's copy (same name, different content on the instance; rename one to keep both):"
                echo "$conflicts"
              fi
              rsync -az --ignore-existing "$HOST:robovad/$dir/" "$dir/"
            done ;;
  *)        sed -n 2,8p "$0"; exit 1 ;;
esac
echo "sync $1 done"
