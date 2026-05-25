#!/usr/bin/env bash
set -euo pipefail

HOST="${1:?usage: scripts/deploy.sh ec2-user@host}"
APP_DIR="${APP_DIR:-/home/ec2-user/spy-momentum-bot}"
SERVICE_NAME="${SERVICE_NAME:-spy-bot}"

ssh "$HOST" "cd '$APP_DIR' && git pull --ff-only && sudo systemctl restart '$SERVICE_NAME'"
