#!/usr/bin/env bash
# Download and verify the RecoverBench v1.2.0 data (four archives, pinned to the
# Hugging Face revision tag v1.2.0) / 下载、校验并解包 v1.2.0 数据；无需 huggingface-cli。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${PYTHON:-python}" "$SCRIPT_DIR/download_data.py" "$@"
