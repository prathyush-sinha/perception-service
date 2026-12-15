#!/usr/bin/env bash
# Codespace set-up (runs once): kind + the small Python tools the Phase 8 scripts use.
set -euo pipefail
KIND_VERSION=v0.33.0
curl -sSLo /tmp/kind "https://kind.sigs.k8s.io/dl/${KIND_VERSION}/kind-linux-amd64"
sudo install -m 0755 /tmp/kind /usr/local/bin/kind
pip install --quiet "modal>=1.7,<2" pillow locust
kind version; kubectl version --client | head -1; helm version --short
