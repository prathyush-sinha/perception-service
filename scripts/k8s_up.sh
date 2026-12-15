#!/usr/bin/env bash
# Phase 8, step 1: kind cluster + Helm release of perception-service, one command.
# Runs in the Codespace (.devcontainer) and in .github/workflows/k8s-e2e.yml. Not on Windows.
#
#   scripts/k8s_up.sh                 real D1 model (from the private Modal Volume), GHCR image
#   scripts/k8s_up.sh --stub          no model files (stub backend)
#   scripts/k8s_up.sh --build         build the CPU image from this checkout, load it into kind
#   scripts/k8s_up.sh --smoke         after install: /ready, /version, /predict, golden check
#   scripts/k8s_up.sh --down          delete the cluster
#
# Env: MODEL_HOME (default ~/.perception; model + golden frames go here, never in the repo),
#      IMAGE_TAG (default: 12-char SHA of the last commit that changed the image),
#      MODAL_TOKEN_ID / MODAL_TOKEN_SECRET (Codespaces secrets; only for the real model).
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=perception; RELEASE=perception; NS=default
REPO=ghcr.io/prathyush-sinha/perception-service-cpu
GOLDEN_VOLUME=perception-serving
GOLDEN_ASSET=golden_ci/golden-ci-d1-v1.tar.gz
GOLDEN_EXPECTED=tests/golden/expected_d1_v1.json
MODEL_HOME=${MODEL_HOME:-$HOME/.perception}
STUB=0; BUILD=0; SMOKE=0
for a in "$@"; do case $a in
  --stub) STUB=1 ;; --build) BUILD=1 ;; --smoke) SMOKE=1 ;;
  --down) kind delete cluster --name "$CLUSTER"; exit 0 ;;
  *) echo "unknown option $a"; exit 2 ;; esac; done
say() { echo "== $*"; }

# 1. model files (real backend only), from the same private Modal Volume as CI
mkdir -p "$MODEL_HOME/model" "$MODEL_HOME/frames"
if [ "$STUB" = 0 ] && [ ! -f "$MODEL_HOME/model/d1_s42_fp32.onnx" ]; then
  say "getting the D1 model + golden frames from Modal Volume $GOLDEN_VOLUME"
  [ -n "${MODAL_TOKEN_ID:-}" ] || { echo "MODAL_TOKEN_ID not set (add it as a Codespaces secret) or use --stub"; exit 1; }
  command -v modal >/dev/null || pip install --quiet "modal>=1.7,<2"
  modal volume get --force "$GOLDEN_VOLUME" "$GOLDEN_ASSET" "$MODEL_HOME/asset.tar.gz"
  tar -xzf "$MODEL_HOME/asset.tar.gz" -C "$MODEL_HOME" && rm "$MODEL_HOME/asset.tar.gz"
fi

# 2. cluster
if ! kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  say "creating kind cluster $CLUSTER"
  sed "s|__MODEL_DIR__|$MODEL_HOME/model|" deploy/k8s/kind-config.yaml > /tmp/kind-config.yaml
  kind create cluster --config /tmp/kind-config.yaml --wait 120s
fi
kubectl config use-context "kind-$CLUSTER" >/dev/null

# 3. image: local build, or the GHCR image for the last commit that changed it
if [ "$BUILD" = 1 ]; then
  IMAGE_TAG=${IMAGE_TAG:-local-$(git rev-parse --short=12 HEAD)}
  REPO=perception-service-cpu
  say "building $REPO:$IMAGE_TAG"
  docker build -f deploy/docker/Dockerfile.cpu --build-arg GIT_COMMIT="$(git rev-parse HEAD)" \
    -t "$REPO:$IMAGE_TAG" .
  kind load docker-image "$REPO:$IMAGE_TAG" --name "$CLUSTER"
else
  IMAGE_TAG=${IMAGE_TAG:-$(git log -1 --format=%H -- src configs/serve deploy/docker .dockerignore \
    tests/golden .github/workflows/docker-cpu.yml | cut -c1-12)}
fi

# 4. release
BACKEND=real; [ "$STUB" = 1 ] && BACKEND=stub
say "helm upgrade --install $RELEASE ($BACKEND, $REPO:$IMAGE_TAG)"
helm upgrade --install "$RELEASE" deploy/helm/perception -n "$NS" \
  --set image.repository="$REPO" --set image.tag="$IMAGE_TAG" --set backend="$BACKEND" \
  --wait --timeout 10m
kubectl get pods -l app.kubernetes.io/instance="$RELEASE" -o wide

[ "$SMOKE" = 1 ] || exit 0

# 5. smoke: through the Service (port-forward), then the golden check inside a pod
fail() { echo "FAIL: $*"; exit 1; }
SVC="$RELEASE-perception"
kubectl port-forward "svc/$SVC" 18080:80 >/tmp/pf.log 2>&1 &
PF=$!; trap 'kill $PF 2>/dev/null || true' EXIT
for _ in $(seq 30); do curl -sf localhost:18080/health >/dev/null && break; sleep 1; done
curl -sf localhost:18080/ready >/dev/null || fail "/ready not 200: $(curl -s localhost:18080/ready)"
echo "PASS /ready 200"
echo "PASS /version: $(curl -sf localhost:18080/version | head -c 160)"
FRAME=$(ls "$MODEL_HOME"/frames/*.jpg 2>/dev/null | head -1 || true)
POD=$(kubectl get pod -l app.kubernetes.io/instance="$RELEASE" -o jsonpath='{.items[0].metadata.name}')
if [ -z "$FRAME" ]; then
  # no golden frames (stub run): make a grey JPEG with the image's own Pillow
  kubectl exec "$POD" -- python -c "import io, sys; from PIL import Image; b = io.BytesIO(); \
Image.new('RGB', (1280, 720), (90, 90, 90)).save(b, 'JPEG'); sys.stdout.buffer.write(b.getvalue())" \
    > /tmp/grey.jpg
  FRAME=/tmp/grey.jpg
fi
BODY=$(curl -sf -H 'Content-Type: image/jpeg' --data-binary "@$FRAME" "localhost:18080/predict?min_confidence=0") \
  || fail "/predict failed"
echo "$BODY" | grep -q '"objects":' || fail "/predict has no objects list"
echo "PASS /predict: $(echo "$BODY" | head -c 200)"
if [ "$BACKEND" = real ]; then
  kubectl exec "$POD" -- mkdir -p /tmp/golden
  kubectl cp "$MODEL_HOME/frames" "$POD:/tmp/golden/frames"
  kubectl cp "$GOLDEN_EXPECTED" "$POD:/tmp/golden/expected.json"
  kubectl exec "$POD" -- python -m perception.serve.golden check \
    --frames /tmp/golden/frames --expected /tmp/golden/expected.json || fail "golden check"
  echo "PASS golden check inside the pod"
fi
echo "K8S SMOKE OK"
