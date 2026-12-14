#!/usr/bin/env bash
# Smoke test of a serving image (Phase 6, step 4). Used by .github/workflows/docker-cpu.yml.
#   deploy/docker/smoke.sh IMAGE                 no model: /health 200, /ready 503 (model missing)
#   deploy/docker/smoke.sh IMAGE MODEL_DIR IMG   model mounted: /ready 200, /predict on IMG works
set -euo pipefail
IMAGE=$1; MODEL_DIR=${2:-}; TEST_IMG=${3:-}
PORT=${PORT:-8000}; NAME=perception-smoke-$$; WAIT_S=${WAIT_S:-180}
MOUNT=(); [ -n "$MODEL_DIR" ] && MOUNT=(-v "$(cd "$MODEL_DIR" && pwd):/models/d1_s42:ro")

cleanup() { echo "--- container log (last 30 lines)"; docker logs "$NAME" 2>&1 | tail -30 || true;
            docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT
fail() { echo "FAIL: $*"; exit 1; }
code() { curl -s -o /tmp/smoke_body -w '%{http_code}' "$@" || true; }

docker run -d --name "$NAME" -p "$PORT:8000" "${MOUNT[@]}" "$IMAGE" >/dev/null
for _ in $(seq 60); do [ "$(code "localhost:$PORT/health")" = 200 ] && break; sleep 1; done
[ "$(code "localhost:$PORT/health")" = 200 ] || fail "/health not 200"
echo "PASS /health 200"

if [ -z "$MODEL_DIR" ]; then
  for _ in $(seq 30); do grep -q '"error":"' /tmp/smoke_body 2>/dev/null && break
                         code "localhost:$PORT/ready" >/dev/null; sleep 1; done
  [ "$(code "localhost:$PORT/ready")" = 503 ] || fail "/ready should be 503 without a model"
  grep -q 'd1_s42_fp32.onnx' /tmp/smoke_body || fail "/ready error should name the missing model file: $(cat /tmp/smoke_body)"
  echo "PASS /ready 503, error names the missing model file"
else
  for _ in $(seq "$WAIT_S"); do [ "$(code "localhost:$PORT/ready")" = 200 ] && break; sleep 1; done
  [ "$(code "localhost:$PORT/ready")" = 200 ] || fail "/ready not 200 after ${WAIT_S} s: $(cat /tmp/smoke_body)"
  echo "PASS /ready 200"
  [ "$(code -H 'Content-Type: image/jpeg' --data-binary "@$TEST_IMG" "localhost:$PORT/predict?min_confidence=0")" = 200 ] \
    || fail "/predict not 200: $(cat /tmp/smoke_body)"
  grep -q '"objects":' /tmp/smoke_body || fail "/predict body has no objects list"
  echo "PASS /predict 200: $(head -c 200 /tmp/smoke_body)"
fi

[ "$(code "localhost:$PORT/version")" = 200 ] || fail "/version not 200"
if [ -n "${EXPECT_COMMIT:-}" ]; then
  grep -q "\"git_commit\":\"$EXPECT_COMMIT\"" /tmp/smoke_body || fail "/version git_commit != $EXPECT_COMMIT"
fi
echo "PASS /version: $(head -c 160 /tmp/smoke_body)"
[ "$(docker inspect -f '{{.Config.User}}' "$NAME")" != "" ] || fail "container runs as root"
echo "PASS runs as non-root user"
echo "SMOKE OK"
