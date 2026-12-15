# Kubernetes (Phase 8, plan doc week 9)

kind + Helm, CPU image. kind has no GPU, so this shows deployment, scaling and rollouts;
live video speed stays on the Modal T4 endpoint (`modal_app/README.md`).
Choices: DECISIONS "Phases 8-10 platform", "Phases 8-10 tools", "Phase 8 step 1 design".

| Where | What runs | Model |
|---|---|---|
| GitHub Codespace (4 cores, `.devcontainer/`) | `scripts/k8s_up.sh --smoke` | real D1 ONNX, fetched from the private Modal Volume |
| GitHub Actions `k8s-e2e.yml` | `scripts/k8s_up.sh --stub --build --smoke` | `stub` backend (public repo: no model files) |
| GitHub Actions `ci.yml` job `helm` | `helm lint` + `kubeconform` | none |

## One-time set-up
1. GitHub > Settings > Codespaces > Secrets: add `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`
   (same values as the repo secrets), with access to this repo.
2. Repo page > Code > Codespaces > "..." > New with options > 4-core. Wait for `post_create.sh`.

## Use
```bash
scripts/k8s_up.sh --smoke          # cluster + model + chart, then /ready, /predict, golden check
kubectl port-forward svc/perception-perception 8080:80   # then curl localhost:8080/version
scripts/k8s_up.sh --down           # delete the cluster
```
Stop the Codespace when done (120 free core-hours a month = 30 h on 4 cores).

## Files
- `deploy/helm/perception/`: Deployment (rolling update, probes, limits, non-root), Service,
  ConfigMap (env vars: backend, CPU threads = CPU limit, stub busy time)
- `deploy/k8s/kind-config.yaml`: one node; mounts the model folder at `/models/d1_s42`
- `scripts/k8s_up.sh`: model download, cluster, image, `helm upgrade --install`, smoke
