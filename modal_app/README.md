# Run a Phase 3 ablation on Modal

Same run as `notebooks/11_ablation.ipynb` on Colab: same code, same Google Drive folders, same Neon
MLflow database, same handoff files. Use it when Colab has no GPU for you.

> Note: these runners read and write a private Google Drive folder through rclone. That folder is not
> public, so they will not run from a fresh clone without your own copy of the data (see the main README,
> "Licence and data").

| Step | Where | What |
|---|---|---|
| 1 sync in | Modal CPU | rclone copies the needed Drive files into the Modal Volume `perception-service-drive` |
| 2 train | Modal GPU × 2 | seeds 42 and 43 in parallel (`python -m perception.train.run`), resumable |
| 3 summary | Modal CPU (16 cores) | `perception.eval.ablation_summary`: results.csv, bootstrap, verdict, MLflow tags |
| 4 sync out | Modal CPU | rclone copies new runs, MLflow artifacts, results.csv and `handoff/` back to Drive |

The Volume is mounted at `/content/drive/MyDrive/perception-service`, the same path as on Colab,
so no config changes are needed.

## One-time setup (Windows PowerShell, repo root)

1. **Modal CLI** (you already have `modal-env`):
   ```powershell
   .\modal-env\Scripts\Activate.ps1
   modal profile current      # shows your workspace; if not logged in: modal setup
   ```
2. **rclone** (copies files between Drive and Modal):
   ```powershell
   winget install Rclone.Rclone        # then open a new PowerShell window
   rclone config
   ```
   Answers: `n` (new remote) → name `gdrive` → storage `drive` → client_id and client_secret: Enter
   (empty) → scope `1` (full access) → service_account_file: Enter → advanced config `n` → auto
   config `y` → a browser opens: sign in with the Google account whose **My Drive** holds
   `perception-service` → shared drive `n` → `y` (keep).
   Check: `rclone lsf gdrive:perception-service/data/images` must list `images_subset.zip`.
   (If the folder is only a shortcut in this account, sign in with the account that owns it.)
3. **Modal secret** (asks for `NEON_MLFLOW_URL`, the same value as the Colab secret):
   ```powershell
   python modal_app/make_secret.py --remote gdrive:perception-service
   ```
   The secret holds your rclone token, which can read and write your whole Drive. Keep the Modal
   workspace private. To revoke it: Google Account → Security → Third-party access → rclone.

## Run A1

```powershell
.\modal-env\Scripts\Activate.ps1
git status                                  # commit first: the run records the git commit
modal run --detach modal_app/ablation.py    # A1 = a1_size, seeds 42 and 43, on L4
```

- Other GPU: `$env:MODAL_GPU = "A100"` before `modal run`.
- `--detach`: you can close the laptop. Follow the logs in the Modal dashboard (app
  `perception-ablation`).
- Re-running is safe: finished seeds are skipped, an unfinished seed resumes from `last.ckpt`,
  and the bootstrap result is reused.
- Time (estimate): ~10 min sync in, ~2.5–3 h training (both seeds at once), ~15 min summary.

## Run A2 (rare-class RFS, t = 0.2)

```powershell
modal run --detach modal_app/ablation.py --experiment a2_rfs --seeds 42,43
```
Trains at 960×540 like B1, so ~1.5–2 h (estimate). Handoff in `handoff/phase3/a2_rfs/`.

## Run A3 (GIoU ROI box loss, weight 10)

```powershell
modal run --detach modal_app/ablation.py --experiment a3_giou --seeds 42,43
```
Trains at 960×540 like B1, so ~2 h (A2 took 1.97 h per seed on L4). Handoff in `handoff/phase3/a3_giou/`.

## Run B2 (Phase 3 step 5: final model, test used once)

B2 = the A1 recipe (the only Phase 3 gain). A1 seeds 42 and 43 are reused (finished seeds are
skipped); only seed 44 trains. Then `a1_size_s42` is scored on test **once** and compared with B1
on test (200-resample paired bootstrap), and Platt is refit on its val predictions.

```powershell
modal run --detach modal_app/ablation.py --experiment a1_size --seeds 42,43,44 --final-test
```
Time (estimate): ~10 min sync, ~3 h for seed 44 (1280×720), ~10 min test predictions,
~30–60 min test bootstrap. Handoff: `handoff/phase3/a1_size/` (3-seed summary) and
`handoff/phase3/b2/` (`b2_test_report.json`, `figures/b2_test_reliability.png`).
Re-running never predicts on test again (saved predictions and bootstrap results are reused).

## Run the Ray Tune demo (Phase 3 step 6, trends only)

8 trials of lr × weight decay on a shrunk budget (2 epochs, 960×540, 3,000 train / 1,000 val images,
`configs/experiment/tune_demo.yaml`). Trial 1 = the defaults (lr 0.01, wd 1e-4). One L4, trials one
after another. A re-run skips finished trials.

```powershell
modal run --detach modal_app/ablation.py --tune-demo                  # 8 trials
modal run --detach modal_app/ablation.py --tune-demo --num-samples 6  # fewer
```
Time (estimate): ~10 min sync, ~2–3 h sweep. The first run also builds a new image (Ray added, a few
min). Handoff: `handoff/phase3/tune_demo/` (`tune_demo_results.csv`, `tune_demo_summary.json`).

## When it is done

On Drive, exactly as after the Colab notebook:
`runs/a1_size_s42/`, `runs/a1_size_s43/`, `mlflow-artifacts/`, `experiments/results.csv`,
`handoff/phase3/a1_size/` (`results.csv`, `a1_size_report.csv`, `a1_size_summary.json`).
Then do notebook section 8 (copy the handoff files to the laptop).

## If something fails

| Message | Fix |
|---|---|
| `Secret 'perception-service' not found` | Setup step 3 |
| `not found on Drive (...)` | Wrong `--remote` in step 3, or a file is missing on Drive |
| `md5 does not match dvc.lock` | The DVC store on Drive is not the version in `dvc.lock` |
| A seed fails | Run the same command again; finished parts are reused |

# Serve the model on a Modal T4 (Phase 6, step 5)

`modal_app/serve.py`: the FastAPI service in the real GPU image (`deploy/docker/Dockerfile.gpu`)
on one T4. Volume `perception-serving` (at `/models`) holds the registry bundle
(`perception-d1@production`), the TensorRT engine cache, the COCO weights and a golden clip.

## One-time setup

1. The secret `perception-service` from above (rclone + Neon) is reused.
2. **Proxy auth token** (keeps strangers off your GPU): Modal dashboard → Settings →
   Proxy Auth Tokens → New token. Copy the token ID (`wk-...`) and secret (`ws-...`), then:
   ```powershell
   .\modal-env\Scripts\Activate.ps1
   modal secret create perception-serve-auth MODAL_KEY=wk-... MODAL_SECRET=ws-...
   ```
   Every request needs the headers `Modal-Key` and `Modal-Secret` (the `check` step and Locust
   read them from this secret).

## Run (repo root, after committing)

```powershell
modal run modal_app/serve.py --step setup    # CPU, ~10 min: bundle + golden clip into the Volume
modal run modal_app/serve.py --step warm     # T4, ~10 min first time: GPU image build + TensorRT engine
modal deploy modal_app/serve.py              # prints the endpoint URL (stable)
modal run modal_app/serve.py --step check    # ~5 min: writes reports/serve_check.json
```

- The endpoint starts on the first request (~1-2 min cold start) and stops after 5 idle minutes,
  so it costs nothing while unused. To remove it: `modal app stop perception-serve`.
- Re-running `setup` is safe: it copies the bundle again only when the `production` version
  changes, and keeps the golden clip.
- Try it by hand (PowerShell): `curl.exe -H "Modal-Key: wk-..." -H "Modal-Secret: ws-..." <URL>/version`

## Load test with Locust (Phase 6, step 6)

```powershell
modal run modal_app/serve.py --step load     # ~25 min: REST 1/2/4/8 users, then 1/2/4/8 streams at 5 FPS
```

Locust runs headless in a Modal CPU container (`deploy/load/locustfile.py`), 2 min per level,
against the deployed endpoint (1 T4). Output: `reports/load_test.json` (one row per level) and
`reports/locust/` (Locust CSV + HTML per level). Smaller run: `--modes stream --levels 1,4 --run-s 60`.

## Golden outputs for the CI gate (Phase 6, step 7)

    modal run modal_app/serve.py --step golden

Runs in the CPU serving image (built on Modal from `deploy/docker/Dockerfile.cpu`, same as CI),
4 CPUs, a few minutes. Uses the bundle and golden clip already in the Volume (`--step setup`).
Writes `tests/golden/expected_d1_v1.json` (commit it) and keeps the CI asset
(`golden_ci/golden-ci-d1-v1.tar.gz`: model + 10 frames) in the Volume, where CI downloads it
with a Modal token (GitHub secrets; the repo is public, so the asset never goes to GitHub).
It also runs the check a second time and fails if the two runs differ.

# Airflow retrain pipeline + promotion gate (Phase 7)

`modal_app/pipeline_airflow.py` runs Airflow 3.4.1 in a Modal CPU container (`dag.test()`, metadata db on Neon
`airflow`). Each DAG task calls a Modal function: L4 train, T4 evaluate, CPU gate. Nothing stays deployed.

## One-time setup

Run `python modal_app/make_secret.py` again: it also asks for `NEON_AIRFLOW_URL` (a Neon database named `airflow`)
and `AIRFLOW_ADMIN_PASSWORD` (UI login, user `admin`).

## Run (repo root, `modal-env` venv, after committing)

| Step | Command | What |
|---|---|---|
| smoke | `modal run modal_app/pipeline_airflow.py --step smoke` | tiny DAG; checks Airflow, Neon and the Modal hook |
| dryrun | `modal run modal_app/pipeline_airflow.py --step dryrun --seed 43` | sync_in → validate → evaluate → gate on an existing run; no training, registry untouched |
| pipeline | `modal run --detach modal_app/pipeline_airflow.py --step pipeline --seed 44` | full DAG: validate → train → evaluate → register (`candidate`) → gate → sync_out (~4.5 h) |
| status | `modal run modal_app/pipeline_airflow.py --step status` | registry versions + aliases + gate tags, DAG runs and task states (read only) |
| ui | `modal run modal_app/pipeline_airflow.py --step ui --minutes 30` | Airflow UI as a temporary Modal URL (login `admin`) |

The gate rule is in `configs/gate.yaml` (DECISIONS "Promotion gate rule", "Gate rule change"). The gate report
is written to Drive `handoff/phase7/<run>/gate_v<version>.json`. Every step skips finished work, so re-running
`--step pipeline` after a failure resumes.
