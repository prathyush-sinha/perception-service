"""The Phase 7 pipeline (plan doc week 8; DECISIONS.md "Phase 7 step 3 design").

    sync_in -> validate -> train -> evaluate -> register -> gate -> sync_out

Each task names a step; the Modal app that runs the DAG (`modal_app/pipeline_airflow.py`)
runs it on the right hardware (validate CPU, train L4, evaluate T4, gate 16 CPUs).
A failing data check stops the run before training. `sync_out` runs even after a failure,
so whatever was made reaches Google Drive.

Params (override with the run conf): experiment, seed, git_sha.
Run: `modal run --detach modal_app/pipeline_airflow.py --step pipeline --seed 44`.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import dag, get_current_context, task


def _p() -> tuple[str, int]:
    p = get_current_context()["params"]
    return str(p["experiment"]), int(p["seed"])


def _call(name: str, *args):
    from perception.pipeline import hooks

    return hooks.call(name, *args)


@dag(dag_id="perception_pipeline", schedule=None, catchup=False,
     start_date=pendulum.datetime(2026, 12, 1, tz="UTC"), tags=["perception", "phase7"],
     params={"experiment": "d1_depth", "seed": 44, "git_sha": "unknown"},
     doc_md=__doc__)
def perception_pipeline():
    @task
    def sync_in() -> dict:
        return _call("sync_in", *_p())

    @task
    def validate(_: dict) -> dict:
        return _call("validate")

    @task
    def train(_: dict) -> dict:
        return _call("train", *_p())

    @task
    def evaluate(_: dict) -> dict:
        return _call("evaluate", *_p())

    @task
    def register(_: dict) -> dict:
        git_sha = str(get_current_context()["params"]["git_sha"])
        return _call("register", *_p(), git_sha)

    @task
    def gate(reg: dict) -> dict:
        report = _call("gate", *_p(), str(reg["version"]))
        return {k: report.get(k) for k in ("candidate_version", "decision", "reason", "applied")}

    @task(trigger_rule="all_done")
    def sync_out() -> dict:
        return _call("sync_out", *_p())

    # sync_out takes no input, so it also runs when an earlier task failed
    gate(register(evaluate(train(validate(sync_in()))))) >> sync_out()


pipeline_dag = perception_pipeline()
