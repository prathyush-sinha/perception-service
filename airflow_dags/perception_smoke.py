"""Smoke DAG (Phase 7 step 2): proves Airflow on Modal works end to end.

hello (runs in the Airflow container) -> remote_ping (a separate Modal CPU container).
Run: `modal run modal_app/pipeline_airflow.py --step smoke`.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import dag, task


@dag(dag_id="perception_smoke", schedule=None, catchup=False,
     start_date=pendulum.datetime(2026, 12, 1, tz="UTC"), tags=["perception", "phase7"])
def perception_smoke():
    @task
    def hello() -> dict:
        import platform

        return {"airflow_host": platform.node()}

    @task
    def remote_ping(info: dict) -> dict:
        from perception.pipeline import hooks

        return hooks.call("ping", info)

    remote_ping(hello())


smoke_dag = perception_smoke()
