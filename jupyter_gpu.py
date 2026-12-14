
import os
import secrets
import subprocess

import modal

app = modal.App("jupyter-lab")

image = (
    modal.Image.debian_slim()
    .pip_install("jupyterlab", "torch", "torchvision")
)

@app.function(
    image=image,
    gpu="L4",
    timeout=3600
)
def launch_jupyter():

    token = secrets.token_urlsafe(24)

    with modal.forward(8888) as tunnel:

        print(
            "JupyterLab URL:",
            tunnel.url + "/?token=" + token
        )

        subprocess.run(
            [
                "jupyter", "lab",
                "--no-browser",
                "--allow-root",
                "--ip=0.0.0.0",
                "--port=8888",
            ],
            env={
                **os.environ,
                "JUPYTER_TOKEN": token
            },
            check=True
        )

@app.local_entrypoint()
def main():
    launch_jupyter.remote()
