
import modal

app = modal.App("gpu-demo")

image = (
    modal.Image.debian_slim()
    .pip_install("torch")
)

@app.function(
    image=image,
    gpu="L4",
    timeout=300
)
def test_gpu():

    import time

    import torch

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3, 2
        ),
        "GB"
    )

    x = torch.randn(32, 3, 224, 224, device="cuda")

    start = time.time()

    for _ in range(100):
        y = x * 2

    torch.cuda.synchronize()

    print("Output shape:", y.shape)
    print("Execution time:", time.time() - start)

@app.local_entrypoint()
def main():
    test_gpu.remote()
