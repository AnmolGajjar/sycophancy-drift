import torch

print("PyTorch version:", torch.__version__)
print("CUDA available: ", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:            ", torch.cuda.get_device_name(0))
    print("Compute cap.:   ", torch.cuda.get_device_capability(0))  # Blackwell -> (12, 0)
    free, total = torch.cuda.mem_get_info()
    print(f"Memory:          {free/1e9:.1f} GB free / {total/1e9:.1f} GB total")

    # A real computation on the GPU: multiply two 4096x4096 matrices
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    c = a @ b
    torch.cuda.synchronize()  # wait until the GPU actually finishes
    print("Matmul OK, result shape:", tuple(c.shape))