"""Small shared timer for the inference pipelines; excludes model loading and saving."""
import time


def measure(fn, device):
    import torch

    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    fn()
    if cuda:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    memory = torch.cuda.max_memory_allocated(device) / 1024**2 if cuda else None
    return dict(seconds=seconds, peak_gpu_memory_mib=memory)


def summarize_benchmark(rows):
    frames = sum(r["frames"] for r in rows)
    seconds = sum(r["seconds"] for r in rows)
    if not frames or not seconds:
        raise ValueError("Empty benchmark")
    peaks = [r["peak_gpu_memory_mib"] for r in rows if r["peak_gpu_memory_mib"] is not None]
    return dict(frames=frames, seconds=seconds, latency_ms_per_frame=1000 * seconds / frames,
                fps=frames / seconds, peak_gpu_memory_mib=max(peaks) if peaks else None)
