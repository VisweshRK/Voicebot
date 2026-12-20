import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("CPU:", platform.processor() or os.getenv("PROCESSOR_IDENTIFIER") or platform.machine() or "model unavailable", "logical cores:", os.cpu_count())
    try:
        import psutil
        print("RAM GiB:", round(psutil.virtual_memory().total / 2**30, 1))
    except ImportError:
        print("RAM: unavailable (install psutil)")
    try:
        import torch
        print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")
        print("Recommended dtype:", "float16 on CUDA" if torch.cuda.is_available() else "float32 on CPU")
    except ImportError:
        print("GPU: torch unavailable; use float32 on CPU")
        if shutil.which("nvidia-smi"):
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            print("NVIDIA GPU:", gpu.stdout.strip() or "unavailable")
    print("Python:", platform.python_version())
    print("ffmpeg:", shutil.which("ffmpeg") or "missing")
    print("Free disk GiB:", round(shutil.disk_usage(Path(__file__).resolve().parent).free / 2**30, 1))

if __name__ == "__main__":
    main()
