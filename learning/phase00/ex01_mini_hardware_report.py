"""Exercise 01: Simplified standalone hardware report for manual study."""

import platform

import psutil
import torch


def main() -> None:
    vm = psutil.virtual_memory()
    print("=== Mini Hardware Report ===")
    print(f"OS           : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python       : {platform.python_version()}")
    print(f"CPU Threads  : {psutil.cpu_count(logical=True)}")
    print(f"RAM Free/Tot : {vm.available / (1024**3):.2f} / {vm.total / (1024**3):.2f} GiB")
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA Ready   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU Name     : {props.name} (Compute {props.major}.{props.minor})")


if __name__ == "__main__":
    main()
