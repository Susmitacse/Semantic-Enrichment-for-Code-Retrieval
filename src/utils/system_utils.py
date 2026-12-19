import subprocess
from typing import Any, Dict

try:
    import psutil  # type: ignore
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False


def get_system_snapshot() -> Dict[str, Any]:
    snapshot: Dict[str, Any] = {}

    if HAS_PSUTIL:
        vm = psutil.virtual_memory()
        snapshot["cpu_percent"] = psutil.cpu_percent(interval=0.2)
        snapshot["ram_percent"] = vm.percent
        snapshot["ram_used_gb"] = round(vm.used / (1024 ** 3), 3)
        snapshot["ram_total_gb"] = round(vm.total / (1024 ** 3), 3)

    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
        output = subprocess.check_output(cmd, text=True).strip()

        if output:
            gpus = []

            for line in output.splitlines():
                name, util, mem_used, mem_total = [item.strip() for item in line.split(",")]
                gpus.append(
                    {
                        "name": name,
                        "util_percent": float(util),
                        "mem_used_mb": float(mem_used),
                        "mem_total_mb": float(mem_total),
                    }
                )

            snapshot["gpus"] = gpus

    except Exception:
        pass

    return snapshot
