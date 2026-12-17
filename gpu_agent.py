#!/usr/bin/env python3
"""Tiny HTTP agent that exposes local NVIDIA GPU stats for the training dashboard.

Run on each worker node:
  python3 gpu_agent.py --host 0.0.0.0 --port 8767
"""
import argparse
import json
import os
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def get_host():
    """Host RAM/swap/load snapshot for the dashboard's per-node bars."""
    try:
        mem = {}
        with open("/proc/meminfo") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    mem[parts[0].rstrip(":")] = int(parts[1])  # KiB
        load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
        return {
            "ram_total_mb": mem.get("MemTotal", 0) // 1024,
            "ram_avail_mb": mem.get("MemAvailable", 0) // 1024,
            "swap_total_mb": mem.get("SwapTotal", 0) // 1024,
            "swap_used_mb": (mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) // 1024,
            "load1": round(load1, 2),
            "cpus": os.cpu_count() or 0,
        }
    except Exception:
        return {}


def get_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=2
        )
    except Exception as e:
        # Fallback (e.g. NVML driver/library mismatch after a driver upgrade without reboot):
        # report name + memory via torch; util/temp/power unavailable without NVML.
        try:
            import torch

            if torch.cuda.is_available():
                gpus = []
                for i in range(torch.cuda.device_count()):
                    free, total = torch.cuda.mem_get_info(i)
                    gpus.append({
                        "index": str(i),
                        "name": torch.cuda.get_device_name(i),
                        "util": "n/a",
                        "memory": f"{(total - free) // 1048576}/{total // 1048576} MiB",
                        "temp": "n/a",
                        "power": "n/a",
                    })
                if gpus:
                    return {"ok": True, "gpus": gpus, "source": "torch-fallback"}
        except Exception:
            pass
        return {"ok": False, "error": str(e), "gpus": []}
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            idx, name, util, mem_used, mem_total, temp = parts[:6]
            power = parts[6].strip() if len(parts) > 6 else ""
            gpus.append({
                "index": idx,
                "name": name,
                "util": f"{util}%",
                "memory": f"{mem_used}/{mem_total} MiB",
                "temp": f"{temp}C",
                "power": f"{power}W" if power else "",
            })
    return {"ok": True, "gpus": gpus}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/api/gpu", "/gpu", "/"):
            payload = get_gpus()
            payload["host"] = get_host()
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *args):
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8767)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[gpu-agent] serving on http://{args.host}:{args.port}/api/gpu")
    server.serve_forever()


if __name__ == "__main__":
    main()
