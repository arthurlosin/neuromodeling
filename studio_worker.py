"""Вычислительный процесс. GUI не импортирует PyTorch, VTK и Open CASCADE."""

import json
import os
import sys
import traceback
import multiprocessing
from parts.studio import process


def run():
    for line in sys.stdin:
        try:
            job = json.loads(line)
            if job["op"] in ("run", "inspect", "import", "generate", "classify"):
                import torch

                threads = job.get("params", {}).get("threads") or min(os.cpu_count() or 1, 6)
                torch.set_num_threads(threads)
            reply = {"ok": True, "data": process(job)}
            message = json.dumps(reply, allow_nan=False)
        except Exception as exc:
            traceback.print_exc()
            message = json.dumps({"ok": False, "error": str(exc) or type(exc).__name__})
        print("\n@STUDIO " + message, flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run()
