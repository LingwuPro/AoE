import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist


class UpdateWindow:
    def __init__(self):
        self.step = 0
        self.start = int(os.environ.get("AOE_PROFILE_START", 20))
        self.count = int(os.environ.get("AOE_PROFILE_UPDATES", 20))
        if self.start < 1 or self.count < 2 or self.count % 2:
            raise ValueError("Use a positive warmup and an even measurement window")
        self.started = None

    def finish_update(self):
        self.step += 1
        if self.step not in (self.start, self.start+self.count):
            return
        torch.cuda.synchronize()
        if self.step == self.start:
            if dist.is_initialized():
                dist.barrier()
            torch.cuda.reset_peak_memory_stats()
            self.started = time.perf_counter()
            return
        seconds = (time.perf_counter()-self.started)/self.count
        peak = torch.cuda.max_memory_allocated()/2**30
        values = torch.tensor([seconds, peak], dtype=torch.float64, device="cuda")
        if dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
            if dist.get_rank() != 0:
                return
        out = Path(os.environ["AOE_PROFILE_OUTPUT"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(updates=self.count, seconds_per_update=values[0].item(),
                                       peak_gib_per_gpu=values[1].item()), indent=2))


window = None


def finish_update():
    global window
    if not os.environ.get("AOE_PROFILE_OUTPUT"):
        return
    if window is None:
        window = UpdateWindow()
    window.finish_update()
