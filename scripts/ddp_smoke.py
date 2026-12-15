"""Check that both Kaggle T4s work together under accelerate (DDP + fp16).

    accelerate launch --config_file configs/accelerate/kaggle_2xt4.yaml scripts/ddp_smoke.py

Trains a tiny model on random data for a few steps and checks that gradients are synced
(all processes end with identical weights).
"""

from __future__ import annotations

import torch
from accelerate import Accelerator


def main() -> None:
    accelerator = Accelerator()
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 7))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model, opt = accelerator.prepare(model, opt)

    torch.manual_seed(1 + accelerator.process_index)  # different data per process
    for _ in range(20):
        x = torch.randn(16, 32, device=accelerator.device)
        y = torch.randint(0, 7, (16,), device=accelerator.device)
        with accelerator.autocast():
            loss = torch.nn.functional.cross_entropy(model(x), y)
        accelerator.backward(loss)
        opt.step()
        opt.zero_grad()

    checksum = sum(p.detach().float().sum() for p in model.parameters())
    all_sums = accelerator.gather(checksum.reshape(1))
    in_sync = torch.allclose(all_sums, all_sums[0].expand_as(all_sums), atol=1e-4)
    accelerator.print(
        f"processes={accelerator.num_processes} device={accelerator.device} "
        f"mixed_precision={accelerator.mixed_precision} weights_in_sync={bool(in_sync)}"
    )
    if not in_sync:
        accelerator.end_training()
        raise SystemExit("DDP check FAILED: weights differ between processes")
    accelerator.print("DDP SMOKE TEST: OK")
    accelerator.end_training()  # cleanly destroys the NCCL process group


if __name__ == "__main__":
    main()
