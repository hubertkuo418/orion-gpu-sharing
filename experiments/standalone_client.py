"""Stand-alone client processes for the process-level baselines (no Orion interception).

  * MPS          : run the HP and BE processes with an MPS control daemon active
  * time-slicing : run them without MPS (the GPU's default inter-process time slicing)

The HP client replicates Orion's open-loop client (benchmark_suite/train_imagenet.py): Poisson
arrivals with the same seed, latency = completion time - scheduled arrival time (includes queueing).
The BE client trains until the HP client writes a stop file. Output JSON uses Orion's format.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torchvision import models

p = argparse.ArgumentParser()
p.add_argument("--role", choices=["hp", "be"], required=True)
p.add_argument("--model", required=True)
p.add_argument("--batchsize", type=int, required=True)
p.add_argument("--num_iters", type=int, default=1000)
p.add_argument("--rps", type=float, default=40)
p.add_argument("--out", required=True)
p.add_argument("--stop_file", required=True)
p.add_argument("--ready_file", required=True)
a = p.parse_args()

np.random.seed(42)
torch.manual_seed(42)
torch.cuda.set_device(0)
model = models.__dict__[a.model](num_classes=1000).cuda()
data = torch.rand([a.batchsize, 3, 224, 224]).cuda()
target = torch.ones([a.batchsize], dtype=torch.long).cuda()

if a.role == "be":
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    crit = torch.nn.CrossEntropyLoss().cuda()

    def step():
        opt.zero_grad()
        crit(model(data), target).backward()
        opt.step()
        torch.cuda.synchronize()

    for _ in range(10):
        step()
    open(a.ready_file, "w").close()
    n, start = 0, time.time()
    while not os.path.exists(a.stop_file):
        step()
        n += 1
    total = time.time() - start
    json.dump({"throughput": n / total}, open(a.out, "w"))
else:
    model.eval()
    sleep_times = np.random.exponential(scale=1 / a.rps, size=a.num_iters)

    def infer():
        with torch.no_grad():
            model(data)
        torch.cuda.synchronize()

    for _ in range(10):
        infer()
    # wait for the BE process to be in its steady state
    while not os.path.exists(a.ready_file):
        time.sleep(0.01)
    timings = []
    next_startup = time.time()
    start = time.time()
    for i in range(10, a.num_iters):
        while time.time() < next_startup:
            time.sleep(0.001)
        infer()
        timings.append(time.time() - next_startup)
        next_startup += sleep_times[i]
    total = time.time() - start
    open(a.stop_file, "w").close()
    t = np.sort(np.asarray(timings))
    json.dump({
        "p50_latency": float(np.percentile(t, 50) * 1000),
        "p95_latency": float(np.percentile(t, 95) * 1000),
        "p99_latency": float(np.percentile(t, 99) * 1000),
        "throughput": len(timings) / total,
    }, open(a.out, "w"))
