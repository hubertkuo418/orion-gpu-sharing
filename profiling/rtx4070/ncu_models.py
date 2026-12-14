"""Run one model iteration inside a cudaProfilerStart/Stop range, for Nsight Compute.

This is the input for the ORIGINAL Orion profiling method (ncu counters -> roofline class,
occupancy -> SM need, gpu time -> duration). It runs plain PyTorch (no Orion interception),
so the kernel sequence is the same one Orion's interceptor sees.
"""
import argparse
import torch
from torchvision import models

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--batchsize", type=int, required=True)
p.add_argument("--train", action="store_true")
p.add_argument("--warmup", type=int, default=5)
a = p.parse_args()

torch.manual_seed(42)
torch.cuda.set_device(0)
model = models.__dict__[a.model](num_classes=1000).cuda()
data = torch.rand([a.batchsize, 3, 224, 224]).cuda()
target = torch.ones([a.batchsize], dtype=torch.long).cuda()
if a.train:
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    crit = torch.nn.CrossEntropyLoss().cuda()
else:
    model.eval()


def step():
    if a.train:
        opt.zero_grad()
        loss = crit(model(data), target)
        loss.backward()
        opt.step()
    else:
        with torch.no_grad():
            model(data)


for _ in range(a.warmup):
    step()
torch.cuda.synchronize()
torch.cuda.profiler.cudart().cudaProfilerStart()
step()
torch.cuda.synchronize()
torch.cuda.profiler.cudart().cudaProfilerStop()
