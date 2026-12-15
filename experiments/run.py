"""Experiment driver for the RTX 4070 reproduction of Orion and our improvements.

Workload = (best-effort training job, high-priority inference job), as in the paper's Fig. 7.
Client 0 = BE (training, closed loop), client 1 = HP (inference, Poisson arrivals at --rps).

Systems
  ideal        HP alone (through Orion's interceptor, like the paper's "ideal")
  be_alone     BE alone (to normalise BE throughput)
  temporal     Orion's sequential policy = temporal sharing (one client at a time)
  streams      Orion interceptor, HP on high-priority stream, BE always submitted (no checks)
  timeslice    two separate processes, no MPS (GPU default time slicing)
  mps          two separate processes under an MPS daemon
  reef         Orion's REEF re-implementation (--reef_depth)
  orion        Orion, profiles from Nsight Compute (original method)       [--profile_set ncu]
  orion_lite   Orion, profiles from our root-free generator (Improvement B)
  orion_adapt  Orion + SLO-driven adaptive BE budget (Improvement A)

Example
  python experiments/run.py --systems ideal,temporal,streams --tag main --reps 3
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time

from paths import results_dir

ORION = os.path.expanduser("~/orion")
PY = f"{ORION}/venv/bin/python"
KDIR = f"{ORION}/benchmarking/model_kernels"
NV = None
for root, dirs, _ in os.walk(f"{ORION}/venv/lib"):
    if root.endswith("site-packages/nvidia"):
        NV = root
        break
PRELOAD = ":".join([
    f"{ORION}/src/cuda_capture/libinttemp.so",
    f"{NV}/cudnn/lib/libcudnn.so.9",
    f"{NV}/cublas/lib/libcublasLt.so.12",
    f"{NV}/cublas/lib/libcublas.so.12",
])

MODELS = {
    # key: (torchvision arch, batch size, train?, profile file stem)
    "rnet_inf": ("resnet50", 4, False, "resnet50_4_fwd"),
    "mnet_inf": ("mobilenet_v2", 4, False, "mobilenet_v2_4_fwd"),
    "rnet_train": ("resnet50", 32, True, "resnet50_32_train"),
    "mnet_train": ("mobilenet_v2", 64, True, "mobilenet_v2_64_train"),
}
COMBOS = {
    "rnet_rnet": ("rnet_train", "rnet_inf"),
    "rnet_mnet": ("rnet_train", "mnet_inf"),
    "mnet_rnet": ("mnet_train", "rnet_inf"),
    "mnet_mnet": ("mnet_train", "mnet_inf"),
}


def num_ops(path):
    with open(path) as f:
        return sum(1 for _ in f) - 1


def client_cfg(key, profile_set, num_iters, rps):
    arch, bs, train, stem = MODELS[key]
    d = f"{KDIR}/rtx4070_{profile_set}"
    k0, k1 = f"{d}/{stem}_0", f"{d}/{stem}_1"
    cfg = {
        "arch": arch, "kernel_file": k0, "num_kernels": num_ops(k0), "num_iters": num_iters,
        "args": {"model_name": arch, "batchsize": bs, "rps": 0 if train else rps,
                 "uniform": False, "dummy_data": True, "train": train},
    }
    if not train and ARRIVAL_FILE:
        cfg["args"]["input_file"] = ARRIVAL_FILE
    if os.path.exists(k1):
        cfg["additional_kernel_file"] = k1
        cfg["additional_num_kernels"] = num_ops(k1)
    return cfg


def run_launch_jobs(rundir, clients, algo, extra_args=(), extra_env=None, timeout=900):
    os.makedirs(rundir, exist_ok=True)
    cfg_path = f"{rundir}/config.json"
    json.dump(clients, open(cfg_path, "w"), indent=1)
    env = dict(os.environ, LD_PRELOAD=PRELOAD, PYTHONPATH=f"{ORION}:{ORION}/benchmarking")
    env.update(extra_env or {})
    cmd = [PY, f"{ORION}/benchmarking/launch_jobs.py", "--algo", algo, "--config_file", cfg_path, *extra_args]
    with open(f"{rundir}/log.txt", "w") as log:
        subprocess.run(cmd, cwd=rundir, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    out = {}
    for i, name in enumerate(["be", "hp"] if len(clients) == 2 else ["solo"]):
        f = f"{rundir}/client_{i}.json"
        if os.path.exists(f):
            out[name] = json.load(open(f))
    return out


def run_processes(rundir, be_key, hp_key, num_iters, rps, mps):
    os.makedirs(rundir, exist_ok=True)
    stop, ready = f"{rundir}/stop", f"{rundir}/ready"
    for f in (stop, ready):
        if os.path.exists(f):
            os.remove(f)
    env = dict(os.environ)
    if mps:
        # MPS needs Unix sockets: keep its pipe dir on a local filesystem, not next to the results
        # (which may live on an NTFS / network disk)
        pipe = tempfile.mkdtemp(prefix="orion_mps_")
        env.update(CUDA_MPS_PIPE_DIRECTORY=pipe, CUDA_MPS_LOG_DIRECTORY=pipe)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True)
        time.sleep(1)
    try:
        script = f"{ORION}/experiments/standalone_client.py"
        be_arch, be_bs, _, _ = MODELS[be_key]
        hp_arch, hp_bs, _, _ = MODELS[hp_key]
        common = ["--stop_file", stop, "--ready_file", ready]
        log = open(f"{rundir}/log.txt", "w")
        be = subprocess.Popen([PY, script, "--role", "be", "--model", be_arch, "--batchsize", str(be_bs),
                               "--out", f"{rundir}/be.json", *common], env=env, stdout=log, stderr=subprocess.STDOUT)
        hp = subprocess.Popen([PY, script, "--role", "hp", "--model", hp_arch, "--batchsize", str(hp_bs),
                               "--num_iters", str(num_iters), "--rps", str(rps), "--out", f"{rundir}/hp.json",
                               *common], env=env, stdout=log, stderr=subprocess.STDOUT)
        hp.wait(timeout=900)
        be.wait(timeout=300)
    finally:
        if mps:
            subprocess.run(["nvidia-cuda-mps-control"], input=b"quit\n", env=env)
            time.sleep(2)
            shutil.rmtree(pipe, ignore_errors=True)
    return {k: json.load(open(f"{rundir}/{k}.json")) for k in ("be", "hp") if os.path.exists(f"{rundir}/{k}.json")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", required=True)
    ap.add_argument("--combos", default="all")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--hp_iters", type=int, default=1000)
    ap.add_argument("--rps", type=float, default=40)
    ap.add_argument("--profile_set", default="lite", help="profiles for orion/reef: lite | ncu")
    ap.add_argument("--be_duration", type=int, default=None,
                    help="--orion_max_be_duration in ns (default: per-HP-model value, see DEFAULT_BUDGET)")
    ap.add_argument("--force_profile_set", default="", help="override the profile set of every system (ablations)")
    ap.add_argument("--reef_depth", type=int, default=12)
    ap.add_argument("--slo_ms", type=float, default=None, help="SLO for orion_adapt (default: 1.2 x ideal p95)")
    ap.add_argument("--env", default="", help="extra KEY=VAL,KEY=VAL for orion runs")
    ap.add_argument("--label", default="", help="results sub-directory name (default: system name)")
    ap.add_argument("--arrival_file", default="", help="JSON list of HP inter-arrival times (s), overrides --rps")
    args = ap.parse_args()
    global ARRIVAL_FILE
    ARRIVAL_FILE = os.path.abspath(args.arrival_file) if args.arrival_file else ""

    combos = list(COMBOS) if args.combos == "all" else args.combos.split(",")
    base = f"{results_dir()}/{args.tag}"
    print(f"[orion] writing results to {base}", flush=True)
    extra_env = dict(kv.split("=", 1) for kv in args.env.split(",") if kv)

    for rep in range(args.reps):
        for combo in combos:
            be_key, hp_key = COMBOS[combo]
            for system in args.systems.split(","):
                rundir = f"{base}/{args.label or system}/{combo}_r{rep}"
                if os.path.exists(f"{rundir}/result.json"):
                    print(f"skip {rundir}")
                    continue
                if os.path.exists(rundir):
                    shutil.rmtree(rundir)
                t0 = time.time()
                budget = args.be_duration or DEFAULT_BUDGET[hp_key]
                params = {"label": args.label or system, "system": system, "combo": combo, "rep": rep, "rps": args.rps, "hp_iters": args.hp_iters}
                pset = "ncu" if system == "orion" else ("lite" if system in ("orion_lite", "orion_adapt") else args.profile_set)
                if args.force_profile_set:
                    pset = args.force_profile_set
                hp = client_cfg(hp_key, pset, args.hp_iters, args.rps)
                be = client_cfg(be_key, pset, 1_000_000, args.rps)
                if system == "ideal":
                    if combo != next(c for c in combos if COMBOS[c][1] == hp_key):
                        continue  # ideal depends on the HP model only
                    r = run_launch_jobs(rundir, [hp], "orion", [], {"ORION_HP_LOG": f"{rundir}/hp_log.csv"})
                    r = {"hp": r.get("solo")}
                elif system == "be_alone":
                    if combo != next(c for c in combos if COMBOS[c][0] == be_key):
                        continue
                    be["num_iters"] = 300
                    r = run_launch_jobs(rundir, [be], "orion")
                    r = {"be": r.get("solo")}
                elif system == "temporal":
                    r = run_launch_jobs(rundir, [be, hp], "sequential")
                elif system == "streams":
                    r = run_launch_jobs(rundir, [be, hp], "orion", ["--orion_max_be_duration", str(budget)],
                                        {"ORION_POLICY_STREAMS": "1"})
                elif system == "reef":
                    r = run_launch_jobs(rundir, [be, hp], "reef", ["--reef_depth", str(args.reef_depth)])
                    params["profile_set"] = pset
                elif system in ("orion", "orion_lite"):
                    r = run_launch_jobs(rundir, [be, hp], "orion", ["--orion_max_be_duration", str(budget)],
                                        {"ORION_HP_LOG": f"{rundir}/hp_log.csv", **extra_env})
                    params.update(profile_set=pset, be_duration=budget)
                elif system == "orion_adapt":
                    slo = args.slo_ms or SLO_DEFAULT[hp_key]
                    env = {"ORION_ADAPTIVE": "1", "ORION_SLO_MS": str(slo),
                           "ORION_ADAPT_LOG": f"{rundir}/adapt_log.csv",
                           "ORION_HP_LOG": f"{rundir}/hp_log.csv", **extra_env}
                    r = run_launch_jobs(rundir, [be, hp], "orion", ["--orion_max_be_duration", str(budget)], env)
                    params.update(profile_set=pset, be_duration_init=budget, slo_ms=slo)
                elif system in ("mps", "timeslice"):
                    r = run_processes(rundir, be_key, hp_key, args.hp_iters, args.rps, mps=(system == "mps"))
                else:
                    raise ValueError(system)
                r["params"] = params
                r["wall_s"] = round(time.time() - t0, 1)
                json.dump(r, open(f"{rundir}/result.json", "w"), indent=1)
                hp_s = r.get("hp") or {}
                be_s = r.get("be") or {}
                print(f"[{system:12s}] {combo} r{rep}: HP p50={hp_s.get('p50_latency', float('nan')):.2f} "
                      f"p95={hp_s.get('p95_latency', float('nan')):.2f} p99={hp_s.get('p99_latency', float('nan')):.2f} ms | "
                      f"BE {be_s.get('throughput', float('nan')):.2f} it/s | {r['wall_s']}s", flush=True)


# Static BE budget (ns) per HP model. Paper AE used 160 us (ResNet50 HP) / 100 us (MobileNetV2 HP)
# on a V100; set from the sweep on the RTX 4070 (see docs/02).
ARRIVAL_FILE = ""
DEFAULT_BUDGET = {"rnet_inf": 160_000, "mnet_inf": 100_000}
# SLO for the adaptive controller (ms), from the ideal p95 on the RTX 4070 (see docs/03).
# SLO on the HP *service time* p95 (scheduler-side, ms): ~1.25x the ideal p95 on the RTX 4070
SLO_DEFAULT = {"rnet_inf": 4.6, "mnet_inf": 3.2}

if __name__ == "__main__":
    main()
