"""Build ORIGINAL-method Orion profiles from Nsight Compute output, aligned to Orion's op sequence,
and measure how well the root-free "lite" profiles (Improvement B) agree with them.

Original Orion pipeline (profiling/postprocessing/*) aligns ncu kernels to intercepted ops through
hand-written kernel-name rules (generate_file_updated.py) that do not know Ada / cuDNN 9 kernel names.
Here we align against the op trace produced by ORION_GEN_PROFILE instead:
  * a plain kernel op  <-> exactly one ncu kernel with the same mangled name (anchor)
  * a library op (cuDNN / cuBLAS call) <-> the ncu kernels between two anchors
Per kernel, the ORIGINAL method is applied:
  * class   : arithmetic intensity (FP32 add+mul+2*fma FLOP/s  /  DRAM bytes/s) vs. the roofline knee;
              kernels without FP32 instructions: SM% >= 60 -> compute, DRAM% >= 60 -> memory, else -1
  * SM need : ceil(grid / blocks_per_SM), blocks_per_SM = min(ncu occupancy limits)
  * duration: gpu__time_duration
Library op = max SM, sum duration, combined class (Orion's get_profile).

Ada adaptation: PyTorch runs FP32 convs/GEMMs as TF32 tensor-core kernels (cutlass tensorop s1688gemm),
which execute almost no FP32 SASS instructions, so the V100-era FP32-only roofline calls them memory-bound.
By default we add tensor-pipe FLOPs (one HMMA.1688.F32.TF32 warp instruction = 16*8*8*2 = 2048 FLOP).
NCU_NAIVE=1 reproduces the unmodified FP32-only rule (writes rtx4070_ncu_naive/ and lite_vs_ncu_naive.json).

Usage: python build_ncu_profiles.py   (after `sudo profiling/rtx4070/run_ncu.sh`)
"""
import json
import math
import os
import re

import pandas as pd

ORION = os.path.expanduser("~/orion")
RAW = f"{ORION}/profiling/rtx4070/ncu_raw"
LITE = f"{ORION}/benchmarking/model_kernels/rtx4070_lite"
NAIVE = os.environ.get("NCU_NAIVE", "0") == "1"
SUFFIX = "_naive" if NAIVE else ""
OUT = f"{ORION}/benchmarking/model_kernels/rtx4070_ncu{SUFFIX}"
TF32_MMA_FLOP = 16 * 8 * 8 * 2
STEMS = ["resnet50_4_fwd", "mobilenet_v2_4_fwd", "resnet50_32_train", "mobilenet_v2_64_train"]

# RTX 4070: 5888 FP32 lanes * 2 FLOP * 2.475 GHz = 29.1 TFLOP/s, 504 GB/s  ->  knee ~ 57.8 FLOP/B
AI_KNEE = 29.15e12 / 504.2e9
BN_RE = re.compile(r"bn_|batch_?norm|bnfw|bnbw", re.I)
MAIN_RE = re.compile(r"xmma|cutlass|gemm|conv|wgrad|dgrad|implicit|winograd|sm\d\d_", re.I)


def load_ncu(path):
    df = pd.read_csv(path, comment="=", low_memory=False)
    df = df[pd.to_numeric(df["ID"], errors="coerce").notna()]  # drop the units row
    num = lambda c: pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce").fillna(0.0)
    k = pd.DataFrame({"name": df["Kernel Name"].astype(str).values})
    k["dur"] = num("gpu__time_duration.sum").values
    k["grid"] = num("launch__grid_size").values
    lim = pd.concat([num(c) for c in ["launch__occupancy_limit_blocks", "launch__occupancy_limit_registers",
                                      "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps"]], axis=1)
    lim = lim.where(lim > 0)
    k["bpsm"] = lim.min(axis=1).fillna(1).values
    k["sm"] = [int(math.ceil(g / b)) for g, b in zip(k.grid, k.bpsm)]
    flops = (num("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum.per_cycle_elapsed")
             + num("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum.per_cycle_elapsed")
             + 2 * num("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.per_cycle_elapsed")) \
        * num("smsp__cycles_elapsed.avg.per_second")
    if not NAIVE:  # tensor-core FLOP/s = HMMA warp instructions * FLOP per instruction / duration
        flops = flops + num("sm__inst_executed_pipe_tensor.sum") * TF32_MMA_FLOP / (num("gpu__time_duration.sum") * 1e-9).clip(lower=1e-9)
    byts = num("dram__bytes.sum.per_second").clip(lower=1e-3)
    comp, dram = num("sm__throughput.avg.pct_of_peak_sustained_elapsed"), num("dram__throughput.avg.pct_of_peak_sustained_elapsed")
    ai = (flops / byts).values
    k["ai"] = ai
    prof = []
    for f, a, c, d in zip(flops.values, ai, comp.values, dram.values):
        if f > 0:
            prof.append(1 if a > AI_KNEE else 0)
        else:
            prof.append(1 if c >= 60 else (0 if d >= 60 else -1))
    k["prof"] = prof
    k["tensor"] = num("sm__inst_executed_pipe_tensor.sum").values
    return k.reset_index(drop=True)


def get_profile(profs, main):
    s = set(profs) - {-1}
    if not s:
        return -1
    if len(s) == 1:
        return s.pop()
    return main


def split_library_run(ops, kern):
    """Assign the kernels `kern` (list of indices into ncu table names) to consecutive library ops."""
    m, n = len(ops), len(kern)
    if m == 0:
        return [], kern  # kernels with no op: leftovers
    if m == n:
        return [[k] for k in kern], []
    groups = [[] for _ in range(m)]
    names = kern_names
    j = 0
    for i, op in enumerate(ops):
        last = i == m - 1
        is_bn = "BatchNorm" in op
        while j < n:
            nm = names[kern[j]]
            if not last and groups[i]:
                nxt_bn = "BatchNorm" in ops[i + 1]
                # start of the next op's kernels?
                if (nxt_bn and BN_RE.search(nm)) or (not is_bn and not nxt_bn and MAIN_RE.search(nm) and any(MAIN_RE.search(names[x]) for x in groups[i])) \
                        or (is_bn and not BN_RE.search(nm)):
                    break
            groups[i].append(kern[j])
            j += 1
    if j < n:
        groups[-1].extend(kern[j:])
    return groups, []


report = {}
os.makedirs(OUT, exist_ok=True)
for stem in STEMS:
    csv = f"{RAW}/{stem}.csv"
    if not os.path.exists(csv):
        print(f"missing {csv}, run: sudo {ORION}/profiling/rtx4070/run_ncu.sh")
        continue
    k = load_ncu(csv)
    kern_names = list(k.name)
    tr = pd.read_csv(f"{LITE}/{stem}_trace.csv")
    steady = tr[tr.iter == 2].reset_index(drop=True)
    ops = list(steady.itertuples())

    # walk: anchors are plain kernels with an exact-name match
    ptr, pending, assign, ambiguous = 0, [], {}, 0
    for op in ops:
        if op.type == "kernel":
            j = ptr
            while j < len(k) and kern_names[j] != op.name:
                j += 1
            if j == len(k):
                raise RuntimeError(f"{stem}: anchor {op.name[:80]} not found after ncu kernel {ptr}")
            groups, _ = split_library_run([o.type for o in pending], list(range(ptr, j)))
            if len(pending) and len(pending) != j - ptr:
                ambiguous += len(pending)
            for o, g in zip(pending, groups):
                assign[o.idx] = g
            pending = []
            assign[op.idx] = [j]
            ptr = j + 1
        else:
            pending.append(op)
    groups, _ = split_library_run([o.type for o in pending], list(range(ptr, len(k))))
    for o, g in zip(pending, groups):
        assign[o.idx] = g

    rows = []
    for op in ops:
        g = assign.get(op.idx, [])
        if not g:
            rows.append((op.name, -1, max(op.sm_needed, 1), op.duration_ns, op.block, op.grid))
            continue
        sub = k.iloc[g]
        main = sub.iloc[int(sub.dur.values.argmax())]
        prof = get_profile(list(sub.prof), int(main.prof)) if len(g) > 1 else int(sub.prof.iloc[0])
        rows.append((op.name, prof, int(sub.sm.max()), float(sub.dur.sum()), op.block, op.grid))
    prof_df = pd.DataFrame(rows, columns=["Name", "Profile", "SM_usage", "Duration", "Block", "Grid"])
    prof_df.insert(2, "Memory_footprint", 0)
    for suffix in ("_0", "_1"):
        prof_df.to_csv(f"{OUT}/{stem}{suffix}", index=False, float_format="%.0f")

    # agreement lite vs ncu
    lite = steady
    agree = (lite.profile.values == prof_df.Profile.values)
    known = prof_df.Profile.values != -1
    conf = pd.crosstab(pd.Series(prof_df.Profile.values, name="ncu"), pd.Series(lite.profile.values, name="lite"))
    w = prof_df.Duration.values
    is_k = (lite.type == "kernel").values
    report[stem] = {
        "ops": len(ops), "ncu_kernels": len(k), "ambiguous_library_ops": ambiguous,
        "class_agreement_all": float(agree.mean()),
        "class_agreement_known": float(agree[known].mean()) if known.any() else None,
        "class_agreement_time_weighted": float((agree * w).sum() / w.sum()),
        "confusion_ncu_rows_lite_cols": {str(r): {str(c): int(conf.loc[r, c]) for c in conf.columns} for r in conf.index},
        "sm_exact_match_kernel_ops": float((lite.sm_needed.values[is_k] == prof_df.SM_usage.values[is_k]).mean()),
        "duration_ratio_lite_over_ncu_median": float(pd.Series(lite.duration_ns.values / prof_df.Duration.clip(lower=1).values).median()),
        "total_duration_ms_lite": float(lite.duration_ns.sum() / 1e6),
        "total_duration_ms_ncu": float(prof_df.Duration.sum() / 1e6),
        "ncu_classes": prof_df.Profile.value_counts().to_dict(),
        "lite_classes": lite.profile.value_counts().to_dict(),
    }
    print(stem, json.dumps(report[stem], indent=1, default=str))

os.makedirs(f"{ORION}/results/profiles", exist_ok=True)
json.dump(report, open(f"{ORION}/results/profiles/lite_vs_ncu{SUFFIX}.json", "w"), indent=1, default=str)
