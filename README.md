# Orion on an RTX 4070 — reproduction + two extensions

GPU 虛擬化期末專題：重現 EuroSys'24 論文 **Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications**，並提出兩個改進。

- 原始論文 / 程式：<https://github.com/eth-easl/orion>（MIT License，本 repo 保留其完整 git 歷史，原 README 在 [README_orion_upstream.md](README_orion_upstream.md)）
- 硬體：NVIDIA GeForce RTX 4070（Ada, 46 SM, 12 GB）、AMD Ryzen 7 9700X、Ubuntu 26.04
- 軟體：PyTorch 2.11 + CUDA 12.8 wheels、cuDNN 9.19、Nsight Compute 2024.1

## 文件

| # | 文件 | 內容 |
|---|---|---|
| 1 | [docs/01_orion_core_concepts.md](docs/01_orion_core_concepts.md) | Orion 的核心概念、架構與排程演算法 |
| 2 | [docs/02_baseline_results.md](docs/02_baseline_results.md) | 在 RTX 4070 上的重現與 baseline 比較 |
| 3 | [docs/03_improvement_results.md](docs/03_improvement_results.md) | 改進 A（SLO 自適應 BE budget）與改進 B（免 root 的輕量 profiling）|
| 4 | [docs/04_presentation.md](docs/04_presentation.md) | 10 分鐘報告的投影片內容與講稿 |

## 我們改了什麼

| 項目 | 檔案 |
|---|---|
| 移植到 RTX 4070 / PyTorch 2.11：SM 數執行期偵測、免系統 CUDA toolkit 的 build | `src/scheduler/scheduler_eval.cpp`, `build_4070.sh`, `run_env.sh` |
| **改進 A**：以 HP latency SLO 驅動的 AIMD 控制器，執行期同時調整 BE 在途時間上限（`DUR_THRESHOLD`）與 HP 執行時的 BE SM 上限 | `src/scheduler/scheduler_eval.cpp`（`AdaptiveBudget`）|
| **改進 B**：`ORION_GEN_PROFILE` 輕量 profiling（occupancy API + event timing + 規則分類，免 Nsight Compute、免 root、與攔截順序天然對齊）| `src/scheduler/scheduler_eval.cpp`（`gen_*`）, `src/cuda_capture/intercept_temp.cpp` |
| 原版 ncu profiling 在 Ada 上的對齊與後處理（含 TF32 tensor core 的 roofline 修正）| `profiling/rtx4070/` |
| Baselines：Streams、Time-slicing、MPS（獨立 process）| `experiments/standalone_client.py`, `experiments/run.py` |
| 實驗與作圖 | `experiments/run.py`, `experiments/analyze.py` |

## 快速開始

```bash
# 1. 環境（需要 python3-venv、g++）
python3 -m venv ../.venv && ../.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
../.venv/bin/pip install numpy pandas matplotlib "nvidia-cuda-cccl-cu12==12.8.*"
ln -s "$(pwd)" ~/orion && ln -s "$(realpath ../.venv)" ~/orion/venv   # Orion 寫死 ~/orion；路徑不能有空白

# 2. 編譯
./build_4070.sh

# 3. 產生輕量 profile（改進 B，幾秒）
experiments/gen_lite_profiles.sh

# 4. 原版 profile（需要 GPU performance counter 權限）
sudo profiling/rtx4070/run_ncu.sh && venv/bin/python profiling/rtx4070/build_ncu_profiles.py

# 5. 實驗
venv/bin/python experiments/run.py --systems ideal,be_alone,temporal,timeslice,streams,mps --tag main --reps 3
experiments/run_remaining.sh          # Orion (ncu)、Orion-lite、REEF，以及改進 A 的三段負載實驗（r0）
experiments/run_adapt_reps.sh         # 改進 A 補到 3 次
experiments/run_ablation.sh           # lite vs. ncu 的 ablation
venv/bin/python experiments/analyze.py main
venv/bin/python experiments/analyze.py adapt
```

## 結果目錄

`experiments/run.py` 與 `analyze.py` 的輸出位置由 `experiments/paths.py` 決定：預設是 repo 內的 `results/`；設定環境變數 `ORION_RESULTS=/path`，或在 `experiments/results_dir`（本機設定，不進 git）寫一行路徑，就會改寫到別的磁碟。指定的磁碟沒掛載時會直接報錯，不會寫到別處。repo 內的 `results/` 是報告用的結果快照。


| 路徑 | 內容 |
|---|---|
| `results/main/` | baseline 比較（40 rps，每組 3 次）→ `results/main_table.md` |
| `results/sweep/` | `DUR_THRESHOLD` 掃描 → `results/sweep_table.md` |
| `results/probe100/` | 100 rps 下 SM 上限的探測 |
| `results/adapt/` | 改進 A：20 → 100 → 20 rps 三段負載 → `results/adapt_table.md` |
| `results/profiles/` | orion-lite 與 ncu profile 的一致性（`lite_vs_ncu.json`，`_naive` = 未修正 TF32 的 roofline）|
| `results/ablation/` | lite vs. ncu 的混合 profile ablation（`experiments/run_ablation.sh`）|
| `results/archive_lite_v1/`, `archive_lite_v2/` | orion-lite 修正前（v1：depthwise 規則；v2：library op 的 SM 欄位）的結果，保留對照 |
| `results/figures/` | 所有圖 |
