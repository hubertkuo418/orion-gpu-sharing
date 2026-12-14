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
| **改進 A**：以 HP latency SLO 驅動的 AIMD 控制器，執行期調整 `DUR_THRESHOLD` | `src/scheduler/scheduler_eval.cpp`（`AdaptiveBudget`）|
| **改進 B**：`ORION_GEN_PROFILE` 輕量 profiling（occupancy API + event timing + 規則分類，免 Nsight Compute、免 root、與攔截順序天然對齊）| `src/scheduler/scheduler_eval.cpp`（`gen_*`）, `src/cuda_capture/intercept_temp.cpp` |
| 原版 ncu profiling 在 Ada 上的對齊與後處理 | `profiling/rtx4070/` |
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
venv/bin/python experiments/run.py --systems ideal,be_alone,temporal,timeslice,streams,mps,reef,orion,orion_lite --tag main --reps 3
venv/bin/python experiments/analyze.py main
```
