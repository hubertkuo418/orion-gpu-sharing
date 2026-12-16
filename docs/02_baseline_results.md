# 02 — 在 RTX 4070 上重現 Orion 與 baseline 比較

## 1. 實驗環境

| 項目 | 規格 |
|---|---|
| GPU（Graphics Processing Unit） | NVIDIA GeForce RTX 4070（Ada Lovelace，46 SM（Streaming Multiprocessor），12 GB，504 GB/s），driver 595 / CUDA（Compute Unified Device Architecture）13.2 |
| CPU（Central Processing Unit）/ OS（Operating System） | AMD Ryzen 7 9700X / Ubuntu 26.04，kernel 7.0 |
| 框架 | PyTorch 2.11.0 + CUDA 12.8 wheels，cuDNN（CUDA Deep Neural Network library）9.19，cuBLAS（CUDA Basic Linear Algebra Subprograms）12.8 |
| Profiler | Nsight Compute 2024.1（只有原版 profiling 需要，要 root） |

論文用的是 V100（80 SM）/ A100 / H100；RTX 4070 的 SM 數只有 V100 的一半多，記憶體頻寬約 56%。

## 2. 移植到 RTX 4070 / PyTorch 2.11 要改的地方

| 問題 | 處理方式 |
|---|---|
| 沒有系統 CUDA toolkit（nvcc，NVIDIA CUDA Compiler） | Orion 的 scheduler 和攔截層都只有 host code，所以直接用 **g++**（GNU C++ Compiler）編譯，連結 pip wheel 裡的 `libcudart` / `libcudnn` / `libcublas` header 和 library（`build_4070.sh`）。CUDA 12.8 的 header 還需要 `nvidia-cuda-cccl-cu12` 提供的 `nv/target` |
| `max_sms` 寫死 80（V100） | 改成執行時用 `cudaDevAttrMultiProcessorCount` 自動偵測（4070 為 46），影響 SM 准入與 REEF |
| 寫死 `~/orion`，且 `LD_PRELOAD` 不能有空白路徑 | 用 symlink `~/orion` → 專案目錄；`run_env.sh` 組出正確的 `LD_PRELOAD`（攔截層 + wheel 裡的 cuDNN 9 / cuBLAS 12） |
| `launch_jobs.py` 一定要 import transformer / BERT（Bidirectional Encoder Representations from Transformers；需要額外套件） | 改成 try/except，可選 |
| 原版 profile 只有 V100 / H100 版本，且 kernel 名稱規則不認得 Ada / cuDNN 9 | 兩條路：改進 B 的 orion-lite，以及 ncu（NVIDIA Nsight Compute 的命令列工具）+ 新的對齊腳本（`profiling/rtx4070/`），詳見 [03](03_improvement_results.md) B.4 |
| 沒有 MPS（Multi-Process Service）/ time-slicing 的獨立 client | `experiments/standalone_client.py`：HP（high-priority）/ BE（best-effort）各自一個 process，用 Poisson 到達（相同 seed）。MPS daemon 不需要 root，用 `CUDA_MPS_PIPE_DIRECTORY` 啟動 |

## 3. 實驗設定

- **Workload**（沿用論文的推論 + 訓練組合）：
  - BE（best-effort）：ResNet50 訓練 bs32（bs：batch size） 或 MobileNetV2 訓練 bs64，持續訓練。
  - HP（high-priority）：ResNet50 或 MobileNetV2 推論 bs4，**Poisson 到達 40 rps（requests per second，open loop）**，1000 個請求。
  - 4 種組合：`rnet_rnet`、`rnet_mnet`、`mnet_rnet`、`mnet_mnet`（BE_HP）。
- **指標**：HP 端到端延遲 p50/p95/p99（50th / 95th / 99th percentile，client 端量，含排隊），BE 每秒 iteration 數。
  - Ideal = HP 獨佔 GPU 的延遲：ResNet50 p99 **8.68 ms**、MobileNetV2 p99 **2.96 ms**。
  - BE alone = BE 獨佔 GPU 的吞吐：ResNet50 **11.17 it/s**（iterations per second）、MobileNetV2 **11.93 it/s**。
- **比較的系統**：

| 系統 | 說明 |
|---|---|
| Temporal | Orion repo 的 `sequential` 模式：一次只讓一個 client 執行一整個 iteration |
| Time-slicing | 兩個獨立 process，GPU 預設的時間切片 |
| Streams | 同一 process，HP 用高優先權 stream、BE 用低優先權 stream，**不做任何准入控制**（`ORION_POLICY_STREAMS=1`） |
| MPS | 兩個獨立 process，經 MPS server 共享 SM，無優先權 |
| REEF | Orion repo 內的 REEF 重新實作（`--reef_depth 12`）：HP 優先，BE 用固定深度的佇列 |
| Orion (ncu) | 原版 Orion，profile 由 Nsight Compute 產生（我們修正 TF32（TensorFloat-32）後的 roofline） |
| Orion-lite (B) | 同一個 Orion scheduler，profile 換成改進 B 的 orion-lite（v3） |

- Orion 的 `DUR_THRESHOLD`（BE 在途時間上限）用論文 artifact 的預設：HP 為 ResNet50 時 160 µs、MobileNetV2 時 100 µs。
- 每個設定跑 **3 次**取平均，`experiments/run.py --tag main --reps 3`，表格由 `experiments/analyze.py main` 產生。

## 4. 結果

![HP p99](../results/figures/main_hp_p99.png)

![BE throughput](../results/figures/main_be_tput.png)

**HP p99 / ideal p99（越接近 1 越好），括號內為 BE 吞吐 / BE alone（3 次平均）**

| 系統 | ResNet50-train / ResNet50-inf（inference） | ResNet50-train / MobileNetV2-inf | MobileNetV2-train / ResNet50-inf | MobileNetV2-train / MobileNetV2-inf |
|---|---|---|---|---|
| Temporal | 3427 (0.94) | 10693 (0.98) | 3245 (0.94) | 9741 (0.98) |
| Time-slicing | 3.07 (0.86) | 2.36 (0.95) | 3.03 (0.86) | 2.35 (0.96) |
| Streams | 3.00 (0.89) | 3.50 (0.95) | 2.11 (0.89) | 2.61 (0.96) |
| MPS | 32.18 (0.90) | 14.01 (0.97) | 29.59 (0.90) | 12.14 (0.98) |
| REEF | 32.92 (0.88) | 14.14 (0.95) | 31.70 (0.87) | 11.40 (0.95) |
| **Orion (ncu)** | **1.03** (0.84) | **1.24** (0.92) | **1.15** (0.85) | **1.86** (0.93) |
| Orion-lite (B) | **1.03** (0.84) | **1.14** (0.92) | **1.14** (0.85) | **1.63** (0.93) |


完整表格（含 p50 / p95 / 實際數值）：[`results/main_table.md`](../results/main_table.md)。

## 5. 分析

**1. Orion 是唯一把 HP tail latency 壓在 ideal 附近的系統。**原版 Orion 的 HP p99 只比 HP 獨佔 GPU 高 3–86%，同時 BE 還保有 84–93% 的獨佔吞吐。次好的 Streams / Time-slicing 是 2.1–3.5 倍，MPS / REEF 是 11–33 倍。這和論文的主要結論一致。

**2. Orion 用很少的 BE 吞吐換到大幅的延遲改善。**和 Streams（同樣的 stream priority，但沒有准入控制）相比，Orion 的 BE 吞吐只少 2–5 個百分點，HP p99 卻從 2.1–3.5 倍降到 1.03–1.86 倍。差別完全來自 Orion 的 BE 准入規則：profile 互補、SM 數量、在途時間上限。

**3. MPS 的延遲比 Time-slicing 還差。**MPS 讓兩個 process 的 kernel 真的同時跑，但**沒有優先權**。BE 訓練的大 kernel 塞滿 SM 後，HP 的 thread block 只能等。Time-slicing 雖然一次只跑一個 context，但切換頻繁，HP 等待時間反而有上限。

**4. Orion repo 的 REEF 重新實作表現接近 MPS。**這個實作（論文中的 REEF-N）只有軟體層的「HP 優先送出」，HP 與 BE 用**相同優先權**的 stream，BE kernel 累積到 `depth` 個就整批送出，沒有真正 REEF 的 reset-based preemption。BE 一旦進了 GPU 硬體佇列就無法被 HP 越過，所以 HP 會排在整批 BE kernel 之後。

**5. Temporal 會把 HP 餓死。**`sequential` 模式以 iteration 為單位輪流，而且 HP 必須等「目前沒有其他 client 在執行」才能開始。BE 一個訓練 iteration 約 85–90 ms，所以 HP 大約每個 BE iteration 才能完成 1 個請求（約 10 req/s，requests per second），低於 40 rps 的到達率。open-loop 下佇列無限增長，延遲隨實驗時間線性上升到數十秒，數字本身沒有意義，只說明「iteration 粒度的時間共享無法服務線上推論」。

**6. MobileNetV2 推論當 HP 時比較難保護（1.24–1.86×）。**MobileNetV2 推論只有 2–3 ms，由大量很短的 kernel 組成，它的 op（operator）中位數只有約 8 µs；BE 訓練的 op 中位數約 100 µs、最長 1.4–3.6 ms（ncu 量測）。只要 HP 抵達時有一個這樣的 BE op 正在執行、無法搶占，相對延遲就會明顯上升。

**7. Orion-lite（改進 B）和原版一樣好，甚至略好：**HP p99 / ideal 為 1.03–1.63，原版 ncu 為 1.03–1.86，BE 吞吐完全相同。這是修正後的 lite v3；修正前的 lite v2 反而差 6–21%。我們用 ablation 找到原因（cuDNN / cuBLAS op 的 SM 欄位），詳見 [03](03_improvement_results.md) B.4。


## 6. DUR_THRESHOLD 掃描

在 40 rps、Orion-lite 下把 budget 從 10 µs 掃到 3 ms（`results/sweep/`，每點 600 個請求）：

![sweep](../results/figures/sweep_latency.png)

- 10–400 µs 之間 HP p95 / p99 幾乎持平，差異在雜訊範圍內。
- 1 ms 以上才明顯變差：`rnet_rnet` p99 從 10.6 ms 升到 17.3 ms（3 ms），BE 吞吐只多約 5–7%。
- 也就是說在 4070 上，**單獨調 `DUR_THRESHOLD` 能換到的東西很少**；這是改進 A 改成同時控制 SM 上限的原因（見 [03](03_improvement_results.md)）。
- 註：這組掃描用的是 lite v1 profile（修正前），只用來看趨勢。

## 7. 和論文的差異

- **趨勢一致**：Orion 最接近 ideal，Streams / Time-slicing 次之，MPS 與 REEF-N 對 HP 最不友善。這和論文在 V100 上的排序相同。
- **4070 上 BE 吞吐的空間比較小**：4070 只有 46 SM，BE 訓練本身就能吃滿大部分 GPU，所以所有系統的 BE 吞吐都落在 84–98%。論文強調的「BE 吞吐大幅提升」在這裡主要表現為「HP 延遲大幅下降」。
- **`DUR_THRESHOLD` 的敏感度低**（第 6 節）：論文把它當主要調整參數，在 4070 上 10–400 µs 幾乎沒差。
- **profile 要重新做**：原版 V100 profile 不能用；而且原版 roofline 在 Ada + TF32 上會誤判（見 03 B.4）。
- **規模**：每組 3 次 × 1000 個請求；Temporal 因為佇列無限增長，數值只代表「不穩定」。

