# 01 — Orion 核心概念

> 論文：Foteini Strati, Xianzhi Ma, Ana Klimovic. *Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications*. EuroSys 2024（European Conference on Computer Systems）.
> 原始碼：<https://github.com/eth-easl/orion>（MIT License）

## 1. 要解決的問題

- 資料中心裡的 ML（Machine Learning）工作（尤其是推論）常常**用不滿一張 GPU（Graphics Processing Unit）**：小 batch 推論的 SM（Streaming Multiprocessor）使用率、記憶體頻寬使用率都很低。
- 直覺做法是讓多個工作**共享同一張 GPU**，但會產生**干擾 (interference)**：
  高優先權 (high-priority, HP) 的推論請求被低優先權 (best-effort, BE) 的訓練工作拖慢，tail latency (p95/p99，95th / 99th percentile) 暴增。
- 現有的共享方式各有缺點：

| 共享方式 | 粒度 | 缺點 |
|---|---|---|
| Temporal sharing（時間切片） | 整個工作 / iteration | 同一時間只有一個工作在跑，利用率低 |
| CUDA（Compute Unified Device Architecture）Streams（多 stream 共用 context） | kernel | 不知道 kernel 的資源需求，干擾不可控 |
| NVIDIA MPS（Multi-Process Service） | process | 可限制 SM 比例，但靜態分割；HP 沒有優先權 |
| MIG（Multi-Instance GPU） | 硬體分割 | 只有 A100/H100 有；粒度粗、重新分割要停機 |
| REEF / Tick-Tock 等 | kernel | 不考慮 kernel 之間「互補」的資源特性 |

## 2. 核心想法

> **在「operator（kernel）粒度」排程，並且只讓「資源需求互補」的 kernel 同時執行。**

Orion 觀察到：
1. 一個 ML 工作是由一連串 kernel 組成，每個 kernel 的**瓶頸不同**：
   conv（convolution）/ GEMM（General Matrix Multiplication）多為 **compute-bound**，BatchNorm（Batch Normalization）、element-wise、pooling 多為 **memory-bound**。
2. 一個 compute-bound kernel 與一個 memory-bound kernel 同時跑，**干擾很小**；
   兩個 compute-bound（或兩個 memory-bound）同時跑，則會互相搶資源。
3. 一個 kernel 需要的 SM 數可由 grid/block 大小與 occupancy 算出；如果 HP kernel 已經佔滿 SM，BE kernel 塞進去只會排隊、拖慢 HP。

## 3. 系統架構

```
 ┌──────────── 每個 client（PyTorch thread）─────────────┐
 │  model.forward() → cudaLaunchKernel / cuDNN / cuBLAS │
 └───────────────┬──────────────────────────────────────┘
                 │  LD_PRELOAD 攔截（libinttemp.so）
                 ▼
      每個 client 一個 software queue（func_record）
                 │
                 ▼
  ┌───────── Orion scheduler（busy-polling thread）─────────┐
  │  讀取離線 profile：每個 op 的 {compute/memory, SM 數, 時間} │
  │  HP op → 立刻送到「高優先權 CUDA stream」                │
  │  BE op → 通過 3 個條件才送到「低優先權 CUDA stream」     │
  └──────────────────────────────────────────────────────────┘
```

- **攔截層**（`src/cuda_capture/`）：用 `LD_PRELOAD` 覆寫 CUDA runtime（`cudaLaunchKernel`、`cudaMemcpy`…）、cuDNN（CUDA Deep Neural Network library；`cudnnBackendExecute`、`cudnnConvolutionForward`、BatchNorm…）與 cuBLAS（CUDA Basic Linear Algebra Subprograms；`cublasSgemm`、`cublasLtMatmul`）。呼叫不會直接送進 GPU，而是包成 `func_record` 放進該 client 的 queue。
- **Scheduler**（`src/scheduler/scheduler_eval.cpp`）：一個 thread 不斷 polling 各 queue，決定哪個 op（operator）何時送到哪個 stream。
- **CUDA stream priority**：HP client 用最高優先權的 stream，BE client 用最低優先權的 stream，讓硬體的 block scheduler 優先派 HP 的 thread block。

## 4. 離線 Profiling

每個模型（固定 batch size）事先跑一次 profiling，對每個 op 記錄：

| 欄位 | 來源 | 意義 |
|---|---|---|
| `Profile` | Nsight Compute：FLOP（Floating-Point Operation）/s 與 DRAM（Dynamic Random-Access Memory）bytes/s → arithmetic intensity，跟 roofline 的 knee point 比較 | 1 = compute-bound，0 = memory-bound，-1 = 不明確 |
| `SM_usage` | grid 大小 ÷ 每個 SM 可同時容納的 block 數（受 threads / registers / shared memory 限制） | 這個 kernel 需要多少 SM |
| `Duration` | Nsight Systems | 單獨執行時間（ns） |

流程：`ncu` → `process_ncu.py` → `get_num_blocks.py` → `roofline_analysis.py` → `generate_file_updated.py`（把 cuDNN 一個 API（Application Programming Interface）內的多個 kernel 合併成一個 operator，因為攔截層看到的是 API 呼叫）。

## 5. 排程策略（論文 Algorithm 1）

對 HP client：**有 op 就立刻送出**（高優先權 stream）。

對每個 BE op，只有在下列條件都成立時才送出：

1. **HP 目前沒有工作**（`seen[hp]==0`），或者
2. **資源互補**：BE op 的 profile ≠ 目前 HP op 的 profile（或任一方為 -1）；**且**
3. **SM 足夠**：目前在途 BE op 的 SM 總和 + 這個 op 的 SM ≤ `sm_threshold`；**且**
4. **時間上限 (DUR_THRESHOLD)**：在途 BE kernel 的累計執行時間 `sum` 不能超過 `max_be_duration`（CLI（Command-Line Interface）參數 `--orion_max_be_duration`）。超過時要等所有 BE kernel 跑完才能再送，避免一個很長的 BE kernel 擋住之後抵達的 HP 請求。

當 HP 是**訓練**工作時，`sm_threshold` 會依「HP iteration 時間 vs. `hp_limit`」做二分搜尋調整。

## 6. 論文主要結果（V100 / A100）

- 論文摘要：對高優先權推論工作，Orion 的 tail latency 明顯優於現有共享方式；同時把 BE 推論工作放在同一張 GPU 上，**每張 GPU 的請求吞吐最多提高 7.3 倍**。實驗在 V100-16GB 與 A100-40GB 上進行。
- 相較 MPS、Streams、REEF、Tick-Tock，在 tail latency 與總吞吐之間取得較好的平衡。
- 成本：每次呼叫多一次攔截加入 queue，單一 client 的額外負擔很小。

## 7. 限制（也是我們改進的切入點）

| 限制 | 說明 | 我們的改進 |
|---|---|---|
| **DUR_THRESHOLD 是靜態的** | 需針對每組 workload 離線手動調參；負載（RPS，Requests Per Second）變動時不是太保守（BE throughput 低），就是太激進（HP p99 超標） | **改進 A**：以 HP latency SLO（Service Level Objective）做回饋控制，執行期自動調整 |
| **離線 profiling 成本高、綁硬體** | 需要 Nsight Compute（要 root 權限讀 performance counter）、每個模型 / batch size / GPU 都要重跑；op 合併靠 kernel 名稱字串比對，換 PyTorch / cuDNN 版本就可能失效 | **改進 B**：不需要 ncu（NVIDIA Nsight Compute 的命令列工具）的線上 profiling（CUDA occupancy API + event timing + 規則分類） |
| 只有 1 個 HP client | 多個 HP 服務無法區分優先權 | （未做，列為 future work） |
| 不支援 CUDA Graphs | Graph 內的 kernel 不經過 `cudaLaunchKernel`，攔截不到 | （討論） |
