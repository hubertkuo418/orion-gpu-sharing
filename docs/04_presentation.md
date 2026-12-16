# 04 — 期末報告內容（10 分鐘）

> 12 張投影片，約 10 分鐘。時間分配：背景 2.5 分、重現 3 分、改進 4 分、結論 0.5 分。
> 每張投影片列出「畫面」與「講稿」，數字都來自 [02](02_baseline_results.md) 和 [03](03_improvement_results.md)。

| # | 投影片 | 時間 | 累計 |
|---|---|---|---|
| 1 | 標題 | 0:20 | 0:20 |
| 2 | 問題：GPU（Graphics Processing Unit）共享的干擾 | 0:50 | 1:10 |
| 3 | Orion 的核心想法與架構 | 1:00 | 2:10 |
| 4 | 排程規則 | 0:40 | 2:50 |
| 5 | 移植到 RTX 4070 | 0:40 | 3:30 |
| 6 | Baseline 結果 | 1:20 | 4:50 |
| 7 | 發現：DUR_THRESHOLD 單獨調沒有用 | 0:40 | 5:30 |
| 8 | 改進 A：SLO（Service Level Objective）驅動的 AIMD（Additive Increase / Multiplicative Decrease）控制器 | 0:50 | 6:20 |
| 9 | 改進 A 結果 | 1:00 | 7:20 |
| 10 | 改進 B：免 root 的輕量 profiling | 0:50 | 8:10 |
| 11 | 改進 B 結果 | 1:10 | 9:20 |
| 12 | 結論與限制 | 0:40 | 10:00 |

---

## 1. 標題（0:20）

**畫面**：Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications（EuroSys'24；ML = Machine Learning，EuroSys = European Conference on Computer Systems）— 在 RTX 4070 上的重現與兩個改進；組員姓名；GitHub repo 連結。

**講稿**：我們這組的主題是 GPU 虛擬化，選的論文是 EuroSys 2024 的 Orion。我們在一張 RTX 4070 上把它重現出來，和 6 種共享方式比較，並且提出、實作了兩個改進。

## 2. 問題：GPU 共享的干擾（0:50）

**畫面**：左邊是一張 GPU 的使用率示意（小 batch 推論只用到一小部分 SM（Streaming Multiprocessor））；右邊是表格：Temporal / Streams / MPS（Multi-Process Service）/ MIG（Multi-Instance GPU）各自的缺點。

**講稿**：線上推論的 batch 很小，一個請求只會用到 GPU 的一部分，很浪費。直覺的做法是讓訓練工作一起跑，但推論的 tail latency 會被訓練拖垮。現有方法裡，時間切片同一時間只跑一個工作；MPS 可以同時跑，但沒有優先權；MIG 只有高階卡有，而且是靜態分割。問題是：怎麼在不傷害推論延遲的前提下，把剩下的 GPU 給訓練用？

## 3. Orion 的核心想法與架構（1:00）

**畫面**：docs/01 第 3 節的架構圖：LD_PRELOAD 攔截 → 每個 client 一個 queue → scheduler → 高 / 低優先權 stream。

**講稿**：Orion 的想法是在 operator 粒度排程，而且只讓資源需求互補的 kernel 同時跑。conv（convolution）、GEMM（General Matrix Multiplication）是 compute-bound，BatchNorm（Batch Normalization）、element-wise 是 memory-bound，一個 compute 加一個 memory 同時跑幾乎不會互相干擾。實作上，Orion 用 LD_PRELOAD 攔截 CUDA（Compute Unified Device Architecture）、cuDNN（CUDA Deep Neural Network library）、cuBLAS（CUDA Basic Linear Algebra Subprograms）呼叫，放進每個 client 的軟體 queue，由 scheduler 決定什麼時候送到 GPU。高優先權的推論走高優先權 stream，訓練走低優先權 stream。每個 op（operator）的資源需求來自離線用 Nsight Compute 做的 profile。

## 4. 排程規則（0:40）

**畫面**：四個條件——HP（high-priority）閒置，或（profile 互補 且 SM 夠 且 在途 BE（best-effort）時間 < DUR_THRESHOLD）。

**講稿**：HP 的 op 一到就送。BE 的 op 要同時滿足三個條件才送：它的 compute/memory 類型和目前 HP 的 op 不同；它需要的 SM 數加上已經在跑的 BE 不超過上限；在途 BE kernel 的總執行時間不超過 DUR_THRESHOLD。最後這條是為了避免一個很長的 BE kernel 擋住之後才到的 HP 請求。

## 5. 移植到 RTX 4070（0:40）

**畫面**：問題 → 解法表（docs/02 第 2 節）：沒有 nvcc（NVIDIA CUDA Compiler）→ g++（GNU C++ Compiler）連結 pip wheel；SM 數寫死 80 → 執行時偵測 46；V100 profile 不能用 → 重新 profiling。

**講稿**：原始程式是給 V100 / A100 和舊版 PyTorch 寫的。我們沒有系統 CUDA toolkit，但 Orion 的 scheduler 和攔截層只有 host code，所以直接用 g++ 連結 pip 套件裡的 CUDA 函式庫。SM 數原本寫死成 V100 的 80，我們改成執行時偵測。profile 也要重做，這部分後面會講。另外我們自己補了 MPS 和 time-slicing 的獨立 process baseline。

## 6. Baseline 結果（1:20）

**畫面**：`results/figures/main_hp_p99.png`（HP p99（99th percentile）/ ideal，對數軸）+ 一行 BE 吞吐摘要。

**講稿**：4 組組合，訓練當 BE、推論當 HP，推論以 40 rps（requests per second）Poisson 到達，每組跑 3 次。縱軸是 HP p99 除以 HP 獨佔 GPU 時的 p99。原版 Orion 是 1.03 到 1.86 倍，同時訓練保有 84 到 93% 的吞吐。Streams 和 time-slicing 是 2 到 3.5 倍；MPS 和 REEF 是 11 到 33 倍，因為它們讓 BE 的大 kernel 直接塞滿 GPU、HP 沒辦法插隊；temporal 以整個 iteration 為單位輪流，HP 根本消化不完請求，延遲爆到幾十秒。和 Streams 相比，Orion 只少 2 到 5 個百分點的 BE 吞吐，就把 p99 從 2 到 3.5 倍壓到接近 1 倍，這就是准入控制的價值。結論和論文一致。

## 7. 發現：DUR_THRESHOLD 單獨調沒有用（0:40）

**畫面**：`results/figures/sweep_latency.png`。

**講稿**：論文把 DUR_THRESHOLD 當主要的調整參數，我們從 10 µs 掃到 3 ms。結果在 400 µs 以下 HP 延遲幾乎是平的，到 1 ms 以上才變差。原因是 BE 已經在低優先權 stream 上，真正傷害 HP 的是「HP 抵達時已經在 SM 上跑、無法搶占的 BE kernel」。我們發現另一個參數「HP 執行時 BE 能用的 SM 上限」比較有效，但原版只在 HP 是訓練時才調它。這是改進 A 的出發點。

## 8. 改進 A：SLO 驅動的 AIMD 控制器（0:50）

**畫面**：控制迴圈虛擬碼（docs/03 A.2）：每 20 個 HP 請求算一次 p95（95th percentile）；超過 SLO → budget 和 SM 上限減半；低於 0.9 × SLO → 慢慢加回去。

**講稿**：我們讓使用者只需要給一個延遲目標，例如 p95 不超過 4.6 ms。scheduler 每完成 20 個 HP 請求就算一次 p95：超標就把 BE 的時間預算和 SM 上限都減半，有餘裕就慢慢加回來，跟 TCP（Transmission Control Protocol）壅塞控制一樣是 AIMD。這樣不用針對每個 workload 手調，負載變了也會自動跟著調整。

## 9. 改進 A 結果（1:00）

**畫面**：`results/figures/adapt_rnet_rnet_timeline.png` + 4 組的「超過 SLO 的請求 %」小表。

**講稿**：實驗讓推論負載從 20 rps 跳到 100 rps 再回到 20 rps。橘線是 BE 優先的靜態設定，超過 SLO 的請求高達 15 到 55%。綠線是我們的控制器，故意從同一個錯誤設定開始，大約 3 秒就把 budget 從 3 ms 降到 200 µs 左右，之後一直守在 SLO 底下，違反比例只剩 0.5 到 8%，跟從預設值開始的藍線結果一樣。換句話說，使用者只需要設延遲目標，不用自己找參數。設定本來就合適時，控制器也不會比較差，HP 有餘裕時還會把 BE 吞吐多拿回約 2%。最後要誠實說明一個限制：BE 是 MobileNetV2 訓練時，所有設定都有 7 到 8% 超標，因為它有長達 3.5 ms、無法搶占的 kernel，這是軟體排程控制不到的下限。

## 10. 改進 B：免 root 的輕量 profiling（0:50）

**畫面**：左右對照表：原版（Nsight Compute、root、名稱比對、數分鐘）vs. orion-lite（occupancy API（Application Programming Interface）+ cudaEvent + 名稱規則、一般使用者、幾秒鐘）。

**講稿**：原版的 profiling 要用 Nsight Compute 讀硬體計數器，在一般電腦上需要 root；還要用一套 kernel 名稱規則把 cuDNN 的多個 kernel 合併成一個 op，這套規則不認得新 GPU 和新版 cuDNN。我們讓 Orion 的 scheduler 在模型單獨執行時自己產生 profile：SM 需求用 CUDA 的 occupancy API 算，時間用 cudaEvent 量，compute/memory 用 kernel 名稱規則判斷。因為就是用攔截到的 op 產生的，順序天然對齊。

## 11. 改進 B 結果（1:10）

**畫面**：三欄：成本（ncu（NVIDIA Nsight Compute 的命令列工具）6–7 分鐘 + root vs. lite 11 秒）；分類一致率（83–97%）；端到端 HP p99 / ideal（原版 ncu 1.03–1.86 vs. lite v3 1.03–1.63，BE 吞吐相同）。

**講稿**：成本上，原版要 root、4 個模型約 6 到 7 分鐘，lite 一般使用者 11 秒就做完。我們也用 ncu 驗證 lite，過程中有三個發現。第一，原版的 roofline 只算 FP32（32-bit floating point），但新 GPU 上 PyTorch 的 conv 走 TF32（TensorFloat-32）tensor core，直接搬過來幾乎所有 op 都會被判成 memory-bound，我們把 tensor core 的運算量加進去才修好。第二，lite 的名稱規則把 depthwise conv 誤判成 compute，修正後分類一致率在 83 到 97%。第三，一開始 lite 的 HP 延遲比原版差 6 到 21%，我們用混合 profile 做 ablation，發現問題不在分類也不在時間，而在 cuDNN op 的 SM 欄位：我們以為填「整張 GPU」是保守，但 scheduler 的檢查是「小於等於」，反而讓大 kernel 全部通過。改成「比整張 GPU 還多」之後，lite 在 4 組都追平或優於原版，HP p99 是 ideal 的 1.03 到 1.63 倍，原版是 1.03 到 1.86 倍。

## 12. 結論與限制（0:40）

**畫面**：三點結論 + 三點限制。

**講稿**：結論有三點。第一，Orion 的 operator 粒度、干擾感知排程在消費級 GPU 上一樣有效，是所有比較對象中唯一把 HP tail latency 壓在 ideal 附近的。第二，改進 A 讓使用者只需要設 SLO，就能在負載變化時守住延遲。第三，改進 B 讓 profiling 不需要 root、只要幾秒鐘。限制是：每張 GPU 只支援一個 HP client；無法搶占已經在跑的 BE kernel，所以延遲有下限；以及 lite 分不出 cuDNN 內部 kernel 的類型。所有程式、資料和圖都在 GitHub 上。謝謝。

---

## 預期 Q&A

| 問題 | 回答重點 |
|---|---|
| 為什麼 REEF 這麼差？ | 這是 Orion repo 為 NVIDIA 重寫的 REEF-N：HP 與 BE 同優先權 stream，沒有 reset-based preemption，BE kernel 進了硬體佇列就無法被越過 |
| Temporal 的數字為什麼是幾千倍？ | open-loop 到達率 40 rps 大於 temporal 能服務的約 10 req/s（requests per second），佇列無限增長，數字只代表「不穩定」 |
| 自適應控制器會不會震盪？ | AIMD 本來就會在邊界附近鋸齒狀探測；用 20 個請求的視窗與 0.9 × SLO 的遲滯區間減少震盪。第一版 margin 0.8 太保守，結果在 repo 裡 |
| lite 和 ncu 分類不一致怎麼辦？ | 不一致主要是 cuDNN pointwise conv；可加入「時間 / 資料量」的線上估計，或只對少數 op 抽樣用 ncu |
| 為什麼不用 MIG？ | RTX 4070 不支援 MIG；而且 MIG 是靜態分割，無法利用 HP 閒置時的資源 |
| 結果可以重現嗎？ | README 的快速開始；`experiments/run.py` + `analyze.py` 產生所有表格與圖 |
