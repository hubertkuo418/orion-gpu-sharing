# 03 — 改進的設計與實驗結果

兩個改進都實作在 Orion 的 C++ scheduler（`src/scheduler/scheduler_eval.cpp`）和攔截層，透過環境變數開關，原本的 CLI 與行為都不變。

| | 改進 A：SLO 自適應的 BE 准入控制 | 改進 B：免 root 的輕量 profiling（orion-lite） |
|---|---|---|
| 解決的問題 | 原版靠離線手調的靜態 `DUR_THRESHOLD`；負載一變就失準 | 原版要 Nsight Compute、root 權限、名稱比對腳本，換 GPU / 框架版本就壞 |
| 開關 | `ORION_ADAPTIVE=1 ORION_SLO_MS=… [ORION_ADAPT_SM=1]` | `ORION_GEN_PROFILE=<prefix>` + `kernel_file: "auto"` |
| 程式 | `struct AdaptiveBudget` | `gen_schedule()` / `classify_op()` / `gen_write()`，攔截層 `client_waiting_iter` |

---

## 改進 A：SLO 驅動的自適應 BE 准入控制

### A.1 動機：在 RTX 4070 上，`DUR_THRESHOLD` 單獨調並不夠

我們先對原版的 BE 時間上限 `DUR_THRESHOLD`（`--orion_max_be_duration`）做掃描（40 rps，4 組 workload，見 [02](02_baseline_results.md) 與 `results/sweep_table.md`）：

![sweep latency](../results/figures/sweep_latency.png)

- 10 µs ~ 400 µs 之間 HP p95/p99 幾乎**平的**；到 1–3 ms 才明顯變差（ResNet50/ResNet50：p99 10.6 → 17.3 ms），BE throughput 只多約 5–7%。
- 原因：BE kernel 跑在低優先權 stream，HP 的 thread block 本來就會優先被派發；在途 BE kernel 的「數量」不是主要干擾來源，**HP 抵達時已經在 SM 上跑、無法搶占的 BE kernel** 才是。
- 在 100 rps 的高負載下，把 budget 降到 25 µs 仍然有 1.7× 的 p99 差距（22.5 vs 13.5 ms ideal）。
- 另一個旋鈕 **`sm_threshold`**（HP 正在跑時，准許同時執行的 BE op 的 SM 數上限）在原版中**只有 HP 是訓練工作時才會調整**（以 iteration 時間做二分搜尋）；HP 是推論時固定為整張 GPU（46）。我們實測把它降低能把 100 rps 下的 HP service p95 從 4.84 降到 4.0 ms，而 BE throughput 不變（`results/probe100/`）。

→ 結論：真正有用的控制需要**同時**調整「在途 BE 時間上限」和「HP 執行期間的 BE SM 上限」，而且最佳值隨負載變化，靜態值很難兼顧。

### A.2 設計

```
每完成 W(=20) 個 HP 請求 → 計算這個視窗的 service-time p95
   p95 > SLO              → budget ×= 0.5 , sm_cap ×= 0.5      (乘法遞減，快速保護 HP)
   p95 < SLO × margin     → budget += 50µs, sm_cap += 4 SM    (加法遞增，慢慢拿回 BE 吞吐)
   否則                    → 不動
budget ∈ [10 µs, 3 ms]，sm_cap ∈ [0, 46]
```

- **AIMD**（類似 TCP 壅塞控制）：違規時快速退讓、安全時緩慢探測，穩定且不需要模型。
- **訊號**：scheduler 端量到的 HP **service time**（從 scheduler 看到該請求第一個 op 到最後一個 op 完成），不需要改 client，也不受 Python 端排隊雜訊影響。
- **SLO** 以 service time p95 定義：ideal p95 × ~1.25（ResNet50 4.6 ms，MobileNetV2 3.2 ms）。
- `margin` 第一版用 0.8，結果因為 0.8 × SLO 已經 ≈ ideal p95，控制器幾乎無法往回放寬（卡在保守端）；改為 **0.9** 之後行為正確。兩版結果都保留（`orion_adapt_margin08`）。
- 所有參數都是環境變數：`ORION_SLO_MS`、`ORION_ADAPT_WINDOW`、`ORION_ADAPT_AI`、`ORION_ADAPT_MD`、`ORION_ADAPT_MARGIN`、`ORION_ADAPT_MIN/MAX`、`ORION_ADAPT_SM`、`ORION_ADAPT_SM_STEP`；`ORION_ADAPT_LOG` / `ORION_HP_LOG` 輸出控制軌跡與每個請求的 service time。

### A.3 實驗設定

- HP 到達率分三段：**20 rps（15 s）→ 100 rps（15 s）→ 20 rps（15 s）**，共 2100 個請求（`experiments/arrivals_phased.json`，Poisson，固定 seed）。
- 4 組 workload（BE 訓練 × HP 推論），profile 使用 orion-lite（改進 B）。
- 比較：
  - **static default**：原版 Orion 預設（budget 160 µs / 100 µs，SM 上限 46）
  - **static aggressive**：budget 3 ms，SM 46（BE 優先）
  - **static conservative**：budget 25 µs，SM 0（HP 優先；這是我們事後從 probe 找到的設定）
  - **adaptive (A)**：初始值 = static default，自動調整

### A.4 結果

![adaptive timeline](../results/figures/adapt_rnet_rnet_timeline.png)

（灰底 = 100 rps 階段。上：HP service time 的滑動 p95；中、下：控制器即時選擇的 budget 與 SM 上限。）

| Workload (BE / HP) | 系統 | SLO (ms) | service p95 (ms) | **超過 SLO 的請求 %** | client p99 (ms) | BE it/s |
|---|---|---|---|---|---|---|
| ResNet50 / ResNet50 | static default | 4.6 | 4.85 | 7.9 | 11.86 | 9.39 |
| | static aggressive | 4.6 | 6.43 | 62.5 | 21.43 | 9.61 |
| | static conservative | 4.6 | 3.98 | 0.3 | 10.30 | 9.32 |
| | **adaptive (A)** | 4.6 | 4.15 | **0.9** | 11.22 | **9.41** |
| ResNet50 / MobileNetV2 | static default | 3.2 | 2.66 | 1.1 | 4.69 | 10.46 |
| | static aggressive | 3.2 | 4.06 | 23.4 | 9.01 | 10.70 |
| | static conservative | 3.2 | 1.88 | 0.0 | 3.72 | 10.41 |
| | **adaptive (A)** | 3.2 | 2.46 | **0.6** | 4.81 | **10.55** |
| MobileNetV2 / ResNet50 | static default | 4.6 | 5.81 | 17.5 | 14.54 | 10.19 |
| | static aggressive | 4.6 | 7.02 | 58.3 | 21.46 | 10.43 |
| | static conservative | 4.6 | 4.87 | 6.2 | 12.73 | 10.03 |
| | **adaptive (A)** | 4.6 | 4.82 | **6.1** | 11.83 | 10.03 |
| MobileNetV2 / MobileNetV2 | static default | 3.2 | 3.66 | 7.2 | 6.65 | 11.30 |
| | static aggressive | 3.2 | 4.19 | 15.0 | 7.43 | 11.55 |
| | static conservative | 3.2 | 2.88 | 3.7 | 5.37 | 11.19 |
| | **adaptive (A)** | 3.2 | 2.80 | **3.1** | 4.91 | 11.24 |

（完整表格含 margin 0.8 版本：`results/adapt_table.md`；每組 1 次執行。）

**觀察**

1. 原版靜態預設在 4 組中有 3 組違反 SLO 的比例 > 5%（最高 17.5%）；「aggressive」BE 只多 2–4%，卻有 15–63% 的請求超過 SLO。
2. **自適應版本在 4 組都把違規比例壓在 ≈ p95 SLO 所允許的 5% 左右（0.6–6.1%）**，而且是用**同一組控制參數**，不需要針對 workload 調整 budget。
3. 自適應版本的 BE throughput 與原版預設差距在 ±1.6% 內（4 組中 3 組持平或更高），比 conservative 略高或相同。
4. 從時間軸可以看到：進入 100 rps 階段後控制器把 budget 從 80 µs 降到 10 µs、SM 上限從 23 降到 ~2；負載回到 20 rps 後再慢慢放寬。

### A.5 限制與討論

- **在 RTX 4070 上可交換的空間本來就窄**：HP 在 40–100 rps 時只用 GPU 的 16–40%，BE 被 colocate 後仍保有 87–97% 的單獨吞吐，所以控制的收益主要在「**穩定守住 SLO、免手調**」，而不是大幅提高 BE throughput。
- 最低可達延遲受限於「HP 抵達時正在執行、不可搶占的 BE kernel」；要更進一步需要 kernel 切割或搶占（如 REEF 的 reset-based preemption），超出本專題範圍。
- 控制的是 service time，不是 client 端的端到端延遲（後者還包含排隊）。client p99 也同步下降，但不是直接控制目標。
- 每組只跑 1 次；控制器參數（W、AI、MD、margin）沒有做系統化調參。

---

## 改進 B：免 root 的輕量 profiling（orion-lite）

### B.1 動機

原版 Orion 的離線 profiling 流程：`ncu`（需要 GPU performance counter 權限，消費級 GPU 預設只有 root 可讀）→ `process_ncu.py` → `get_num_blocks.py`（預設 V100 參數）→ `roofline_analysis.py`（需手填 roofline knee）→ `generate_file_updated.py`（**用 kernel 名稱字串比對**把 cuDNN 內部 kernel 合併成 operator，名單只涵蓋 Volta/Ampere/Hopper 與舊版 cuDNN）。

在 RTX 4070 + PyTorch 2.11 + cuDNN 9 上直接套用會遇到：

1. 一般使用者沒有 counter 權限（`ERR_NVGPUCTRPERM`）。
2. Ada（`sm89_*`）與 cuDNN 9 的 kernel 名稱不在比對規則內 → 合併錯誤 → profile 行數與 Orion 攔截到的 op 數對不上，scheduler 的 `op_info` 會錯位（甚至 iteration 邊界判斷錯誤）。
3. 每個模型 / batch size 要跑數分鐘以上。

### B.2 設計

讓 **Orion 自己的 scheduler** 在「單一 client 獨跑」時順便產生 profile —— 天然與攔截順序一一對齊：

| 欄位 | 原版（ncu） | orion-lite |
|---|---|---|
| op 切分 / 對齊 | ncu kernel 列表 + 名稱規則合併 | 直接用攔截層看到的 op（1 個 cuDNN/cuBLAS 呼叫 = 1 op），**順序天然一致** |
| SM 需求 | grid ÷ (由 regs / smem / threads 算出的每 SM block 數) | grid ÷ `cudaOccupancyMaxActiveBlocksPerMultiprocessor()`（CUDA runtime 直接算，含 Ada 的實際限制）；cuDNN/cuBLAS 呼叫看不到 launch config → 保守視為整張 GPU |
| 執行時間 | Nsight Systems / ncu | 在 op 前後插入 `cudaEvent` 計時（獨跑、同步），取多個 iteration 的中位數 |
| compute / memory | FLOP 與 DRAM bytes → arithmetic intensity vs. roofline knee | `cudaFuncGetName()` 取 kernel 名稱 + API 類型的規則：conv/GEMM/cuBLAS → compute；element-wise / BN / pool / reduce / optimizer → memory；其他 → 不明（-1） |
| iteration 邊界 / `num_kernels` | 需要人工填 | client 呼叫 `block(it)` 時攔截層設定 `client_waiting_iter`，scheduler 自動偵測 |
| 權限 / 時間 | root；每個模型數分鐘 | **一般使用者；每個模型 2–4 秒** |

### B.3 結果

**profiling 成本**（`experiments/gen_lite_profiles.sh`）：

| 模型 | op 數 / iteration | orion-lite 時間 |
|---|---|---|
| ResNet50 推論 bs4 | 174 | 2.0 s |
| MobileNetV2 推論 bs4 | 151 | 1.8 s |
| ResNet50 訓練 bs32 | 465 | 3.8 s |
| MobileNetV2 訓練 bs64 | 418 | 3.7 s |

**與原版 ncu profile 的一致性、以及兩者驅動 Orion 的端到端結果**：見 B.4（待 Nsight Compute 結果）。

### B.4 orion-lite vs. 原版 ncu profile

（待補：分類一致率、SM / duration 誤差、兩種 profile 的 HP p99 與 BE throughput 比較）
