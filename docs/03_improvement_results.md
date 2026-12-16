# 03 — 改進的設計與實驗結果

兩個改進都實作在 Orion 的 C++ scheduler（`src/scheduler/scheduler_eval.cpp`）和攔截層，透過環境變數開關，原本的 CLI（Command-Line Interface）與行為都不變。

| | 改進 A：SLO（Service Level Objective）自適應的 BE（best-effort）准入控制 | 改進 B：免 root 的輕量 profiling（orion-lite） |
|---|---|---|
| 解決的問題 | 原版靠離線手調的靜態 `DUR_THRESHOLD`；負載一變就失準 | 原版要 Nsight Compute、root 權限、名稱比對腳本，換 GPU（Graphics Processing Unit）/ 框架版本就壞 |
| 開關 | `ORION_ADAPTIVE=1 ORION_SLO_MS=… [ORION_ADAPT_SM=1]` | `ORION_GEN_PROFILE=<prefix>` + `kernel_file: "auto"` |
| 程式 | `struct AdaptiveBudget` | `gen_schedule()` / `classify_op()` / `gen_write()`，攔截層 `client_waiting_iter` |

**重點**

- **A**：使用者只需要設 SLO。控制器從預設或 aggressive 設定開始都會收斂到同一個操作點：aggressive 靜態設定有 14.6–55.3% 的請求超過 SLO，A 只有 0.5–7.9%。設定本來就合適時，A 不會更差，HP（high-priority）有餘裕時還會把 BE 吞吐多拿回 1.7%。
- **B**：一般使用者 11 秒就能產生 4 個模型的 profile（ncu（NVIDIA Nsight Compute 的命令列工具）要 root、6–7 分鐘）。分類與 ncu 的一致率 83–97%，端到端 HP p99（99th percentile）/ ideal 為 1.03–1.63×，原版 ncu 是 1.03–1.86×，BE 吞吐相同。
- 驗證過程中找到並修正了三個問題：原版 roofline 不認得 TF32（TensorFloat-32）tensor core；lite 把 depthwise conv（convolution）誤判成 compute；lite 的 library op（operator）SM（Streaming Multiprocessor）預設值會被 `≤` 檢查放行。

---

## 改進 A：SLO 驅動的自適應 BE 准入控制

### A.1 動機：在 RTX 4070 上，`DUR_THRESHOLD` 單獨調並不夠

我們先對原版的 BE 時間上限 `DUR_THRESHOLD`（`--orion_max_be_duration`）做掃描（40 rps（requests per second），4 組 workload，見 [02](02_baseline_results.md) 與 `results/sweep_table.md`）：

![sweep latency](../results/figures/sweep_latency.png)

- 10 µs ~ 400 µs 之間 HP p95（95th percentile）/p99 幾乎**平的**；到 1–3 ms 才明顯變差（ResNet50/ResNet50：p99 10.6 → 17.3 ms），BE throughput 只多約 5–7%。
- 原因：BE kernel 跑在低優先權 stream，HP 的 thread block 本來就會優先被派發；在途 BE kernel 的「數量」不是主要干擾來源，**HP 抵達時已經在 SM 上跑、無法搶占的 BE kernel** 才是。
- 在 100 rps 的高負載下，把 budget 降到 25 µs 仍然有 1.7× 的 p99 差距（22.5 vs 13.5 ms ideal）。
- 另一個旋鈕 **`sm_threshold`**（HP 正在跑時，准許同時執行的 BE op 的 SM 數上限）在原版中**只有 HP 是訓練工作時才會調整**（以 iteration 時間做二分搜尋）；HP 是推論時固定為整張 GPU（46）。我們實測把它降低能把 100 rps 下的 HP service p95 從 4.84 降到 4.0 ms，而 BE throughput 不變（`results/probe100/`；這組探測和掃描都用修正前的 lite v1 profile）。

→ 結論：真正有用的控制需要**同時**調整「在途 BE 時間上限」和「HP 執行期間的 BE SM 上限」，而且最佳值隨負載變化，靜態值很難兼顧。

### A.2 設計

```
每完成 W(=20) 個 HP 請求 → 計算這個視窗的 service-time p95
   p95 > SLO              → budget ×= 0.5 , sm_cap ×= 0.5      (乘法遞減，快速保護 HP)
   p95 < SLO × margin     → budget += 50µs, sm_cap += 4 SM    (加法遞增，慢慢拿回 BE 吞吐)
   否則                    → 不動
budget ∈ [10 µs, 3 ms]，sm_cap ∈ [0, 46]
```

- **AIMD**（Additive Increase / Multiplicative Decrease，類似 TCP（Transmission Control Protocol）壅塞控制）：違規時快速退讓、安全時緩慢探測，穩定且不需要模型。
- **訊號**：scheduler 端量到的 HP **service time**（從 scheduler 看到該請求第一個 op 到最後一個 op 完成），不需要改 client，也不受 Python 端排隊雜訊影響。
- **SLO** 以 service time p95 定義：ideal p95 × ~1.25（ResNet50 4.6 ms，MobileNetV2 3.2 ms）。
- `margin` 第一版用 0.8，結果因為 0.8 × SLO 已經 ≈ ideal p95，控制器幾乎無法往回放寬（卡在保守端）；改為 **0.9** 之後行為正確。margin 0.8 的結果保留在 `results/archive_lite_v1/adapt/orion_adapt_margin08/`。
- 所有參數都是環境變數：`ORION_SLO_MS`、`ORION_ADAPT_WINDOW`、`ORION_ADAPT_AI`、`ORION_ADAPT_MD`、`ORION_ADAPT_MARGIN`、`ORION_ADAPT_MIN/MAX`、`ORION_ADAPT_SM`、`ORION_ADAPT_SM_STEP`；`ORION_ADAPT_LOG` / `ORION_HP_LOG` 輸出控制軌跡與每個請求的 service time。

### A.3 實驗設定

- HP 到達率分三段：**20 rps（15 s）→ 100 rps（15 s）→ 20 rps（15 s）**，共 2100 個請求（`experiments/arrivals_phased.json`，Poisson，固定 seed）。
- 4 組 workload（BE 訓練 × HP 推論），profile 使用 orion-lite v3（改進 B 的最終版），每個設定跑 **3 次**。
- 比較：
  - **static default**：原版 Orion 預設（budget 160 µs / 100 µs，SM 上限 46）
  - **static aggressive**：budget 3 ms，SM 46（BE 優先）
  - **static conservative**：budget 25 µs，SM 0（HP 優先；這是我們事後從 probe 找到的設定）
  - **adaptive (A)，起點 = default**：初始值同 static default，之後自動調整
  - **adaptive (A)，起點 = aggressive**：初始值同 static aggressive，測試控制器能不能自己從錯誤設定修回來
- 控制器參數 4 組都一樣：window 20、MD（Multiplicative Decrease）×0.5、AI（Additive Increase）+50 µs / +4 SM、margin 0.9、budget ∈ [10 µs, 3 ms]。

### A.4 結果

![adaptive timeline](../results/figures/adapt_rnet_rnet_timeline.png)

（灰底 = 100 rps 階段。上：HP service time 的滑動 p95；中、下：控制器即時選擇的 budget 與 SM 上限。其他 3 組的圖在 `results/figures/adapt_*_timeline.png`。）

**超過 SLO 的請求 % / BE it/s（iterations per second；3 次平均 ± 標準差，`results/adapt_table.md`）**

| Workload (BE / HP) | SLO | static default | static aggressive | static conservative | **A，起點 default** | **A，起點 aggressive** |
|---|---|---|---|---|---|---|
| ResNet50 / ResNet50 | 4.6 ms | 0.6 / 9.17 | 55.3 / 9.40 | 0.6 / 9.15 | 0.7 / 9.23 | 1.6 / 9.23 |
| ResNet50 / MobileNetV2 | 3.2 ms | 0.1 / 10.23 | 22.8 / 10.49 | 0.1 / 10.21 | 0.3 / **10.40** | 0.5 / **10.43** |
| MobileNetV2 / ResNet50 | 4.6 ms | 7.4 / 9.92 | 55.3 / 10.16 | 7.0 / 9.82 | 8.1 / 9.80 | 7.9 / 9.83 |
| MobileNetV2 / MobileNetV2 | 3.2 ms | 3.9 / 11.03 | 14.6 / 11.28 | 3.4 / 10.97 | 3.8 / 11.01 | 3.9 / 11.03 |

違反比例的標準差在 0.0–1.2 個百分點，BE 的標準差 ≤ 0.03 it/s。

**觀察**

1. **控制器不論從哪裡開始都會收斂到同一個操作點。**從 aggressive（3 ms、SM 46）開始的版本約 3 秒內就把 budget 降到約 200 µs（上圖綠線），違反 SLO 的比例從靜態 aggressive 的 14.6–55.3% 降到 0.5–7.9%，跟從 default 開始的結果幾乎一樣。使用者只需要設 SLO，不需要找 `DUR_THRESHOLD`。
2. **設定本來就好時，A 不會更差，還會把餘裕還給 BE。**搭配 lite v3 時，原版 default 已經很保守（BE 的 cuDNN（CUDA Deep Neural Network library）op 在 HP 執行時不准入）。A 的違反比例和 default 相同（差距 ≤ 1 個百分點），在 HP 有餘裕的 ResNet50 / MobileNetV2 上把 BE 吞吐提高 1.7%（10.23 → 10.40），代價是 service p95 從 1.87 升到 2.53 ms，仍遠低於 3.2 ms 的 SLO。
3. **有一個下限是控制不到的。**MobileNetV2 訓練 / ResNet50 推論這組，所有設定（包括最保守的 SM 0、25 µs）都有 7–8% 的請求超過 SLO。原因是 MobileNetV2 訓練有長達 3.5 ms 的 kernel（ncu 量測），HP 抵達時如果正好有一個在跑，就只能等它結束。A 在這組沒有幫助，BE 也少了約 1%。
4. **設定錯誤時才看得出 A 的價值。**修正前的 lite v2 讓 BE 的大型 cuDNN op 在 HP 執行時也能進來，等於一個「太寬鬆的靜態設定」。在這個情況下（每組 1 次，`results/archive_lite_v2/adapt_table.md`）：

| Workload (BE / HP) | static default（v2） | **A（v2）** | static conservative（v2） |
|---|---|---|---|
| ResNet50 / ResNet50 | 10.1 / 9.19 | **0.8 / 9.23** | 0.3 / 9.14 |
| ResNet50 / MobileNetV2 | 2.3 / 10.21 | **0.7 / 10.35** | 0.1 / 10.21 |
| MobileNetV2 / ResNet50 | 21.6 / 9.92 | **7.3 / 9.79** | 7.6 / 9.81 |
| MobileNetV2 / MobileNetV2 | 6.9 / 11.08 | **3.7 / 10.99** | 3.9 / 10.95 |

（超過 SLO 的請求 % / BE it/s）A 把違反比例從 2.3–21.6% 降到 0.7–7.3%，BE 吞吐與 default 相差 −1.3% 到 +1.4%。

### A.5 限制與討論

- **A 是安全網，不是加速器。**在 RTX 4070 上可交換的空間本來就窄：HP 在 40–100 rps 時只用 GPU 的一小部分，BE 被 colocate 後仍保有約 84–94% 的單獨吞吐。所以 A 的收益是「不用手調、設定錯了會自己修正、負載變了會跟著調」，而不是大幅提高 BE 吞吐。
- 最低可達延遲受限於「HP 抵達時正在執行、不可搶占的 BE kernel」（觀察 3）；要更進一步需要 kernel 切割或搶占（如 REEF 的 reset-based preemption），超出本專題範圍。
- 控制的是 scheduler 端的 service time，不是 client 端的端到端延遲（後者還包含排隊）。
- AIMD 會在 SLO 附近鋸齒狀探測（圖中的 budget / SM 曲線），20 個請求的視窗與 0.9 × SLO 的遲滯區間可以減少震盪，但控制器參數沒有做系統化調參。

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
| op 切分 / 對齊 | ncu kernel 列表 + 名稱規則合併 | 直接用攔截層看到的 op（1 個 cuDNN/cuBLAS（CUDA Basic Linear Algebra Subprograms）呼叫 = 1 op），**順序天然一致** |
| SM 需求 | grid ÷ (由 regs（registers）/ smem（shared memory）/ threads 算出的每 SM block 數) | grid ÷ `cudaOccupancyMaxActiveBlocksPerMultiprocessor()`（CUDA（Compute Unified Device Architecture）runtime 直接算，含 Ada 的實際限制）；cuDNN/cuBLAS 呼叫看不到 launch config → 標成 `max_sms + 1`（佔滿整張 GPU 以上，HP 執行時不准入；見 B.4 發現 3） |
| 執行時間 | Nsight Systems / ncu | 在 op 前後插入 `cudaEvent` 計時（獨跑、同步），取多個 iteration 的中位數 |
| compute / memory | FLOP（Floating-Point Operation）與 DRAM（Dynamic Random-Access Memory）bytes → arithmetic intensity vs. roofline knee | `cudaFuncGetName()` 取 kernel 名稱 + API（Application Programming Interface）類型的規則：conv/GEMM（General Matrix Multiplication）/cuBLAS → compute；element-wise / BN（Batch Normalization）/ pool / reduce / optimizer → memory；其他 → 不明（-1） |
| iteration 邊界 / `num_kernels` | 需要人工填 | client 呼叫 `block(it)` 時攔截層設定 `client_waiting_iter`，scheduler 自動偵測 |
| 權限 / 時間 | root；每個模型數分鐘 | **一般使用者；每個模型 2–4 秒** |

### B.3 結果

**profiling 成本**（`experiments/gen_lite_profiles.sh`）：

| 模型 | op 數 / iteration | orion-lite 時間 |
|---|---|---|
| ResNet50 推論 bs4（bs：batch size） | 174 | 2.0 s |
| MobileNetV2 推論 bs4 | 151 | 1.8 s |
| ResNet50 訓練 bs32 | 465 | 3.8 s |
| MobileNetV2 訓練 bs64 | 418 | 3.7 s |

**與原版 ncu profile 的一致性、以及兩者驅動 Orion 的端到端結果**：見 B.4。

### B.4 orion-lite vs. 原版 ncu profile

**怎麼得到「原版」profile。**`sudo profiling/rtx4070/run_ncu.sh` 用 Nsight Compute 2024.1 收集原版 Orion 需要的 metric（duration、launch config、occupancy limits、SM / DRAM throughput、FP32（32-bit floating point）add/mul（multiply）/fma（fused multiply-add）、DRAM bytes，另加 tensor pipe 指令數）。4 個模型合計約 6–7 分鐘，而且需要 root。原版的名稱比對腳本不認得 Ada / cuDNN 9 的 kernel，所以 `profiling/rtx4070/build_ncu_profiles.py` 改用 orion-lite 的 op trace 對齊：
- 一般 kernel：用 mangled name 一對一對齊。
- cuDNN / cuBLAS 呼叫：對應到兩個對齊點之間的那串 kernel。

每個 kernel 再套原版的規則：roofline 分類、`ceil(grid / blocks_per_SM)`、ncu duration。library op 取 SM 最大值、duration 加總，再用原版的 `get_profile` 合併分類。

**發現 1：原版 roofline 直接搬到 Ada 會誤判。**PyTorch 預設讓 FP32 conv/GEMM 走 **TF32 tensor core**（`cutlass_80_tensorop_s1688gemm…`）。這類 kernel 幾乎不執行 FP32 SASS（Streaming ASSembler）指令，所以只算 FP32 FLOPs 的 arithmetic intensity 接近 0，被判成 memory-bound。原版在 V100（沒有 TF32）上設計，所以沒遇到這個問題。照原樣搬過來的結果：ResNet50 推論 174 個 op 中只有 11 個被判成 compute，MobileNetV2 推論一個也沒有。我們把 tensor pipe 指令換算成 FLOPs（每個 HMMA.1688.F32.TF32 warp 指令 = 2048 FLOP）再算 AI（arithmetic intensity），roofline knee 用 RTX 4070 的 29.1 TFLOP/s ÷ 504 GB/s ≈ 57.8 FLOP/B。以下的「ncu profile」都是指修正後的版本；照原樣的版本保留在 `rtx4070_ncu_naive/`。

**發現 2：用 ncu 驗證後，修掉 lite 規則的一個錯誤。**lite 第一版碰到名稱含 `conv` 就判成 compute，但 PyTorch 的 `DepthwiseConv2d` kernel 實際上是 memory-bound（ncu 量到的 AI 很低、DRAM 使用率高）。MobileNetV2 大量使用 depthwise conv，所以第一版在 MobileNetV2 上的一致率只有 69–74%。加上 `depthwise → memory` 這條規則（lite v2）後提升到 83–88%。v1 的結果保留在 `results/archive_lite_v1/`。

**分類一致率（lite v2/v3 vs. ncu，以 op 為單位，`results/profiles/lite_vs_ncu.json`）**

| 模型 | op 數 | ncu kernel 數 | 一致率（全部） | 一致率（ncu 有判定的 op） | 一致率（依執行時間加權） | 對照：未修正 roofline 的一致率 |
|---|---|---|---|---|---|---|
| ResNet50 推論 bs4 | 174 | 215 | 82% | **97%** | 94% | 70% |
| MobileNetV2 推論 bs4 | 151 | 157 | 72% | **88%** | 71% | 71% |
| ResNet50 訓練 bs32 | 465 | 665 | 80% | **90%** | 90% | 62% |
| MobileNetV2 訓練 bs64 | 418 | 472 | 72% | **83%** | 85% | 71% |

- 「全部」比較低，是因為 ncu 有 15–18% 的 op 判成 −1（沒有 FP32 指令，SM% 和 DRAM% 也都 < 60%，例如很小的 elementwise kernel）。lite 把這些 op 判成 memory；Orion 對 −1 的處理和 memory 相同，都不會被當成 compute 而跟 memory op 配對。
- 剩下的不一致幾乎都是 **cuDNN 的 1×1（pointwise）conv**：小 batch 時實際上是 memory-bound，但 lite 只看得到 `cudnnBackendExecute` 這個 API，沒辦法區分。這是不讀硬體計數器的根本限制，也是改進的方向，例如用執行時間 ÷ 輸入大小來估計。

**SM 需求與執行時間**

- 一般 kernel op 的 SM 需求：lite（occupancy API）和 ncu（occupancy limits）**100% 完全相同**。
- cuDNN / cuBLAS op：lite 看不到 launch config，只能給一個固定值（見下方發現 3）。
- 執行時間：lite / ncu 的中位數比例是 0.80–0.89。ncu replay 時每個 kernel 都會清 cache、序列化，所以時間偏長；lite 的 cudaEvent 計時比較接近實際執行。

**成本**：ncu 4 個模型約 6–7 分鐘並且需要 root，加上我們自己寫的 400 行對齊腳本；lite 4 個模型合計約 11 秒，一般使用者就能跑，op 順序天然對齊。

**兩種 profile 驅動 Orion 的端到端結果**（40 rps，各 3 次，數字是 HP p99 / ideal 和 BE / alone）：

| Workload（BE / HP） | Orion (ncu) | lite v2 | **lite v3（最終版）** | 混合：ncu + lite 分類 | 混合：lite v2 + ncu duration |
|---|---|---|---|---|---|
| ResNet50 / ResNet50 | 1.03 (0.84) | 1.14 (0.84) | **1.03** (0.84) | 1.05 (0.84) | 1.16 (0.84) |
| ResNet50 / MobileNetV2 | 1.24 (0.92) | 1.44 (0.92) | **1.14** (0.92) | 1.26 (0.92) | 1.42 (0.93) |
| MobileNetV2 / ResNet50 | 1.15 (0.85) | 1.23 (0.85) | **1.14** (0.85) | 1.27 (0.85) | 1.31 (0.85) |
| MobileNetV2 / MobileNetV2 | 1.86 (0.93) | 2.26 (0.94) | **1.63** (0.93) | 2.16 (0.93) | 2.24 (0.93) |

**發現 3：lite v2 比原版差，原因是 cuDNN / cuBLAS op 的 SM 欄位，不是分類，也不是時間。**lite v2 的 HP p99 在 4 組都比原版高 6–21%（差距大於 3 次之間的標準差），BE 吞吐一樣。我們做了兩個混合 profile 的 ablation（`experiments/run_ablation.sh`，`results/ablation/`）：
- **lite v2 + ncu 的 duration**：結果和 lite v2 幾乎一樣 → lite 量到的時間比較短（0.80–0.89×）**不是**原因。
- **ncu + lite 的分類**（SM、duration 都用 ncu）：BE 是 ResNet50 的兩組回到原版水準（1.05 / 1.26 vs. 1.03 / 1.24）→ 主要差距在 SM 欄位。BE 是 MobileNetV2 的兩組只回來一部分，因為 MobileNetV2 的 pointwise conv 分類不一致也有影響。

查看 scheduler 後確認機制：BE op 准入時檢查 `size + sm_used ≤ sm_threshold`，HP 是推論時 `sm_threshold` = 46。ncu 算出來大型 conv 的 SM 需求常常**超過 46**（grid 比整張 GPU 一次能容納的 block 數還多），所以 HP 執行時這些 BE op 一律不准入。lite v2 看不到 library op 的 launch config，原本填 46 以為是「保守」，結果**剛好通過** `≤ 46` 的檢查。ResNet50 訓練有 267 個 library op，ncu 說其中 232 個需要 > 46 SM，佔整個 iteration 73% 的執行時間；這些大 kernel 在 lite v2 下都可以跟 HP 同時跑。

**lite v3 的修正**：把 library op 標成 `max_sms + 1`（佔滿整張 GPU 以上，HP 執行時不准入）。修正後 4 組的 HP p99 都**等於或優於原版 ncu**（1.03–1.63× vs. 1.03–1.86×），BE 吞吐完全相同。lite v3 比原版還好一點，因為它也擋下了 ncu 判定 ≤ 46 SM 的少數 library op，而這些 op 擋下來對 BE 吞吐沒有可量測的影響。

這個例子也說明：**profile 的每個欄位不是獨立的「量測值」，而是和排程規則一起決定行為**；「保守」的預設值要對照排程規則來定。lite v2 的結果保留在 `results/archive_lite_v2/`。


