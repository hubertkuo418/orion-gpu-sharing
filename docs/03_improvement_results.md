# 03 — 改進 A：SLO 驅動的自適應 BE 准入控制

改進實作在 Orion 的 C++ scheduler（`src/scheduler/scheduler_eval.cpp`），透過環境變數開關，原本的 CLI 與行為都不變。

| | 改進 A：SLO 自適應的 BE 准入控制 |
|---|---|
| 解決的問題 | 原版靠離線手調的靜態 `DUR_THRESHOLD`；負載一變就失準 |
| 開關 | `ORION_ADAPTIVE=1 ORION_SLO_MS=… [ORION_ADAPT_SM=1]` |
| 程式 | `struct AdaptiveBudget` |

**重點**

- 使用者只需要設 SLO。控制器從預設或 aggressive 設定開始都會收斂到同一個操作點：aggressive 靜態設定有 14.6–55.3% 的請求超過 SLO，A 只有 0.5–7.9%。
- 設定本來就合適時，A 不會更差，HP 有餘裕時還會把 BE 吞吐多拿回 1.7%。
- 靜態設定太寬鬆時（早期 profile 版本，見 A.4 觀察 4），A 把超過 SLO 的比例從 2.3–21.6% 降到 0.7–7.3%。

---

### A.1 動機：在 RTX 4070 上，`DUR_THRESHOLD` 單獨調並不夠

我們先對原版的 BE 時間上限 `DUR_THRESHOLD`（`--orion_max_be_duration`）做掃描（40 rps（requests per second），4 組 workload，見 [02](02_baseline_results.md) 與 `results/sweep_table.md`）：

![sweep latency](../results/figures/sweep_latency.png)

- 10 µs ~ 400 µs 之間 HP p95（95th percentile）/p99 幾乎**平的**；到 1–3 ms 才明顯變差（ResNet50/ResNet50：p99 10.6 → 17.3 ms），BE throughput 只多約 5–7%。
- 原因：BE kernel 跑在低優先權 stream，HP 的 thread block 本來就會優先被派發；在途 BE kernel 的「數量」不是主要干擾來源，**HP 抵達時已經在 SM 上跑、無法搶占的 BE kernel** 才是。
- 在 100 rps 的高負載下，把 budget 降到 25 µs 仍然有 1.7× 的 p99 差距（22.5 vs 13.5 ms ideal）。
- 另一個旋鈕 **`sm_threshold`**（HP 正在跑時，准許同時執行的 BE op 的 SM 數上限）在原版中**只有 HP 是訓練工作時才會調整**（以 iteration 時間做二分搜尋）；HP 是推論時固定為整張 GPU（46）。我們實測把它降低能把 100 rps 下的 HP service p95 從 4.84 降到 4.0 ms，而 BE throughput 不變（`results/probe100/`；這組探測和掃描都用早期版本的 profile，只用來看趨勢）。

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
- 4 組 workload（BE 訓練 × HP 推論），每個設定跑 **3 次**。
- profile 使用移植時以 Orion 攔截層 trace 產生的 profile（最終版 v3，見 [02](02_baseline_results.md) §2），cuDNN / cuBLAS op 的 SM 需求標成 `max_sms + 1`，HP 執行時不准入。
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
2. **設定本來就好時，A 不會更差，還會把餘裕還給 BE。**搭配 v3 profile 時，原版 default 已經很保守（BE 的 cuDNN op 在 HP 執行時不准入）。A 的違反比例和 default 相同（差距 ≤ 1 個百分點），在 HP 有餘裕的 ResNet50 / MobileNetV2 上把 BE 吞吐提高 1.7%（10.23 → 10.40），代價是 service p95 從 1.87 升到 2.53 ms，仍遠低於 3.2 ms 的 SLO。
3. **有一個下限是控制不到的。**MobileNetV2 訓練 / ResNet50 推論這組，所有設定（包括最保守的 SM 0、25 µs）都有 7–8% 的請求超過 SLO。原因是 MobileNetV2 訓練有長達 3.5 ms 的 kernel（ncu 量測），HP 抵達時如果正好有一個在跑，就只能等它結束。A 在這組沒有幫助，BE 也少了約 1%。
4. **設定錯誤時才看得出 A 的價值。**早期的 v2 profile 把 cuDNN / cuBLAS op 的 SM 需求填成 46，剛好通過 scheduler 的 `size + sm_used ≤ sm_threshold (=46)` 檢查，讓 BE 的大型 cuDNN op 在 HP 執行時也能進來，等於一個「太寬鬆的靜態設定」。在這個情況下（每組 1 次，`results/archive_lite_v2/adapt_table.md`）：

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
