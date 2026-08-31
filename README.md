# Two-Qubit Grover：MBQC、UBQC 與 IBM Quantum 實驗

本專案以 Qiskit 實作二量子位元 Grover 搜尋，重點不是單一閘模型電路，而是研究同一計算在 **Measurement-Based Quantum Computation（MBQC）**、本機 **Universal Blind Quantum Computation（UBQC）** 訊息流程、BFK09 Brickwork 資源態，以及 IBM Quantum 動態電路上的表現。

專案包含可執行的理想模擬、分支層級正確性檢查、Alice／Bob transcript 分離、IBM QPU runner、歷史硬體結果與噪聲分析工具。

> [!IMPORTANT]
> 本 repository 是研究與工程驗證原型。有限次模擬、輸出 histogram 或本機角色分離不能取代正式的 blindness、verifiability 或 composable-security 證明。

![UBQC corrected output and Bob raw output](UBQC_blindness.png)

## 研究範圍

| 模組 | 計算資源 | 目前支援範圍 | 驗證方式 |
|---|---|---|---|
| `MBQC_Grover.py` | 2×9、18-vertex Grover-specific graph | Oracle `00`、`01`、`10`、`11` | Qiskit Aer shots；輸出必須與 marked state 一致 |
| `Grover_2x29_brickwork.py` | 2×29 BFK09 Brickwork，58 vertices | **僅 `O_00`** | zero branch、全部 56 個 single-flip branches、隨機 branches 與 gate-model reference fidelity |
| `ubqc_client_server/` | Alice、Bob、ideal quantum engine 三個 service loops | Oracle `00`、`01`、`10`、`11` | Alice corrected output、Bob-view forbidden-field check、有限樣本 transcript diagnostics |
| `run_ibm_hardware.py` | IBM Quantum 動態電路 backend | Oracle `00`、`01`、`10`、`11` | SamplerV2 QPU 執行、job metadata、logical-output success probability |
| `noise_profile_lab.py` | repository 內既有 IBM jobs | 程式內已登錄的歷史 jobs | 讀取已提交 ISA circuit、layout、校準與 job metrics；不提交新工作 |

這些模組屬於「模擬與硬體實驗」，不是新的 UBQC 協定或安全性定理。

## 核心模型

### 1. 18-qubit MBQC Grover pattern

`MBQC_Grover.py` 使用 2×9 open graph state。`q0`、`q1` 是 logical inputs，`q16`、`q17` 是 logical outputs；`q0` 至 `q15` 依序在 XY plane 自適應測量。

```text
q0 -- q2 -- q4 -- q6 -- q8 -- q10 -- q12 -- q14 -- q16
              |                                      |
q1 -- q3 -- q5 -- q7 -- q9 -- q11 -- q13 -- q15 -- q17
```

垂直 CZ edges 為 `(q4, q5)` 與 `(q14, q15)`，分別對應 Grover oracle 與 diffusion 中的 two-qubit interaction。對測量角度使用 flow-dependent correction：

$$
\phi_i' = (-1)^{x_i}\phi_i + \pi z_i,
$$

其中 $x_i$、$z_i$ 是先前測量結果依 X／Z dependency sets 計算出的 parity。Qiskit 以 `RZ(-φ)`、`H`、Z-basis measurement 實現邏輯 XY-plane measurement。

### 2. 2×29 BFK09 Brickwork validation

`Grover_2x29_brickwork.py` 建立固定的 2×29 public graph：

- 58 vertices：56 個 XY-plane measured vertices、2 個 outputs。
- 56 條 horizontal edges、8 條 vertical edges，共 64 個 CZ edges。
- 完整 dynamic circuit 含 58 qubits、58 classical bits 與 adaptive `if_else` blocks。
- 理想 checker 採逐欄 streaming execution，只保留 4 個 resident qubits；這是同一個 58-vertex pattern 的模擬方式，不代表把 graph 縮成 4 vertices。
- 目前 measurement-angle table 只實作 `O_00`，不能視為四個 oracle 或任意演算法的通用 compiler。

### 3. 本機 UBQC 訊息流程

`ubqc_client_server/` 將協定拆成 Alice client、Bob service 與 ideal quantum engine。Alice 保有 oracle、preparation angle $\theta_i$、one-time-pad bit $r_i$ 與 corrected outcomes；Bob 接收 masked measurement angle：

$$
\delta_i = \phi_i' + \theta_i + \pi r_i \pmod{2\pi}.
$$

三個角色目前透過 in-memory queues 與 service threads 溝通。這能測試訊息格式、feed-forward、output masking 與 exported transcript 的欄位分離，但 quantum engine 仍與其他角色位於同一個 Python runtime。

## 位元與輸出順序

本專案同時使用人類閱讀順序與 Qiskit little-endian 表示，執行比較前必須先確認 convention：

| 模組 | 對外顯示／oracle 順序 | 備註 |
|---|---|---|
| 18-qubit MBQC、UBQC、IBM runner | `c17 c16`，即 `q1 q0` | 例如 oracle `10` 表示 bottom logical bit 為 1、top logical bit 為 0 |
| 2×29 Brickwork report | `q0q1`，top row 後接 bottom row | Qiskit Statevector 內部仍以 $\lvert q_1q_0\rangle$ 排列 |

## 環境與安裝

目前已驗證環境：

- Windows PowerShell
- Python 3.12.10
- Qiskit 2.5.0
- Qiskit Aer 0.17.2
- Qiskit IBM Runtime 0.48.0
- NumPy 2.5.1、Matplotlib 3.11.0、pandas 3.0.3

```powershell
git clone https://github.com/H23114/two-qubit-grover.git
Set-Location two-qubit-grover

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install `
  qiskit==2.5.0 `
  qiskit-aer==0.17.2 `
  qiskit-ibm-runtime==0.48.0 `
  numpy==2.5.1 `
  matplotlib==3.11.0 `
  pandas==3.0.3
```

以上版本是已驗證組合，不代表其他相容版本一定無法執行。

## 快速開始

### 18-qubit MBQC 理想模擬

```powershell
.\.venv\Scripts\python.exe .\MBQC_Grover.py --oracle 00 --shots 1024
```

`--oracle` 可選 `00`、`01`、`10`、`11`。程式會在 repository 根目錄產生或更新：

- `Grover_circuit.png`
- `Grover_joint.png`
- `Grover_result.png`

### 2×29 Brickwork `O_00` 驗證

```powershell
.\.venv\Scripts\python.exe .\Grover_2x29_brickwork.py `
  --shots 128 `
  --seed 20260811
```

驗證報告預設寫入 `qiskit_bfk09_2x29_grover_o00_validation.json`。成功時終端會顯示 `PASS=True`。

### Alice／Bob／quantum-engine UBQC demo

```powershell
.\.venv\Scripts\python.exe -m ubqc_client_server.run_demo `
  --oracle 00 `
  --trials 16 `
  --seed 20250720
```

輸出包含：

- `UBQC_transcript.json`：Alice-private 與 Bob-visible views 的完整模擬紀錄。
- `UBQC_summary.json`：correctness 與有限樣本 diagnostics。
- `UBQC_blindness.png`：Alice corrected outputs 與 Bob raw outputs 的比較。

`UBQC_transcript.json` 可能很大；增加 `--trials` 前請先評估儲存空間。

## IBM Quantum 執行

### 1. 儲存帳號設定

請勿把 token 寫入程式碼、README、commit 或 issue。先在當前 PowerShell session 設定環境變數：

```powershell
$env:IBM_QUANTUM_TOKEN = "<your-token>"
$env:IBM_QUANTUM_INSTANCE = "<your-instance-crn>"
.\.venv\Scripts\python.exe .\setup_ibm_account.py

Remove-Item Env:IBM_QUANTUM_TOKEN
Remove-Item Env:IBM_QUANTUM_INSTANCE
```

### 2. 提交硬體工作

讓程式自動選擇支援 dynamic circuits 的可用 backend：

```powershell
.\.venv\Scripts\python.exe .\run_ibm_hardware.py `
  --oracle 00 `
  --shots 128
```

也可明確指定 backend 與 transpiler 參數：

```powershell
.\.venv\Scripts\python.exe .\run_ibm_hardware.py `
  --oracle 00 `
  --shots 128 `
  --backend ibm_fez `
  --optimization-level 1 `
  --seed-transpiler 20250723
```

backend 名稱與可用性會隨 IBM Quantum 平台狀態改變。提交前請確認帳號權限、可用額度與可能產生的費用。程式會先保存 `pending.json` 與 job ID，再等待並輸出 result JSON 和 histogram。

## 噪聲與歷史工作分析

`noise_profile_lab.py` 讀取程式內已列出的歷史 IBM Runtime jobs，不會提交新的 QPU 工作：

```powershell
.\.venv\Scripts\python.exe .\noise_profile_lab.py
.\.venv\Scripts\python.exe .\analyze_noise.py .\noise_analysis\noise_profile.csv
```

輸出涵蓋 ISA layout、T1／T2、readout error、SX／CZ error、gate duration、job timing 與一階 error-budget 估計。誤差預算採獨立誤差等近似，只能作為診斷，不是完整 device-noise model。

## 專案結構

```text
two-qubit-grover/
├── MBQC_Grover.py                 # 18-qubit、四 oracle 的 MBQC Aer 模擬
├── Grover_2x29_brickwork.py       # 2×29 BFK09 O_00 pattern 與分支驗證
├── ubqc_client_server/            # Alice、Bob、ideal quantum engine
├── gate_simulation/               # MBQC H／X／Z／T／CZ pattern 範例
├── gate_simulation_results/       # 單閘模擬圖表
├── run_ibm_hardware.py            # IBM Quantum SamplerV2 runner
├── setup_ibm_account.py           # 從環境變數保存 IBM 帳號設定
├── noise_profile_lab.py           # 歷史 job、layout 與 calibration 匯出
├── analyze_noise.py               # CSV noise profile 統計與誤差預算
├── ibm_hardware_results/          # 已保存的 QPU metadata、counts 與圖表
├── noise_analysis/                # 已匯出的噪聲與 job 分析
└── qiskit_viz_utils.py            # 電路與 counts 視覺化工具
```

## 正確性與安全性邊界

### 本專案能支持的結論

- 18-qubit 2×9 pattern 在理想 Aer simulation 中能依 adaptive corrections 找到指定 marked state。
- 2×29 `O_00` pattern 的 graph rule、feed-forward 與 output Pauli frame 可由分支層級 Statevector checker 驗證。
- 本機 UBQC demo 能重現 masked-angle 訊息流程，並檢查匯出的 Bob view 未包含指定的 Alice-private fields。
- IBM runner 能建立、transpile、提交 18-qubit dynamic circuit，並保存可追查的 job 與結果 metadata。

### 本專案不能單獨支持的結論

- `UBQC_blindness.png`、有限 shots 的 $\delta$ distribution 或 Bob raw-output histogram **不是**資訊理論 blindness 證明。
- thread／queue 層級角色分離不等於對 malicious host 的 process isolation、side-channel resistance 或 composable security。
- 2×9 Grover-specific graph 會揭露 computation family；它不是 computation-independent Brickwork resource。
- 目前 2×29 程式只含 `O_00` angle table，也不是任意 circuit-to-Brickwork compiler。
- 單一 backend、單次 calibration 或少量硬體 jobs 不能外推硬體可擴展性與一般化 noise robustness。
- 專案未加入 traps 或驗證機制，因此不提供 verifiability／soundness 保證。

## 重現與結果解讀建議

比較不同執行結果時，至少固定並報告：oracle、bit order、shots／trials、random seed、backend、calibration 時間、transpiler seed、optimization level、initial layout，以及 success criterion。Ideal simulation、local UBQC diagnostics 與 QPU results 應分開呈現，不宜直接視為同一層級的證據。

## 參考文獻

1. Lov K. Grover（1996），[“A Fast Quantum Mechanical Algorithm for Database Search”](https://doi.org/10.1145/237814.237866)，*Proceedings of STOC 1996*，pp. 212–219。
2. Robert Raussendorf and Hans J. Briegel（2001），[“A One-Way Quantum Computer”](https://doi.org/10.1103/PhysRevLett.86.5188)，*Physical Review Letters* 86, 5188–5191。
3. Anne Broadbent, Joseph Fitzsimons, and Elham Kashefi（2009），[“Universal Blind Quantum Computation”](https://doi.org/10.1109/FOCS.2009.36)，*FOCS 2009*，pp. 517–526；[arXiv:0807.4154](https://arxiv.org/abs/0807.4154)。
4. Youngkyung Lee and Doyoung Chung（2025），[“Simulation of Two-Qubit Grover Algorithm in MBQC with Universal Blind Quantum Computation”](https://arxiv.org/abs/2503.09099)，arXiv:2503.09099 `[quant-ph, cs.CR]`。

## License

本 repository 目前尚未指定開源授權。未取得作者另行許可前，預設著作權仍由作者保留。
