# Regression Models

一套用於**小型科學資料集回歸模型訓練、管理與部署**的 Windows 桌面程式（PyQt6）。

它涵蓋從試算表到預測的完整流程：在同一套證據標準下比較數十種模型家族、
只保留真正值得部署的模型、決定哪些模型要出現在推論介面，
然後用它們做單筆預測或整份表格的批次預測。

**介面支援英文與繁體中文**，可隨時從狀態列切換，預設為英文。
English documentation: [README.md](README.md)

---

## Windows 執行檔（不需安裝 Python）

到 [Releases 頁面](https://github.com/LBK888/regression_models/releases) 下載
`RegressionModels-v…-win64-cuda12.8.7z`，用 [7-Zip](https://www.7-zip.org) 解壓縮，
再執行 `RegressionModels.exe`。若該版本分成多個分割檔（`.7z.001`、`.002` …），
請全部下載並對 `.001` 解壓縮。

啟動時程式會：

- **確認 CUDA 真的可用**：實際在 GPU 上做一次測試運算；不能用時會說明原因（沒有 NVIDIA 驅動、
  驅動太舊、顯示卡不支援 CUDA 12.8 版本），並改用 CPU 執行——所有模型在 CPU 上都能用；
- **補齊缺少的資料夾與設定**（`runs`、`models`、`reports`、`pretrained`、`logs`、`settings.json`），
  並在第一次啟動時安裝範例模型；
- **缺少 TabPFN v2 權重時詢問是否下載**（約 45 MB，不需註冊帳號）。

啟動檢查結果寫在 `logs/startup.json`；`RegressionModels.exe --check` 可以只執行檢查。
要自己建置執行檔，請執行 `packaginguild_exe.bat`（說明見檔案內註解）。

---

## 安裝

```bat
install.bat
```

`install.bat` 會：

1. 尋找 Python 3.11 以上的直譯器（找不到會明確說明該安裝什麼）
2. 建立 `.venv` 虛擬環境
3. 讀取 NVIDIA 驅動支援的 CUDA 版本與顯示卡的 compute capability，安裝兩者都適用的最新
   PyTorch build（CUDA 13.0 / 12.8 / 12.6 / 11.8，或 CPU 版）；某個 build 沒有這個 Python 版本
   時自動改用下一個。既有 `.venv` 裡的 CPU 版會被換掉，版本正確則保留
4. 依 `requirements.txt` 安裝相依套件，並鎖定剛裝好的 PyTorch，避免被其他套件換成 PyPI 的 CPU 版
5. 驗證所有套件可匯入、在 GPU 上實際做一次測試運算，並執行引擎 self-test

對既有的 `.venv` 重新執行 `install.bat` 是安全的：只會修正有問題的部分。

## 啟動

```bat
start.bat
```

`start.bat` 會檢查虛擬環境、程式檔案、相依套件與引擎 self-test，再開啟主視窗。

不開視窗的命令列用法：

```bat
.venv\Scripts\python main.py --self-test        :: 驗證引擎
.venv\Scripts\python main.py --validate a.xlsx  :: 稽核一個資料檔
.venv\Scripts\python main.py --scan             :: 列出模型庫目前看到的模型
.venv\Scripts\python main.py --lang zh_TW       :: 以指定語言啟動
```

---

## 五個分頁

### ① 訓練與超參數試探

拖入 CSV 或 Excel 檔，為每個工作表與欄位指定角色，產生要比較的輸入／輸出排列組合，
再選擇要比較的模型、scaler、loss 與 augmentation。

**評估方式**：交叉驗證（可再加一階段重複巢狀交叉驗證複核）、單次訓練／測試切分
（隨機，或以最新的資料列當測試集，用來量測隨時間的漂移）、用另一份獨立資料檔評分，
或只訓練不評分。設定頁只會顯示目前選項實際會用到的欄位。

**Group ID**：如果多筆資料來自同一天、同一缸或同一個體，請把該欄設為 Group ID，
同一組的資料就不會同時出現在訓練與測試中。名為 Date／日期／Batch／Tank 等且有重複值的欄位
會被自動建議為 Group ID；沒有設定時，設定頁會顯示警告。

**資料檢查**：載入時，稽核欄會標出明顯的極端值（例如輸入錯誤）、常數欄位、
恰好是另一欄倍數的欄位，以及幾乎重複的欄位。

**模型家族**：Mean 基準、Ridge、PLS、SVR (RBF)、Random Forest、Extra Trees、
CatBoost、XGBoost、LightGBM、TabPFN v2、Deep / Wide / Residual / Multi-branch / Bottleneck MLP、
Numerical-Embedding MLP、FT-Transformer、ModernNCA、TabM、RealMLP、CNN1D、ResNet1D、Grouped Fusion。
TabPFN 使用不需註冊帳號的 v2 權重，第一次使用時下載一次（約 45 MB）到 `pretrained/tabpfn/`。

**模型大小**：預設「自動」——神經網路寬度依真實訓練筆數的平方根縮放
（500 筆 = 預設寬度，限制在 ×0.5～×3），bagging 樹模型的最小葉節點也隨資料量增加。
選「固定」則維持預設大小。

**Augmentation**：C-Mixup、calibrated feature noise、spectral perturbation、
training-time feature masking 與 FOMA。所有方法只作用於當前 fold 的 training partition，
並且一定會與未處理的 baseline 比較。

每次執行都寫在自己的 `runs/run_<時間戳>/` 資料夾中 ——
Markdown 與 PDF 報告、各實驗的 CSV、圖表、稽核紀錄與保存的模型檔，不會覆蓋任何舊結果。
在「輸出」區塊填入 Run 名稱，這個名稱會跟著模型進入模型庫。

**模型保留規則**：每個 Target Task 只保留**排名前 3 名**，
且**Reported R² 必須大於 0 才會儲存 —— 第一名也不例外**。
R² ≤ 0 代表該模型沒有勝過「一律預測平均值」，沒有部署價值。
每個被淘汰的模型都會在執行紀錄中列出原因。

### ② 模型庫

掃描 `models/` 與所有 `runs/` 資料夾，依 run 分組列出，並顯示每個模型的 **R²** 與 **MAPE**。
可以：

- 雙擊重新命名 run 或個別模型
- 勾選／取消「使用」，決定推論分頁看得到哪些模型
- 為模型寫下用途備註
- 匯入第三方模型檔
- 用右鍵選單開啟模型所在資料夾或刪除模型

不相容的模型**不會被隱藏**，而是留在表格中，並在「狀態」欄說明原因 ——
找不到對應架構、缺少欄位名稱、pickle 損壞等。

### ③ 單筆推論

輸入欄位的數量與名稱、輸出卡片的數量與名稱，**全部由所選模型決定**，換模型就重建表單。

### ④ 批次推論與驗證

一次把一個工作表送進一個或多個模型，並互相比較。

欄位會自動比對（忽略大小寫、空白與 `Sheet::` 前綴），也可以手動修正。
**只要把模型的輸出欄位也對應到資料表，這份資料就會被當作 test data**，並輸出驗證報告：

- `report.md` / `report.pdf` —— 證據界線、依 macro NMAE 排名的模型比較、
  各目標指標、資料處理稽核
- `metrics.csv` —— macro 與各目標的 MAE / RMSE / NMAE / MAPE /
  Reported R² / Diagnostic R²
- `predictions.csv`、`predictions_wide.csv` —— 每列的預測值、真值與殘差
- 圖表 —— predicted vs actual（含 1:1 參考線）、殘差分佈、殘差 vs 預測值，
  以及 NMAE / R² / MAPE 模型比較長條圖

報告寫在 `reports/batch_<時間戳>/`。

### ⑤ 邊緣部署

把訓練好的模型縮小，部署到 **ESP32、Arm Cortex-M（STM32、nRF52）、Arduino Uno（AVR）、
Raspberry Pi、手機或 PC**。從模型庫選一個模型並選擇目標裝置，程式會建立多個較小的變體，
並量測每個變體損失了多少準確度：

- **直接壓縮**（模型形式允許時）：線性模型精確轉換、Linear/BatchNorm/ReLU 網路摺疊成全連接層、
  隨機森林／極端隨機樹逐棵匯出（也會嘗試 10 棵與 30 棵的小森林）；
- **知識蒸餾**：以原始模型的輸出訓練小型學生模型（線性、MLP 8 / 16-8 / 32-16、決策樹、
  30 棵梯度提升樹）；
- **幅值剪枝**：移除神經網路 50 / 75 / 90 % 的權重後再微調；
- **量化**：float16 權重，或整數（int8 網路、int16 樹）。

每個變體都在重複交叉驗證的各分折內，由在該分折重新訓練的原始模型重新建立；各分折 NMAE 的差異以
**非劣性檢定**（校正配對 t 檢定、Holm 調整；預設界限為原始 NMAE 的 5 %）判斷。推薦的是符合裝置
Flash 與 RAM 預算、且非劣的最小變體。基準測試計算的正是匯出程式碼的運算方式，因此量到的準確度
就是部署後的準確度。

每次執行寫入 `runs/edge_<裝置>_<時間戳>/`：`edge_report.pdf` / `.md`、變體總表與各分折分數、
以模型庫套件儲存的推薦模型，以及 `export_<裝置>/`，內含該裝置適用的格式——附自我測試的
header-only C99 模型（`c/`）、Arduino sketch、只需 numpy 的 Python 執行環境與 JSON 權重。
在結果表選取其他列並按「匯出選取的變體」，即可針對任一裝置匯出。

---

## 給 AI 代理：命令列與 MCP 伺服器

`cli.py`（或 `cli.bat`）不開視窗就能執行視窗裡的所有功能，每個指令輸出一份 JSON：

```bat
cli.bat inspect my_data/table.xlsx
cli.bat benchmark my_data/table.xlsx --inputs A,B,C --outputs Y --group Date --background
cli.bat jobs status <job_id>
cli.bat summary runs/run_<時間戳>
cli.bat predict <model> --file new_rows.csv --out predictions.csv
cli.bat edge run <model> --device esp32
```

`cli.bat --help` 與 `cli.bat <指令> --help` 列出所有選項。加上 `--background` 的長時間執行會成為
`runs/_agent_jobs/` 下的工作，可查詢進度或取消。

`mcp_server.py` 是 Model Context Protocol 伺服器（stdio），以工具形式提供相同功能。
`.mcp.json` 已在本資料夾為 Claude Code 註冊它；其他用戶端請使用絕對路徑：

```json
{"mcpServers": {"regression-models": {
  "command": "C:/path/to/regression_models/.venv/Scripts/python.exe",
  "args": ["C:/path/to/regression_models/mcp_server.py"]}}}
```

技能文件 `.claude/skills/regression-models/SKILL.md` 讓 AI 代理快速了解操作流程與如何解讀結果。

---

## 支援的模型格式

推論層把三代產物收斂成同一個介面：

| 格式 | 說明 |
| --- | --- |
| `.joblib`（regression_v4 bundle） | 訓練端產生的所有模型都以這個格式儲存，因此推論端一律支援 |
| `.pkl` + `.md`（v2.2 感測器格式） | 由 state dict 重建架構；欄位名稱取自 pickle，缺漏時由 `.md` 補上 |
| `.joblib` / `.pkl`（第三方估計器） | 任何具有 `predict()` 的物件；欄位名稱取自 scikit-learn 屬性或 `.meta.json` |
| `.pt` / `.pth` | 含 `model_state_dict` 的 checkpoint |

要讓第三方模型顯示正確的欄位名稱，在模型檔旁放一個同名的 `.meta.json`：

```json
{
  "model_name": "External GBR",
  "run_label": "第三方模型",
  "feature_labels": ["alpha", "beta", "gamma"],
  "target_labels": ["score"],
  "metrics": { "reported_r2": 0.88, "mape_percent": 6.4 }
}
```

架構不在內建清單中的 state-dict 模型，可在模型檔同目錄放 `architectures.py`，
定義 `class YourNet(nn.Module): def __init__(self, input_dim, output_dim)`。

---

## 語言

從狀態列的下拉選單選擇語言。選擇會存在程式旁的 `settings.json`，下次啟動時沿用。

要新增語言，建立 `locales/<代碼>.py`，內含一個把英文原文對應到譯文的 `MESSAGES` dict，
再把代碼加進 `i18n.py` 的 `LANGUAGES`。
未翻譯的字串會自動退回英文，因此不完整的翻譯仍然可用。

---

## 專案結構

```
main.py                 單一入口
install.bat / start.bat 安裝與啟動
i18n.py                 翻譯查詢與語言設定保存
locales/                語言檔（zh_TW.py）
project_paths.py        所有資料夾位置的單一來源
regression_core.py      共用核心：資料載入、Experiment 產生、架構定義
legacy_architectures.py v2.2 架構定義（重建舊模型用）
regression_v4/          訓練與評估引擎（edge_*.py：邊緣部署）
app/                    整合 UI、模型庫、推論、批次驗證與邊緣部署分頁
agent/                  給 AI 代理的無視窗 API、命令列、背景工作與 MCP 伺服器
cli.py / cli.bat        命令列入口
mcp_server.py           MCP 伺服器入口
models/                 模型庫（legacy_v2/ 為隨附的兩個示範模型）
runs/                   Benchmark Run、Auto Digging 與邊緣部署輸出
reports/                批次推論報告
docs/                   設計說明與第三方套件聲明
```

## 授權與第三方套件

見 [`docs/third-party-notices.md`](docs/third-party-notices.md)。
設計決定與已知取捨見 [`docs/MERGE_NOTES.md`](docs/MERGE_NOTES.md)。
