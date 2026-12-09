# -*- coding: utf-8 -*-
"""繁體中文介面翻譯。

鍵是程式碼中的英文原文，值是對應的中文。缺漏的鍵會自動退回英文，
因此即使翻譯不完整，介面仍然可用。

``{name}`` 這類佔位符必須原樣保留，順序可以依中文語序調整。
"""

MESSAGES = {
    # ------------------------------------------------------------------
    # 主視窗與分頁
    # ------------------------------------------------------------------
    "Regression Models — training, model library and inference":
        "Regression Models — 訓練、模型庫與推論",
    "① Training and hyperparameter search": "① 訓練與超參數試探",
    "② Model library": "② 模型庫",
    "③ Single-sample inference": "③ 單筆推論",
    "④ Batch inference and validation": "④ 批次推論與驗證",
    "Language": "語言",
    "Interface language: {name}": "介面語言：{name}",
    "Wait for the current run to finish before switching language.":
        "請等目前的執行結束後再切換語言。",
    "Compute device: {device}": "運算裝置：{device}",
    "GPU mode": "GPU 模式",
    "CPU mode": "CPU 模式",
    "Training finished: {path} — refreshing the model library…":
        "訓練完成：{path}　正在更新模型庫…",
    "Models available for inference: {count}": "可用於推論的模型：{count} 個",

    # ------------------------------------------------------------------
    # 訓練頁：分頁與資料
    # ------------------------------------------------------------------
    "1. Data and combinations": "1. 資料與組合",
    "2. Evaluation settings": "2. 評估設定",
    "3. Run and report": "3. 執行與報告",
    "Drag a CSV / Excel file here, or use the button below":
        "將 CSV / Excel 檔拖曳到這裡，或按下方按鈕選擇",
    "Choose a data file": "選擇資料檔",
    "No data loaded": "尚未載入資料",
    "Generate / refresh combinations": "產生／更新排列組合",
    "Observation ID and Group ID never become model features.":
        "Observation ID 與 Group ID 不會進入模型特徵。",
    "Sheet / column": "Sheet / 欄位",
    "Role": "角色",
    "Type": "型態",
    "Rows": "列數",
    "Missing": "缺失",
    "Audit": "稽核資訊",
    "numeric": "數值",
    "ID / text candidate": "ID / 文字候選",
    "No combinations generated yet": "尚未產生組合",
    "Filter by ID, Inputs, Outputs or Stable Key…":
        "篩選 ID、Inputs、Outputs、Stable Key…",
    "Select all": "全選",
    "Select none": "全不選",
    "Invert": "反選",
    "Confirm the suggested structure for the selected combinations":
        "確認已選組合的結構建議",
    "Roles changed — regenerate the combinations": "角色已變更，請重新產生組合",
    "Load a CSV or Excel file first.": "請先載入 CSV 或 Excel。",
    "No valid combination": "沒有有效組合",
    "At least one input and one output are required.": "至少需要一組輸入與一組輸出。",
    "Could not generate combinations": "組合產生失敗",
    "Could not load the data": "資料載入失敗",
    "Loaded {sheets} sheet(s) / table(s), {rows:,} rows in total. Name an "
    "Observation ID; if one subject has repeated measurements, name a Group ID "
    "as well to prevent split leakage.":
        "已載入 {sheets} 個 sheets / tables，共 {rows:,} 列。請指定 Observation ID；"
        "若同一個體有重複量測，另指定 Group ID 以避免 split leakage。",
    "Suggested as the Observation ID from the column name — please confirm. "
    "This column never becomes a model feature.":
        "依欄名自動建議為 Observation ID；請確認，這一欄不會進入模型特徵。",
    "Suggested as the Group ID from the column name — please confirm.":
        "依欄名自動建議為 Group ID；請確認。",

    # 欄位角色
    "Skip": "略過",
    "Input": "輸入",
    "Combined input": "合併輸入",
    "Output": "輸出",
    "Input or output": "可作輸入或輸出",
    "Observation ID (not a feature)": "Observation ID（不作為特徵）",
    "Group ID (not a feature)": "Group ID（不作為特徵）",

    # 組合表格
    "Use": "使用",
    "Valid rows": "有效列",
    "Input columns": "輸入欄數",
    "Output columns": "輸出欄數",
    "Structure confirmed": "結構確認",
    "Untick a combination to leave it out of training. Regenerating the "
    "combinations keeps your choice, matched by Stable Key.":
        "取消勾選即可讓這個組合不參與訓練；重新產生組合時會依 Stable Key 保留選擇。",
    "You can change the automatic suggestion. CNN1D, ResNet1D and Grouped "
    "Fusion only run on combinations that are both confirmed and compatible.":
        "可修改自動建議；CNN1D/ResNet1D/Grouped Fusion 只會執行已確認且相容的組合。",
    "Tick this only after confirming the Feature Structure matches what the "
    "data actually means.":
        "確認 Feature Structure 與實際資料語意一致後再勾選。",
    "{selected:,} of {total:,} selected; {confirmed:,} structure(s) confirmed":
        "已選 {selected:,} / {total:,} 組；結構已確認 {confirmed:,}",

    # ------------------------------------------------------------------
    # 訓練頁：Evaluation Strategy
    # ------------------------------------------------------------------
    "Decides how generalization evidence is produced. This is not a parameter "
    "preset: switching strategy only disables the fields that do not apply, and "
    "keeps the values you entered.":
        "決定如何產生泛化證據；這不是參數 preset，切換策略只會停用不適用欄位並保留原數值。",
    "Two-stage benchmark: CV Screening + optional Confirmation":
        "兩階段 Benchmark：CV Screening + optional Confirmation",
    "K-fold Screening on the development data, with optional repeated nested "
    "Confirmation. Test ratio and External mapping are ignored.":
        "以 development data 做 K-fold Screening，可選 repeated nested Confirmation；"
        "忽略 Test ratio 與 External mapping。",
    "Holdout: one Train/Test split": "Holdout：單次 Train/Test split",
    "Splits off one test set at random according to Test ratio. Screening "
    "folds, Confirmation and External mapping are ignored.":
        "依 Test ratio 隨機切出一次測試集；忽略 Screening folds、Confirmation 與 External mapping。",
    "External Validation: an independent second dataset":
        "External Validation：獨立第二資料集",
    "Selects the configuration with development CV, then evaluates once against "
    "the mapped external data. Test ratio is ignored.":
        "先用 development CV 選定設定，再只對映射後的外部資料評估一次；忽略 Test ratio。",
    "Train Final Model Only: train, do not evaluate":
        "Train Final Model Only：只訓練、不評估",
    "Builds the final model straight from every development row. Test ratio, "
    "folds, Confirmation and External mapping are ignored, and no "
    "generalization metric is produced.":
        "全部 development rows 直接建立 final model；忽略 Test ratio、folds、Confirmation "
        "與 External mapping，不產生泛化指標。",
    "Evaluation Strategy picks the evidence workflow. Unlike Run preset it never "
    "rewrites values such as epochs; settings that do not apply are disabled and "
    "ignored at run time.":
        "Evaluation Strategy 決定證據流程，不會像 Run preset 一樣改寫 epochs 等數值；"
        "不適用設定會停用並在執行時忽略。",
    "Strategy": "策略",
    "Chooses how generalization evidence is produced. It is not a preset: it "
    "never rewrites the values below, it only uses or ignores the matching "
    "fields.":
        "選擇泛化證據的產生方式；它不是 preset，不會改寫下方數值，只會使用或忽略對應欄位。",
    "Test ratio": "Test ratio",
    "Holdout only: splits off one test set by percentage. At 0% every row goes "
    "into the final fit, and no test evidence is produced.":
        "只供 Holdout 使用：依百分比分出一次測試資料；設為 0% 時全部資料用於 final fit，"
        "但不產生測試證據。",
    "Screening folds": "Screening folds",
    "Cuts the development data into K parts, evaluating on one and training on "
    "the rest in turn. A larger K means more evaluations and more time.":
        "把 development data 輪流切成 K 份，每次用一份評估、其餘訓練；K 越大評估次數與時間越多。",
    "Random seed": "Random seed",
    "Controls the random sequence for splitting, initialization and "
    "augmentation. The same data, settings and seed reproduce the result.":
        "控制資料切分、初始化與 augmentation 的隨機序列；相同資料與設定使用相同 seed 可重現結果。",
    "After evaluation, refit the final model on all available data":
        "評估完成後，以全部資料重新 fit final model",
    "Once evaluation has chosen a configuration, retrain a deployable final "
    "model on every development row. That fit is not generalization evidence.":
        "評估結束並選定設定後，以全部 development rows 重新訓練可保存的 final model；"
        "這個 fit 不會產生泛化證據。",
    "Run repeated nested Confirmation after Screening":
        "Screening 後執行 repeated nested Confirmation",
    "Re-runs the candidates promoted from Screening through repeated nested CV. "
    "More reliable, substantially more compute, CV strategies only.":
        "將 Screening 晉級的候選模型再做 repeated nested CV；結果較可靠但運算量顯著增加，"
        "只適用 CV 型策略。",
    "Finalists / Target Task": "Finalists / Target Task",
    "How many candidate configurations per identical output target are promoted "
    "to Confirmation. More finalists means a longer Confirmation.":
        "每個相同輸出目標最多晉級多少候選設定到 Confirmation；數量越多，確認時間越長。",
    "Confirmation outer folds": "Confirmation outer folds",
    "How many splits the outer Confirmation CV uses. Every outer test fold stays "
    "entirely out of that round's tuning and training.":
        "Confirmation 外層 CV 的切分數；每個 outer test fold 都完全不參與該次調參與訓練。",
    "Confirmation outer repeats": "Confirmation outer repeats",
    "Repeats the whole outer CV with different seeds, which estimates the "
    "variance of the result and multiplies the compute accordingly.":
        "用不同 seed 重複整套 outer CV；可估計結果變異，但運算量近似按次數倍增。",
    "Confirmation inner folds": "Confirmation inner folds",
    "Inner CV runs only inside each outer training partition, so parameters are "
    "never tuned against outer test data.":
        "只在每個 outer training partition 內做 inner CV 選參數；可避免用 outer test data 調參。",
    "Tuning budget / finalist": "Tuning budget / finalist",
    "How many parameter sets each finalist may try per outer fold. A larger "
    "budget searches wider and takes longer.":
        "每個 finalist 在每個 outer fold 最多嘗試的參數組數；數值越大搜尋更廣但耗時增加。",
    "Compare Original against the selected augmentation on identical outer folds":
        "以相同 outer folds 比較 Original 與已選 augmentation",
    "Compares Original against the enabled augmentation on exactly the same "
    "outer folds. Ignored under Original only.":
        "在完全相同的 outer folds 上比較 Original 與啟用的 augmentation；"
        "Original only 時此項會被忽略。",
    "Note: a greyed-out field is one the current strategy does not use. "
    "Switching strategy keeps whatever you typed.":
        "提示：灰色欄位代表目前策略不使用；切換策略後原輸入值仍會保留。",
    "This is an evaluation workflow, not a preset. It uses Screening folds, with "
    "optional Confirmation. Test ratio and External mapping are ignored; every "
    "other training, model, loss and augmentation setting applies as usual.":
        "這是評估工作流程，不是 preset。使用 Screening folds；可選 Confirmation。"
        "Test ratio 與 External mapping 會忽略，其他 training／model／loss／augmentation "
        "設定照常使用。",
    "This is an evaluation workflow, not a preset. It uses Test ratio for one "
    "Train/Test split. Screening folds, every Confirmation setting and External "
    "mapping are ignored. At Test ratio = 0% it performs the final fit only.":
        "這是評估工作流程，不是 preset。只使用 Test ratio 做一次 Train/Test split；"
        "Screening folds、所有 Confirmation 設定與 External mapping 會忽略。"
        "Test ratio=0% 時只做 final fit。",
    "This is an evaluation workflow, not a preset. It selects a configuration on "
    "the development data with Screening folds and optional Confirmation, then "
    "evaluates once through External mapping. Test ratio is ignored.":
        "這是評估工作流程，不是 preset。先使用 Screening folds 在 development data 選定設定，"
        "可選 Confirmation，最後才使用 External mapping 評估一次；Test ratio 會忽略。",
    "This is an evaluation workflow, not a preset. It trains the final models "
    "straight from every development row. Test ratio, Screening folds, "
    "Confirmation, External mapping and the refit option are all ignored, and no "
    "generalization metric is produced.":
        "這是評估工作流程，不是 preset。使用全部 development rows 直接訓練 final models；"
        "Test ratio、Screening folds、Confirmation、External mapping 與 refit 選項都會忽略，"
        "且不產生泛化指標。",

    # ------------------------------------------------------------------
    # 訓練頁：模型
    # ------------------------------------------------------------------
    "Models (greyed-out entries are kept on purpose, so none is forgotten)":
        "模型（灰色項目刻意保留，以免後續遺漏）",
    "Tick the models to compare. Each extra model expands into more training "
    "runs across the selected scalers, losses, augmentations and repetitions.":
        "勾選要比較的模型；每增加一個模型都會依 scaler、loss、augmentation 與 repetitions "
        "展開更多訓練。",
    "Ticking this adds the model to every compatible Experiment. More models "
    "means more total run time.":
        "勾選後會在每個相容 Experiment 中加入此模型比較；模型越多，總運算時間越長。",
    "Currently unavailable: {reason}": "目前不可執行：{reason}",

    "Mean baseline: predicts the training targets' mean and nothing else. Tick "
    "it to see whether a complex model really beats the simplest possible "
    "prediction.":
        "平均值基準模型：只用訓練資料的目標平均值預測；勾選後可判斷複雜模型是否真的優於最簡單基準。",
    "Ridge linear regression: L2 regularization shrinks unstable coefficients, "
    "which makes the linear fit more robust to collinear features.":
        "Ridge 線性迴歸：以 L2 正則化縮小不穩定係數；勾選後會評估較抗共線性的線性關係。",
    "PLS: compresses highly correlated features into a few latent components "
    "related to the target. Suited to small data with many collinear features.":
        "PLS：把高度相關特徵壓縮成少數與目標相關的潛在成分；適合特徵多且共線的小資料。",
    "RBF-SVR: learns a nonlinear relationship through a kernel while bounding "
    "the error band. Adds one nonlinear small-sample comparison.":
        "RBF-SVR：以核函數學習非線性關係並控制誤差帶；勾選後會增加一組非線性小樣本比較。",
    "Random Forest: averages many randomized decision trees. Captures "
    "nonlinearity and interactions, but takes longer to train.":
        "Random Forest：對多棵隨機決策樹取平均；可描述非線性與交互作用，但訓練時間較長。",
    "Extra Trees: builds a tree ensemble with more random splits. Usually "
    "faster, and reduces the variance of any single tree.":
        "Extra Trees：使用更隨機的切分建立樹集成；通常較快並可降低單棵樹的變異。",
    "Deep MLP: a multi-layer fully connected network. Learns general "
    "nonlinearity and honours the neural loss you selected.":
        "Deep MLP：多層全連接神經網路；會學習一般非線性關係並使用所選 neural loss。",
    "Wide MLP: a wider fully connected network. More representational capacity "
    "per layer, at the cost of more parameters and compute.":
        "Wide MLP：較寬的全連接神經網路；增加同層表示能力，也會增加參數與運算量。",
    "Residual MLP: residual connections let a deeper network train, improving "
    "gradient flow and adding nonlinear capacity.":
        "Residual MLP：以殘差連接訓練較深網路；可改善梯度傳遞並增加非線性容量。",
    "Multi-branch MLP: several parallel paths extract different representations "
    "before merging. More capacity, and more compute.":
        "Multi-branch MLP：以多條並行網路路徑抽取不同表示後合併；會增加模型容量與運算量。",
    "Bottleneck MLP: compresses then rebuilds a higher-level representation, "
    "pushing the model towards a more compact feature combination.":
        "Bottleneck MLP：先壓縮再重建高階表示；可促使模型學到較精簡的特徵組合。",
    "CNN1D: slides a convolution kernel along the ordered 1D features you "
    "confirmed. Only appropriate when neighbouring columns really are locally "
    "related.":
        "CNN1D：沿使用者確認的有序一維特徵滑動卷積核；只適合相鄰欄位確實具有局部關係的資料。",
    "ResNet1D: residual convolution blocks over ordered 1D features. Suited to "
    "sequence-like data; spectral column naming is not required.":
        "ResNet1D：在有序一維特徵上使用殘差卷積區塊；適合序列型資料，不要求光譜命名。",
    "Grouped Fusion: a separate encoder per Feature Group, then a learned "
    "fusion. Runs only when there are at least two meaningful groups.":
        "Grouped Fusion：每個 Feature Group 使用獨立編碼器再融合；只有至少兩個有意義群組時才執行。",
    "Numerical-Embedding MLP: turns each numeric feature into a learnable "
    "representation before the MLP. Captures general tabular nonlinearity.":
        "Numerical-Embedding MLP：先把每個數值特徵轉成可學習表示再交給 MLP；可捕捉一般表格非線性。",
    "FT-Transformer: treats each feature as a token and models feature "
    "interaction with attention. Good for general tabular data, but slower.":
        "FT-Transformer：把每個特徵視為 token 並用 attention 建模特徵互動；"
        "適合一般表格資料但較耗時。",
    "ModernNCA: learns an embedding where similar targets sit close together, "
    "then predicts from neighbours. Useful for exploring local sample structure.":
        "ModernNCA：學習讓相似目標彼此接近的嵌入空間，再以鄰居預測；適合探索局部樣本結構。",
    "TabM: a parameter-shared multi-member tabular network ensemble. Runs only "
    "when the optional package is installed.":
        "TabM：以參數共享的多成員表格神經網路集成預測；套件可用時才會執行。",
    "RealMLP: pytabkit's tuned tabular MLP configuration. Joins the comparison "
    "when the optional package is installed.":
        "RealMLP：使用 pytabkit 的表格 MLP 設定；套件可用時加入比較。",
    "CatBoost: gradient-boosted decision trees, strong on general tabular "
    "nonlinearity. Needs the optional package installed.":
        "CatBoost：梯度提升決策樹；擅長一般表格非線性，安裝 optional package 後才可使用。",
    "XGBoost: regularized gradient-boosted trees. Adds the common tabular "
    "boosting comparison, and more compute.":
        "XGBoost：正則化梯度提升樹；勾選後加入常用表格 boosting 比較，運算量會增加。",
    "LightGBM: leaf-wise gradient-boosted trees, usually fast. Needs the "
    "optional package installed.":
        "LightGBM：以 leaf-wise 策略建立梯度提升樹；通常速度快，安裝 optional package 後才可使用。",

    # ------------------------------------------------------------------
    # 訓練頁：進階設定
    # ------------------------------------------------------------------
    "Advanced training settings (a preset only fills in defaults; every field "
    "stays editable)":
        "進階訓練設定（Preset 只會填入預設值，所有欄位仍可修改）",
    "Controls neural training, repetitions and feature scaling. Run preset is "
    "the only preset that immediately rewrites some of these values.":
        "控制 neural training、重複次數與特徵縮放；Run preset 是唯一會立即改寫部分數值的 preset。",
    "Quick look: fewer epochs, less patience and fewer repetitions. Saves time, "
    "with less stable results.":
        "快速預覽：降低 epochs、patience 與 repetitions，較省時間但結果穩定性較低。",
    "Balanced: moderate epochs and patience with 3 repetitions, trading time "
    "against stability.":
        "平衡模式：使用中等 epochs、patience 與 3 次 repetitions，兼顧時間與穩定性。",
    "Rigorous: more epochs, more patience, wider models and 5 repetitions. "
    "Substantially more compute.":
        "嚴謹模式：提高 epochs、patience、模型寬度與 5 次 repetitions，運算量大幅增加。",
    "Custom: rewrites nothing and keeps your current settings.":
        "自訂模式：不改寫任何數值，保留目前手動設定。",
    "Run preset": "Run preset",
    "The one real parameter preset: choosing Economy, Balanced or Rigorous "
    "immediately rewrites epochs, patience, repetitions, validation ratio and "
    "model multiplier. Nothing else changes.":
        "真正的參數 preset：切換 Economy／Balanced／Rigorous 會立即改寫 epochs、patience、"
        "repetitions、validation ratio 與 model multiplier；其他欄位不變。",
    "Epochs": "Epochs",
    "How many complete passes over the training data a neural model may make. "
    "More can learn more, at the cost of time and overfitting risk.":
        "Neural model 最多完整掃過 training data 的次數；較大可能學得更充分，"
        "但會增加時間並可能過擬合。",
    "Early-stopping patience": "Early-stopping patience",
    "How many epochs without validation-loss improvement to allow before "
    "stopping. Larger waits longer; smaller may stop too early.":
        "Validation loss 連續多少 epochs 沒改善才停止；較大會等待更久，較小可能過早停止。",
    "Batch size": "Batch size",
    "How many training rows each gradient update uses. Larger is usually faster "
    "but needs more memory; smaller makes updates noisier.":
        "每次梯度更新使用的 training rows 數；較大通常較快但耗記憶體，較小更新較有隨機性。",
    "Learning rate": "Learning rate",
    "The step size the neural optimizer takes per weight update. Too large is "
    "unstable; too small converges slowly.":
        "Neural optimizer 每次更新權重的步幅；太大可能不穩定，太小會收斂緩慢。",
    "Model width multiplier": "Model width multiplier",
    "Scales the neural hidden width up or down. Larger raises capacity, memory "
    "use and overfitting risk together.":
        "按倍率放大或縮小 neural hidden width；較大增加模型容量、記憶體與過擬合風險。",
    "Training repetitions": "Training repetitions",
    "Repeats every configuration with a different random initialization and "
    "pools the predictions. Reduces luck, multiplies the time.":
        "用不同隨機初始化重複每個 configuration 並彙整預測；可降低偶然性，但時間近似按倍數增加。",
    "Internal validation ratio": "Internal validation ratio",
    "Carves an early-stopping watch set out of the neural model's fold-training "
    "partition only. Fold test data is never touched.":
        "只從 neural model 的 fold-training partition 再切一部分監控 early stopping；"
        "不會取用 fold test data。",
    "Scalers": "Scalers",
    "Tick one or more fold-local scalings. Each extra scaler adds a whole set of "
    "model configurations.":
        "勾選一種或多種 fold-local scaling；每多一種 scaler 都會增加一整組 model configurations。",
    "Controls how X and y are scaled inside each training fold. Every ticked "
    "scaler is trained and evaluated separately.":
        "控制每個 training fold 如何縮放 X 與 y；每個勾選 scaler 都會分開訓練與評估。",
    "Standard scaler: uses the training fold's mean and standard deviation to "
    "reach roughly zero mean and unit scale. Suits most models.":
        "Standard scaler：以 training fold 的平均值與標準差轉成約為零均值、單位尺度；適合多數模型。",
    "Robust scaler: scales by the median and interquartile range, so outliers "
    "matter less.":
        "Robust scaler：以中位數與四分位距縮放；較不受離群值影響。",
    "MinMax scaler: scales into a fixed range using the training fold's minimum "
    "and maximum. More sensitive to extreme values.":
        "MinMax scaler：依 training fold 最小與最大值縮放到固定範圍；對極端值較敏感。",

    # ------------------------------------------------------------------
    # 訓練頁：Loss
    # ------------------------------------------------------------------
    "Loss functions (only for neural adapters that accept a custom loss)":
        "Loss functions（只套用於支援自訂 loss 的 neural adapters）",
    "The loss decides how a neural model measures prediction error while "
    "training. Each extra tick adds one neural configuration.":
        "Loss 決定 neural model 訓練時如何衡量預測誤差；每多勾一種就增加一組 neural configuration。",
    "Huber / SmoothL1 (suggested for noisy measurements)":
        "Huber / SmoothL1（建議用於 noisy measurements）",
    "Classical models use their own native objective, so ticking several losses "
    "does not run them more than once.":
        "Classical models 使用其原生 objective，不會因勾選多個 loss 而重複執行。",
    "MSE: squares the error, so large outlying deviations dominate. Ticking it "
    "trains one more MSE configuration for every neural model.":
        "MSE：平方較大的誤差，因此會更重視離群的大偏差；勾選後 neural models 會多訓練一組 "
        "MSE configuration。",
    "Huber / SmoothL1: squared for small errors, roughly linear for large ones, "
    "which limits how much outliers steer neural training.":
        "Huber／SmoothL1：小誤差用平方、大誤差改用近似線性；可降低離群值對 neural training 的影響。",
    "MAE / L1: every absolute error counts in proportion. Less sensitive to "
    "outliers, but the gradient is less smooth.":
        "MAE／L1：所有絕對誤差按比例計算；較不受離群值影響，但梯度較不平滑。",
    "Log-cosh: close to MSE for small errors and to MAE for large ones — a "
    "smooth, outlier-tolerant compromise.":
        "Log-cosh：小誤差近似 MSE、大誤差近似 MAE；提供平滑且較耐離群值的折衷。",

    # ------------------------------------------------------------------
    # 訓練頁：Augmentation
    # ------------------------------------------------------------------
    "Decides how synthetic training rows enter the comparison. Original only "
    "ignores every ticked method.":
        "決定 synthetic training rows 如何加入比較；Original only 會忽略所有已勾選 methods。",
    "Original only (no augmentation)": "Original only（不做 augmentation）",
    "Compare separately against the original data (suggested)":
        "與原始資料分開比較（建議）",
    "Combine the ticked methods": "合併已勾選方法",
    "Builds the Original configuration only. Your method ticks are kept but "
    "completely ignored at run time.":
        "只建立 Original configuration；methods 的勾選狀態會保留但執行時完全忽略。",
    "Builds Original plus one separate configuration per ticked method, so you "
    "can see directly whether each method improves the result.":
        "建立 Original 與每個已勾選 method 的獨立 configuration，可直接判斷各方法是否改善結果。",
    "Builds Original plus one configuration combining every ticked method. "
    "Tests the combination, but cannot attribute the effect to one method.":
        "建立 Original 與一個合併所有已勾選 methods 的 configuration；"
        "可測組合效果但無法分辨單一方法貢獻。",
    "Policy": "Policy",
    "Controls how augmentation configurations expand: Original only skips "
    "augmentation, Separate compares each method on its own, Combined applies "
    "them together.":
        "控制 augmentation configurations 的展開方式；Original only 不做 augmentation，"
        "Separate 分開比較，Combined 合併方法。",
    "Methods": "Methods",
    "C-Mixup (target-aware)": "C-Mixup（target-aware）",
    "Calibrated feature noise": "Calibrated feature noise",
    "Spectral perturbation (needs a valid wavelength axis)":
        "Spectral perturbation（需有效波長軸）",
    "Training-time feature masking": "Training-time feature masking",
    "Choose which training-only augmentations to generate. Policy decides "
    "whether they are compared separately or combined.":
        "選擇要產生的 training-only augmentation；是否分開或合併由 Policy 決定。",
    "Tick augmentation algorithms. Under Original only they are all ignored; "
    "under Separate each is compared on its own; under Combined they are applied "
    "together.":
        "勾選 augmentation 演算法；Original only 時全部忽略，Separate 時各自比較，"
        "Combined 時一起套用。",
    "Include the original rows in the augmented training set":
        "將原始資料加入 augmentation 訓練集",
    "Synthetic rows / train rows": "Synthetic rows / train rows",
    "How many synthetic rows each augmentation produces relative to the "
    "fold-training rows. 0.5 means about half as many.":
        "每次 augmentation 產生的 synthetic rows 相對於 fold-training rows 的比例；"
        "0.5 表示產生約一半數量。",
    "Augmentation repeats": "Augmentation repeats",
    "Multiplies the synthetic row count again. More data and more training time "
    "— this is not the same as model training repetitions.":
        "把 synthetic row 數量再乘上此次數；增加資料量與訓練時間，但不是模型 training repetitions。",
    "When ticked, an augmented variant trains on the original rows plus the "
    "synthetic ones. When cleared, that variant uses synthetic rows only; the "
    "Original baseline is kept either way.":
        "勾選時 augmented variant 使用 Original rows 加 synthetic rows；"
        "取消時該 variant 只使用 synthetic rows，Original baseline 仍保留。",
    "C-Mixup alpha": "C-Mixup alpha",
    "The Beta distribution shape parameter controlling the interpolation weight "
    "between two rows. Larger mixes closer to the middle; smaller stays closer "
    "to one of them.":
        "Beta 分布的形狀參數，控制兩筆資料內插權重；較大更接近中間混合，較小更靠近其中一筆。",
    "Noise fraction": "Noise fraction",
    "Calibrated noise as a fraction of the training feature's standard "
    "deviation. Larger perturbs more, and is more likely to leave the plausible "
    "measurement range.":
        "Calibrated noise 相對於 training feature 標準差的比例；"
        "越大擾動越強，也越可能偏離合理量測範圍。",
    "Mask probability": "Mask probability",
    "The chance that each training feature is masked to its scaled mean. Larger "
    "regularizes harder, and can discard too much information.":
        "每個 training feature 被遮蔽為縮放後平均值的機率；越大正則化越強，也可能損失過多資訊。",
    "FOMA alpha": "FOMA alpha",
    "The Beta scaling coefficient FOMA applies to non-leading singular "
    "components. Larger favours moderate scaling; smaller more often either "
    "preserves or strongly compresses them.":
        "控制 FOMA 非主要奇異成分的 Beta 縮放係數；較大偏向中等縮放，"
        "較小較常接近保留或大幅壓縮。",
    "FOMA retained components (k)": "FOMA retained components (k)",
    "How many leading joint X/y SVD components FOMA keeps intact. A larger k "
    "preserves more of the data's main structure and perturbs more "
    "conservatively.":
        "FOMA 完整保留的前 k 個聯合 X/y SVD 成分；k 越大資料主結構保留越多、擾動越保守。",
    "Every method acts only on the current fold's training partition, and the "
    "Original baseline is always kept. Bootstrap is not counted as "
    "augmentation; SMOGN needs a target relevance definition first, so this "
    "version offers no blind switch for it.":
        "所有方法只作用於當前 fold 的 training partition，並保留 Original baseline。"
        "Bootstrap 不列為 augmentation；SMOGN 必須先定義 target relevance，"
        "因此本版不提供任意開關。",
    "C-Mixup: picks two training rows with similar target values and "
    "interpolates both X and y, producing target-aware synthetic rows.":
        "C-Mixup：依目標值相近程度挑選兩筆訓練資料並內插 X 與 y；"
        "勾選後會建立 target-aware synthetic rows。",
    "Calibrated noise: adds small random noise to X, scaled by how spread the "
    "training features are, and keeps y at its source value. Models measurement "
    "variation.":
        "Calibrated noise：依訓練特徵離散程度對 X 加入小幅隨機雜訊，y 保持來源值；"
        "用來模擬量測變動。",
    "Spectral perturbation: adds smooth baseline, multiplicative and noise "
    "variation along a valid wavelength axis. Non-spectral Experiments are "
    "skipped automatically.":
        "Spectral perturbation：沿有效波長軸加入平滑基線、倍率與雜訊變化；"
        "非光譜 Experiment 會自動略過。",
    "Feature masking: randomly masks some scaled features during training, so "
    "the model cannot lean too hard on one column.":
        "Feature masking：訓練時隨機遮蔽部分已縮放特徵；迫使模型不要過度依賴單一欄位。",
    "FOMA: takes an SVD of the fold-training joint X/y and shrinks the "
    "non-leading manifold components, producing synthetic rows near the "
    "manifold.":
        "FOMA：對 fold-training 的聯合 X/y 做 SVD 並縮放非主要流形成分；"
        "用來產生流形附近的 synthetic rows。",
    "Right now only Original runs: every ticked method and its parameters are "
    "ignored. Your ticks are kept, so switching policy resumes them.":
        "目前只執行 Original：所有已勾選 methods 與其參數都會忽略；"
        "勾選狀態會保留，切回其他 policy 即可繼續使用。",
    "Right now this builds the Original baseline plus one configuration per "
    "ticked method. The methods are never mixed.":
        "目前會建立 Original baseline，再將每個已勾選 method 各自建立一個 configuration；"
        "方法之間不混合。",
    "Right now this builds the Original baseline plus one configuration "
    "combining every ticked method. The report can judge the combination as a "
    "whole, but cannot attribute the effect to one method.":
        "目前會建立 Original baseline，再建立一個合併所有已勾選 methods 的 configuration；"
        "報告只能判斷整體組合，不能拆解單一方法貢獻。",

    # ------------------------------------------------------------------
    # 訓練頁：External Validation
    # ------------------------------------------------------------------
    "For the External Validation strategy only: map each development column to "
    "the independent external data. The external target is read only after the "
    "model has been selected.":
        "只供 External Validation 策略使用：將 development 欄位逐一對應到獨立外部資料，"
        "模型選定後才讀取外部 target。",
    "Load independent external data": "載入獨立外部資料",
    "Loads a fully independent file that took no part in development selection. "
    "Used for exactly one final evaluation under the External Validation "
    "strategy.":
        "載入完全獨立、未參與 development selection 的資料檔；"
        "只在 External Validation 策略執行一次最終評估。",
    "Not loaded; used by the External Validation strategy only":
        "尚未載入；只在 External Validation 策略使用",
    "Use the external row position": "使用外部資料列位置",
    "External Observation ID (optional)": "External Observation ID（選填）",
    "The column that uniquely identifies each external observation. Without one, "
    "rows are aligned by position and the report says so.":
        "選擇外部資料中可唯一識別每筆觀測的欄位；未指定時用資料列位置對齊並在報告中警告。",
    "Names the external observation identifier. It is used for tracking and "
    "alignment only, never as a model input feature.":
        "指定外部資料的觀測識別欄；只用於追蹤與對齊，不會當成模型輸入特徵。",
    "Development column": "Development 欄位",
    "External column": "External 欄位",
    "The left column lists what the model was built on; pick the matching "
    "external column on the right. Every input and target must be mapped "
    "explicitly.":
        "左欄是模型建立時使用的欄位，右欄選擇外部資料的對應欄位；"
        "所有 inputs 與 target 都必須明確映射。",
    "Every model feature and target must be mapped explicitly. The external "
    "target is not read until development CV and Confirmation have finished and "
    "the winning configuration is frozen.":
        "必須明確映射所有入模特徵與目標。外部 target 在 development CV／Confirmation "
        "完成並凍結勝出設定前不會被讀取。",
    "Choose the independent External Validation data file":
        "選擇獨立 External Validation 資料檔",
    "Could not load the external data": "外部資料載入失敗",
    "— select —": "— 請選擇 —",
    "External mapping is incomplete": "External mapping 不完整",
    "External mapping is incomplete: {names}": "External mapping 尚未完成：{names}",
    "External data required": "尚需外部資料",
    "Load the independent External Validation data and finish the column "
    "mapping.":
        "請載入獨立 External Validation 資料並完成欄位 mapping。",

    # ------------------------------------------------------------------
    # 訓練頁：輸出與執行
    # ------------------------------------------------------------------
    "The parent folder for every result, figure, Markdown file, PDF and final "
    "model bundle.":
        "指定所有實驗結果、圖表、Markdown、PDF 與 final model bundles 的主輸出資料夾。",
    "The parent report folder. Each run creates its own timestamped subfolder "
    "inside it, so earlier results are never overwritten.":
        "這是報告主資料夾；每次開始執行都會在其中自動建立帶時間的獨立 run 子資料夾，"
        "避免覆蓋舊結果。",
    "Browse": "選擇",
    "Opens a folder picker and fills in the Master report folder.":
        "開啟資料夾選擇器並把選定路徑填入 Master report 資料夾。",
    "Master report folder": "Master report 資料夾",
    "The parent directory for every Benchmark Run. Each run creates a "
    "run_<date>_<time>_<microseconds> subfolder, and never moves or overwrites "
    "earlier results.":
        "作為所有 Benchmark Runs 的上層目錄；每次執行會建立 run_年月日_時間_微秒子資料夾，"
        "不會搬移或覆蓋先前結果。",
    "Run name": "Run 名稱",
    "e.g. shrimp qPCR first pass (blank uses the folder name)":
        "例如：泰國蝦 qPCR 初篩（留空則用資料夾名稱）",
    "This name is written into every retained model's metadata, and is what "
    "tells training batches with different purposes apart on the Model library "
    "tab.":
        "這個名稱會寫進每個保留模型的 metadata，之後在「模型庫」頁面用來分辨"
        "不同實驗目的的訓練批次。",
    "Only the top {limit} models per Target Task are kept. A model whose "
    "Reported R² is not above 0 is never saved, including the first-ranked one.":
        "每個 Target Task 只保留排名前 {limit} 的模型；Reported R² 未大於 0 的模型"
        "（包含第一名）不會被儲存。",
    "Choose the output folder": "選擇輸出資料夾",
    "Start": "開始執行",
    "Cancel": "取消",
    "Training log — not started": "Training log — 尚未開始",
    "Training log — completed — {path}": "Training log — 已完成 — {path}",
    "Training log — completed, but the PDF could not be rendered":
        "Training log — 已完成，但 PDF 產生失敗",
    "Cancellation requested; the run stops after the current fold.":
        "已送出取消請求；目前 fold 完成後停止。",
    "Run cancelled.": "已取消訓練。",
    "Run failed": "執行失敗",
    "Finished": "完成",
    "Master report written to:\n{path}": "Master report 已輸出：\n{path}",
    "Training finished, but the PDF failed": "訓練完成，但 PDF 產生失敗",
    "The CSV, Markdown, PNG, model and audit files are all intact.\n"
    "Error log: {path}":
        "CSV、Markdown、PNG、模型與稽核檔均已保留。\n錯誤紀錄：{path}",
    "Nothing to run": "執行計畫為空",
    "Tick at least one data combination and one available model.":
        "請至少勾選一個資料組合與一個可用模型。",
    "Incomplete settings": "設定不完整",
    "Load the data and assign column roles first.": "請先載入資料並設定角色。",
    "A run is in progress": "訓練進行中",
    "Cancel it first and wait for the current fold to finish.":
        "請先取消並等待目前 fold 結束。",
    "  Warning: no Observation ID was named; row position is used as the "
    "alignment fallback.":
        "  警告：未指定 Observation ID，目前使用列位置作為對齊備援。",

    # ------------------------------------------------------------------
    # 模型庫
    # ------------------------------------------------------------------
    "Model library": "模型庫",
    "Model library / {folder}": "模型庫／{folder}",
    "External path": "外部路徑",
    "Not scanned yet": "尚未掃描",
    "🔄 Rescan": "🔄 重新掃描",
    "➕ Import model files": "➕ 匯入模型檔",
    "Name your runs and models here, and tick the ones you want to see on the "
    "inference tabs. Third-party and legacy models are listed too; anything "
    "that cannot run says why in the Status column.":
        "在這裡為 run 與模型命名、勾選要在推論頁面看到的模型。"
        "第三方或舊格式模型也會列出；無法執行的會在「狀態」欄說明原因。",
    "Filter by run, model name, target or status…":
        "篩選 run、模型名稱、目標或狀態…",
    "Show runnable models only": "只顯示可執行的模型",
    "Tick all": "全部勾選",
    "Untick all": "全部取消",
    "Name / Run": "名稱 / Run",
    "Model": "模型",
    "Inputs": "輸入",
    "Outputs": "輸出",
    "Kind": "類型",
    "Status": "狀態",
    "Details and notes for the selected item (notes are saved automatically)":
        "選取項目詳細資料 / 備註（備註會自動儲存）",
    "Describe what this model or run is for…": "為這個模型或 run 寫下用途說明…",
    "Scanning…": "掃描中…",
    "Scanning {current}/{total}: {name}": "掃描中 {current}/{total}：{name}",
    "{total} model file(s); {usable} runnable; {enabled} ticked for inference":
        "共 {total} 個模型檔；可執行 {usable} 個；已勾選供推論使用 {enabled} 個",
    "Cannot be ticked": "無法勾選",
    "“{name}” cannot run, so it cannot be added to the inference tabs.\n\n"
    "{reason}":
        "「{name}」目前不可執行，因此不能加入推論頁面。\n\n{reason}",
    "Run folder: {path}": "Run 資料夾：{path}",
    "File: {path}": "檔案：{path}",
    "Kind: {kind}": "類型：{kind}",
    "Architecture / model: {name}": "架構／模型：{name}",
    "Run: {name}": "Run：{name}",
    "Experiment: {name}": "Experiment：{name}",
    "Target Task: {name}": "Target Task：{name}",
    "Rank inside this Target Task: {rank}": "該 Target Task 內排名：第 {rank} 名",
    "Evidence stage: {stage}": "證據階段：{stage}",
    "Saved at: {timestamp}": "儲存時間：{timestamp}",
    "Metrics: {metrics}": "指標：{metrics}",
    "Inputs ({count}): {names}": "輸入（{count}）：{names}",
    "Outputs ({count}): {names}": "輸出（{count}）：{names}",
    "Status: {status}": "狀態：{status}",
    "Open the containing folder": "在檔案總管開啟位置",
    "Remove from the library (deletes the file)": "從模型庫移除（刪除檔案）",
    "Delete model file": "刪除模型檔",
    "Permanently delete this file?\n\n{path}\n\nAny matching .meta.json and .md "
    "sidecar is deleted with it.":
        "要永久刪除這個檔案嗎？\n\n{path}\n\n（同名的 .meta.json / .md 說明檔也會一併刪除）",
    "Delete failed": "刪除失敗",
    "Choose model files to import": "選擇要匯入模型庫的檔案",
    "Model files ({patterns})": "模型檔（{patterns}）",
    "File already exists": "檔案已存在",
    "{name} is already in the library. Overwrite it?":
        "{name} 已經在模型庫中，要覆蓋嗎？",
    "Import failed": "匯入失敗",

    # 模型相容性
    "Runnable": "可執行",
    "Runnable ({notes})": "可執行（{notes}）",
    "Incompatible: {reason}": "不相容：{reason}",
    "Incompatible: loading raised {error_type}: {error}":
        "不相容：載入時發生 {error_type}: {error}",
    "regression_v4 bundle": "regression_v4 bundle",
    "legacy state-dict package": "舊版 state-dict 模型包",
    "wrapped estimator": "包裝過的估計器",
    "third-party estimator": "第三方估計器",
    "unknown": "未知",
    "architecture={name}": "架構={name}",
    "scaler={name}": "scaler={name}",
    "no scaler stored; raw feature values are fed to the network":
        "沒有儲存 scaler；會直接把原始特徵值送進網路",
    "feature names were not recorded; placeholder names are shown in order":
        "沒有記錄欄位名稱；依順序顯示替代名稱",
    "the file no longer exists": "檔案已不存在",
    "the pickle has no 'model_state_dict' entry": "pickle 中沒有 'model_state_dict'",
    "the pickled dict has neither 'model_state_dict' nor a 'model'/'estimator' "
    "entry":
        "pickle 的 dict 既沒有 'model_state_dict'，也沒有 'model'／'estimator'",
    "no feature names or input_dim were recorded in the package or its .md":
        "模型包與其 .md 都沒有記錄欄位名稱或 input_dim",
    "no known architecture accepts this state dict (recorded name {name}; tried "
    "{count} candidate class(es)). Put a matching class in an architectures.py "
    "file next to the model.":
        "沒有任何已知架構能載入這個 state dict（記錄的名稱為 {name}；已嘗試 {count} 個候選類別）。"
        "請在模型旁建立 architectures.py 並定義對應的 class。",
    "a bare nn.Module was saved without feature/target names; save a "
    "regression_v4 bundle or add a sidecar .meta.json":
        "這是沒有欄位名稱的裸 nn.Module；請改存 regression_v4 bundle，或補上 .meta.json 說明檔",
    "loaded a {type_name} which exposes no predict() method":
        "載入的是 {type_name}，沒有 predict() 方法",
    "the number of input features is unknown: the estimator exposes neither "
    "feature_names_in_ nor n_features_in_, and no sidecar .meta.json records "
    "them":
        "無法得知輸入特徵數：估計器沒有 feature_names_in_ 或 n_features_in_，"
        "也沒有 .meta.json 記錄",
    "a trial prediction failed: {error}": "試算預測失敗：{error}",
    "torch.load failed: {error}": "torch.load 失敗：{error}",
    "joblib.load failed: {error}": "joblib.load 失敗：{error}",
    "pickle.load failed: {error}": "pickle.load 失敗：{error}",
    "unsupported .pt payload of type {type_name}": "不支援的 .pt 內容型別 {type_name}",
    "unsupported file type {suffix}": "不支援的檔案類型 {suffix}",
    "Expected {expected} features, received {received}":
        "預期 {expected} 個特徵，實際收到 {received} 個",
    "The model returned a different number of rows than it was given":
        "模型回傳的列數與輸入不同",
    "The model returned {returned} output column(s) but {expected} target "
    "name(s) are recorded":
        "模型回傳 {returned} 個輸出欄位，但記錄了 {expected} 個目標名稱",

    # ------------------------------------------------------------------
    # 單筆推論
    # ------------------------------------------------------------------
    "Model selection": "模型選擇",
    "Model:": "使用模型：",
    "Tick the models you want to use on the Model library tab.":
        "請先到「模型庫」勾選要使用的模型。",
    "Input feature values": "輸入特徵值",
    "Enter a value…": "輸入數值…",
    "Predicted target": "預測目標",
    "Prediction": "推論結果",
    "Waiting for a prediction…": "等待推論…",
    "🔮  Predict": "🔮  預測",
    "🗑 Clear": "🗑 清除",
    "— select a model —": "— 請選擇模型 —",
    "No model is both ticked and runnable. Tick one on the Model library tab, or "
    "run a training pass first.":
        "目前沒有已勾選且可執行的模型。請到「模型庫」分頁勾選，或先完成一次訓練。",
    "{count} model(s) available — pick one to start.":
        "可用模型 {count} 個，請選擇一個開始推論。",
    "⏳ Loading the model…": "⏳ 載入模型中…",
    "✅ Loaded {architecture} — {inputs} input(s), {outputs} output(s), on "
    "{device}":
        "✅ 已載入：{architecture}　輸入 {inputs}　輸出 {outputs}　裝置 {device}",
    "❌ Loading failed: {error}": "❌ 載入失敗：{error}",
    "Metrics recorded when this model was evaluated: {metrics} (from its "
    "evaluation stage, not the accuracy of this input)":
        "訓練時記錄的評估指標：{metrics}（來自該模型的評估階段，不是本次輸入的準確度）",
    "This model has no recorded evaluation metrics.": "這個模型沒有記錄評估指標。",
    "“{name}” has not been filled in": "「{name}」尚未填寫",
    "“{name}” is not a valid number: {value}": "「{name}」格式不正確：{value}",
    "Invalid input": "輸入錯誤",
    "Inference error": "推論錯誤",

    # ------------------------------------------------------------------
    # 批次推論
    # ------------------------------------------------------------------
    "1. Data source": "1. 資料來源",
    "Choose a CSV / Excel file": "選擇 CSV / Excel",
    "No table loaded yet": "尚未載入資料表",
    "Worksheet:": "工作表：",
    "Observation ID column:": "觀測 ID 欄：",
    "Row and column counts appear once a table is loaded.":
        "載入後會顯示列數與欄位數。",
    "Worksheet “{sheet}”: {rows:,} rows × {columns} columns":
        "工作表「{sheet}」：{rows:,} 列 × {columns} 欄",
    "Choose the table to run inference on": "選擇批次推論資料表",
    "Could not load the table": "資料載入失敗",
    "Data ({patterns})": "資料檔（{patterns}）",
    "2. Models (tick several to compare them)": "2. 選擇模型（可多選比較）",
    "3. Column mapping (matched automatically, editable)":
        "3. 欄位對應（自動比對，可手動修正）",
    "Model column name": "模型欄位名稱",
    "Table column": "資料表欄位",
    "(not mapped)": "（不對應）",
    "Map the model's output columns as well and this table is treated as test "
    "data: the run then produces a validation comparison report.":
        "把模型的輸出欄位也對應到資料表，就會把這份資料當作 test data 驗證並輸出比對報告。",
    "No model is both ticked and runnable. Tick the ones you want on the Model "
    "library tab first.":
        "目前沒有已勾選且可執行的模型。請先到「模型庫」分頁勾選要使用的模型。",
    "Inputs: {names}": "輸入：{names}",
    "Outputs: {names}": "輸出：{names}",
    "⚠️ {count} input column(s) are still unmapped: {names}":
        "⚠️ 還有 {count} 個輸入欄位未對應：{names}",
    "✅ Inputs and every ground-truth column are mapped: this run will produce a "
    "validation comparison report.":
        "✅ 輸入與全部 ground truth 欄位都已對應：這次會輸出驗證比對報告。",
    "Inputs are fully mapped. Map the output columns too and this table is "
    "treated as test data.":
        "輸入已對應完成。把輸出欄位也對應到資料表，就會把這份資料當作 test data 驗證。",
    "4. Run and results": "4. 執行與結果",
    "▶ Run batch inference": "▶ 執行批次推論",
    "Open the report folder": "開啟報告資料夾",
    "Validation metrics": "驗證指標",
    "Prediction preview": "預測結果預覽",
    "Run log": "執行紀錄",
    "Message": "訊息",
    "No ground-truth column was mapped, so there are no validation metrics.":
        "沒有 ground truth 欄位，因此沒有驗證指標。",
    "No table loaded": "尚未載入資料",
    "Choose the CSV or Excel file to run inference on first.":
        "請先選擇要批次推論的 CSV 或 Excel 檔。",
    "No model selected": "尚未選擇模型",
    "Tick at least one model.": "請至少勾選一個模型。",
    "Incomplete column mapping": "欄位對應不完整",
    "These models still have unmapped input columns and will be reported as "
    "failed:\n\n{names}\n\nRun anyway?":
        "這些模型還有未對應的輸入欄位，執行後會被標記為失敗：\n\n{names}\n\n仍要繼續嗎？",
    "Cancellation requested; the run stops after the current model.":
        "已送出取消請求；目前模型完成後停止。",
    "Report written to: {path}": "報告已輸出：{path}",
    "The PDF could not be produced (every other file is intact): {error}":
        "PDF 產生失敗（其他檔案不受影響）：{error}",
    "Batch inference finished": "批次推論完成",
    "{total} model(s) finished, {validated} of them with ground truth to "
    "validate against.\n\nReport folder:\n{path}":
        "{total} 個模型完成，其中 {validated} 個有 ground truth 可驗證。\n\n報告資料夾：\n{path}",
    "Batch inference failed": "批次推論失敗",
    "Could not open the folder": "無法開啟資料夾",
    "Loading failed: {error_type}: {error}": "載入失敗：{error_type}: {error}",
    "loading failed: {error}": "載入失敗：{error}",
    "{rows} row(s)": "{rows} 列",
    "predicted {rows} row(s); no ground truth to validate against":
        "{rows} 列預測完成（無 ground truth）",

    # 批次推論引擎
    "{count} input column(s) are still unmapped: {names}":
        "尚未對應 {count} 個輸入欄位：{names}",
    "The table has no such column(s): {names}": "資料表沒有這些欄位：{names}",
    "Only some ground-truth columns are mapped, so this run produces "
    "predictions without validation.":
        "只對應到部分 ground truth 欄位，因此這次只輸出預測值，不進行驗證。",
    "No row has a complete set of input values (and ground truth, where it was "
    "mapped).":
        "沒有任何一列同時具備完整的輸入值（以及 ground truth，若有選取）。",
    "Inference failed: {error_type}: {error}": "推論失敗：{error_type}: {error}",
    "Validation needs at least two ground-truth rows; R² cannot be computed.":
        "驗證需要至少兩列 ground truth，R² 無法計算。",
    "Metric calculation failed: {error}": "指標計算失敗：{error}",
    "{count} row(s) were skipped because an input value was missing or not "
    "numeric.":
        "{count} 列因輸入值缺失或非數值而略過。",
    "{count} row(s) were left out of the validation because ground truth was "
    "missing.":
        "{count} 列因 ground truth 缺失而未納入驗證。",

    # ------------------------------------------------------------------
    # 批次驗證報告
    # ------------------------------------------------------------------
    "Batch inference and validation report": "批次推論與驗證報告",
    "Generated: {timestamp}": "產生時間：{timestamp}",
    "Source: `{path}`": "資料來源：`{path}`",
    "Worksheet: `{sheet}` ({rows:,} rows)": "工作表：`{sheet}`（共 {rows:,} 列）",
    "Models in this run: {count}": "參與模型：{count} 個",
    "Evidence boundary": "證據界線",
    "The metrics below compare each model's predictions against the ground truth "
    "in this table. They are independent generalization evidence only if these "
    "observations **never took part in that model's training or tuning**. If "
    "this table overlaps the training data, read it as a reproducibility check "
    "rather than as new evidence.":
        "以下指標是模型對本表格的預測與表格內 ground truth 的比較。"
        "只有當這些觀測值**從未參與該模型的訓練或調參**時，這些數字才構成獨立的泛化證據；"
        "若本表格與訓練資料重疊，請把它視為重現性檢查而非新的證據。",
    "No usable ground-truth column was mapped, so this run reports predictions "
    "only and computes no validation metrics.":
        "本次沒有可用的 ground truth 欄位，因此只輸出預測值，不計算任何驗證指標。",
    "Reported R² is clamped at 0: a 0 means the model did not beat the "
    "always-predict-the-mean baseline. Diagnostic R² keeps negative values for "
    "diagnosis. MAPE is descriptive only — it distorts as the true value "
    "approaches 0 — so it is never used for ranking.":
        "Reported R² 已在 0 截斷：0 代表模型沒有勝過「一律預測平均值」的基準。"
        "Diagnostic R² 保留負值供診斷。MAPE 只作描述用，當真值接近 0 時會失真，"
        "因此不作為排名依據。",
    "Model comparison (ranked by macro NMAE)": "模型比較（依 macro NMAE 排名）",
    "Rank": "排名",
    "Reported R²": "Reported R²",
    "Diagnostic R²": "Diagnostic R²",
    "Per-target metrics": "各目標指標",
    "Target": "目標",
    "Data handling audit": "資料處理稽核",
    "Table rows": "表格列數",
    "Rows used": "實際使用",
    "Skipped: input missing": "輸入缺失略過",
    "Ground truth missing": "Ground truth 缺失",
    "validated": "已驗證",
    "predictions only": "僅預測",
    "Notes": "備註",
    "Figures": "圖表",
    "Machine-readable appendix": "機器可讀附錄",
    "predicted value, actual value and residual per row and target":
        "每列每個目標的預測值、真值與殘差",
    "one row per observation, ready to paste back into the sheet":
        "每個觀測一列，可直接貼回原表",
    "macro and per-target metrics": "macro 與各目標指標",
    "runtime, model list and column mapping": "執行環境、模型清單與欄位對應",
    "Predicted vs actual — {model}": "預測值 vs 真值 — {model}",
    "Actual": "真值",
    "Predicted": "預測值",
    "Residual": "殘差",
    "Residual distribution": "殘差分佈",
    "Residual vs predicted": "殘差 vs 預測值",
    "Actual − Predicted": "真值 − 預測值",
    "Count": "次數",
    "Macro NMAE (lower is better)": "Macro NMAE（越低越好）",
    "Reported R² (higher is better)": "Reported R²（越高越好）",
    "MAPE % (descriptive only)": "MAPE %（僅供描述）",
    # ------------------------------------------------------------------
    # 訓練設定頁（重新設計版）
    # ------------------------------------------------------------------
    "Drop a CSV / Excel file here": "將 CSV / Excel 檔拖曳到這裡",
    "Confirm structure": "確認結構",
    "1 · How to measure accuracy": "1 · 如何評估準確度",
    "Cross-validation (recommended)": "交叉驗證（建議）",
    "One train / test split": "單次訓練 / 測試切分",
    "Score on a separate data file": "用另一份獨立資料檔評分",
    "Train only, no score": "只訓練，不評分",
    "Every row is predicted once by a model that never saw it. The most reliable score for small data sets.":
        "每一筆資料都會被「沒看過它」的模型預測一次。小資料最可靠的評分方式。",
    "Sets part of the data aside once and scores the models on it. Quick, but on small data the score depends a lot on which rows were picked.":
        "保留一部分資料做一次測試。速度快，但在小資料上，分數很受「剛好抽到哪幾筆」影響。",
    "Picks the best model by cross-validation on this data, then scores it once on a second, independent data file.":
        "先在這份資料上用交叉驗證挑出最佳模型，再用另一份獨立的資料檔做一次最終評分。",
    "Fits the models on every row and saves them without any score, so nothing tells you whether they actually work.":
        "用全部資料訓練並儲存模型，不做任何評分——因此無從得知模型實際上是否有效。",
    "Use the most recent rows as the test set": "用最新的資料列當測試集",
    "Retrain the kept models on all rows before saving": "儲存前，以全部資料重新訓練保留的模型",
    "Double-check the best candidates with nested cross-validation (slow)":
        "以巢狀交叉驗證複核最佳候選（較慢）",
    "Folds (K)": "折數（K）",
    "The data is cut into K parts; each part is predicted once by a model trained on the other K−1 parts. 5 is a good default. With a Group ID, K cannot exceed the number of groups.":
        "資料切成 K 份，每一份輪流由其餘 K−1 份訓練出的模型預測。預設 5 即可。設定 Group ID 時，K 不能超過群組數。",
    "Test share": "測試比例",
    "The share of rows (or of groups) set aside for scoring. At 0 % every row is used for training and no score is produced.":
        "保留下來評分的資料（或群組）比例。設為 0 % 時全部資料都拿去訓練，不會產生分數。",
    "Instead of random test rows, keep the last rows of the file (or the last groups) for testing: the model is trained on the past and scored on the future. This shows how it copes when conditions drift over time.":
        "不隨機抽測試資料，而是保留檔案最後面的資料（或最後的群組）做測試：用過去訓練、用未來評分。可以看出條件隨時間漂移時模型撐不撐得住。",
    "Fixes the random choices (splits, initial weights, synthetic rows). The same data, settings and seed reproduce the same result.":
        "固定所有隨機選擇（切分、初始權重、合成資料）。相同資料、設定與種子會得到相同結果。",
    "The score comes from the evaluation. Afterwards the kept models are trained once more on every row, so the saved models use all the data.":
        "分數來自評估階段。之後保留的模型會再用全部資料訓練一次，讓儲存的模型用上所有資料。",
    "After the first round, the best few candidates per target are re-scored with repeated nested cross-validation, tuning their settings without ever touching the test folds. More trustworthy, many times slower.":
        "第一輪結束後，每個目標的前幾名候選會用重複的巢狀交叉驗證重新評分，調參過程完全不碰測試折。結果更可信，但耗時多出數倍。",
    "Also re-check whether augmentation really helps": "同時複核資料擴增是否真的有幫助",
    "Candidates per target": "每個目標的候選數",
    "How many of the best first-round configurations per target are re-checked.":
        "每個目標要複核第一輪中排名最前的幾個設定組合。",
    "Outer folds": "外層折數",
    "Folds of the outer cross-validation that produces the confirmed score.":
        "產生複核分數的外層交叉驗證折數。",
    "Repeats": "重複次數",
    "Repeats the outer cross-validation with new random splits, which shows how much the score varies. Multiplies the run time.":
        "以新的隨機切分重複外層交叉驗證，可看出分數的變動幅度。執行時間會成倍增加。",
    "Inner folds": "內層折數",
    "Folds used inside each outer training part to choose settings, so the outer test fold never influences the choice.":
        "在每個外層訓練部分內部用來挑選設定的折數，因此外層測試折完全不影響選擇。",
    "Settings tried": "嘗試的設定數",
    "How many setting combinations each candidate may try per outer fold.":
        "每個候選在每個外層折中最多嘗試幾組設定。",
    "Re-scores the candidate with and without the selected augmentation on identical folds, so you can see whether the synthetic rows really help.":
        "在完全相同的折上，比較候選「有 / 沒有」資料擴增的分數，看合成資料是否真的有幫助。",
    "Load the separate data file": "載入獨立資料檔",
    "A file that took no part in choosing the model. It is read only for the single final score.":
        "完全沒參與模型挑選的檔案，只用於最後一次評分。",
    "No separate file loaded yet": "尚未載入獨立資料檔",
    "Row ID in that file (optional)": "該檔案的資料列 ID（選填）",
    "A column that identifies each row of the separate file. It is only used to line rows up in the report, never as a model input.":
        "用來識別獨立資料檔每一列的欄位，只用於報告中對齊資料列，絕不當作模型輸入。",
    "Column in this data": "本資料的欄位",
    "Matching column in the separate file": "獨立資料檔中對應的欄位",
    "Pick, for every input and target, the matching column of the separate file. Every one must be mapped.":
        "為每個輸入與目標選出獨立資料檔中對應的欄位，每一個都必須對應。",
    "The separate file's targets are read only after the best model has been chosen and frozen.":
        "獨立資料檔的目標值只有在最佳模型選定並凍結後才會被讀取。",
    "2 · Models to compare": "2 · 要比較的模型",
    "Recommended": "建議組合",
    "All available": "全部可用",
    "None": "全不選",
    "{count} selected": "已選 {count} 個",
    "Baselines": "基準模型",
    "Trees and boosting": "樹模型與 Boosting",
    "Pretrained for small tables": "小型表格預訓練模型",
    "Neural networks": "神經網路",
    "Ordered or grouped inputs only": "僅適用有序 / 分組輸入",
    "Other": "其他",
    "Adds this model to every compatible combination.": "將此模型加入所有相容的組合。",
    "{name} (not installed)": "{name}（未安裝）",
    "TabPFN v2: a network pre-trained on millions of synthetic tables that predicts a new table without per-dataset training. Usually one of the strongest models below a few thousand rows. Uses the v2 weights, which need no account; they download once (about 45 MB).":
        "TabPFN v2：在數百萬個合成表格上預訓練的網路，不需針對資料集訓練即可直接預測。在數千筆以下的資料通常是最強的模型之一。使用不需註冊帳號的 v2 權重，首次使用時下載一次（約 45 MB）。",
    "3 · Neural-network training": "3 · 神經網路訓練",
    "Used by: {models}": "使用此設定的模型：{models}",
    " and {count} more": " 等另外 {count} 個",
    "No neural network is ticked, so none of these settings are used.":
        "目前沒有勾選任何神經網路，這些設定不會被使用。",
    "Preset": "預設組合",
    "Quick": "快速",
    "Balanced": "平衡",
    "Thorough": "完整",
    "Custom": "自訂",
    "Fills in Max epochs and Patience. Quick 250/20, Balanced 500/30, Thorough 2000/60. Editing either value switches to Custom.":
        "自動填入「最大 epoch」與「耐心值」：快速 250/20、平衡 500/30、完整 2000/60。手動修改任一值會切換為「自訂」。",
    "Max epochs": "最大 epoch",
    "Upper limit on passes over the training rows. Training usually stops earlier through early stopping.":
        "訓練資料最多跑幾輪。通常會因提前停止而更早結束。",
    "Patience": "耐心值",
    " epochs": " epoch",
    "Stop when the early-stopping score has not improved for this many epochs, and keep the best epoch.":
        "提前停止的監看分數連續這麼多個 epoch 沒有進步就停止，並保留最佳的那一個 epoch。",
    "Rows per weight update. Smaller is noisier, larger is faster.":
        "每次更新權重使用的資料筆數。越小越不穩定，越大越快。",
    "Step size of each weight update. Too large is unstable, too small is slow.":
        "每次權重更新的步伐。太大會不穩定，太小會收斂很慢。",
    "Early-stopping share": "提前停止監看比例",
    "Share of each training part watched for early stopping. It is taken from the training rows only; test rows are never used.":
        "從每個訓練部分切出來監看提前停止的比例。只取自訓練資料，絕不使用測試資料。",
    "Model size": "模型大小",
    "Auto — grows with the training rows": "自動——隨訓練資料量調整",
    "Fixed": "固定",
    "Auto scales network width with the square root of the real training rows (500 rows = preset width, clipped to ×0.5–×3). Fixed always uses the preset width times the size factor.":
        "自動：網路寬度依「真實訓練資料筆數的平方根」縮放（500 筆 = 預設寬度，限制在 ×0.5～×3）。固定：一律使用預設寬度 × 大小倍率。",
    "Size factor": "大小倍率",
    "Extra size factor": "額外大小倍率",
    "Multiplies the network width. In Auto mode it multiplies the automatic size.":
        "放大或縮小網路寬度。自動模式下是乘在自動計算的大小上。",
    "With about {rows} training rows, networks use ×{scale:.2f} of the preset width.":
        "約 {rows} 筆訓練資料時，網路寬度為預設的 ×{scale:.2f}。",
    "The width is set per fold from the number of training rows.":
        "每一折會依該折的訓練資料筆數決定寬度。",
    "Every fold uses ×{scale:.2f} of the preset width.": "每一折都使用預設寬度的 ×{scale:.2f}。",
    "Loss functions": "損失函數",
    "How a network measures its error while training. Each extra tick trains every network once more. Huber is a good choice for noisy measurements.":
        "網路訓練時衡量誤差的方式。每多勾一個，每個網路就多訓練一次。量測雜訊大時 Huber 是不錯的選擇。",
    "4 · Scaling and repeats": "4 · 標準化與重複",
    "Standard: centre on the training mean and divide by the standard deviation. Suits most models.":
        "Standard：以訓練資料平均值置中、除以標準差。適用大多數模型。",
    "Robust: centre on the median and divide by the interquartile range, so outliers matter less.":
        "Robust：以中位數置中、除以四分位距，離群值影響較小。",
    "MinMax: squeeze into 0–1 using the training minimum and maximum. Sensitive to extreme values.":
        "MinMax：用訓練資料的最小值與最大值壓縮到 0～1。對極端值很敏感。",
    "Scaling": "標準化",
    "How inputs and targets are rescaled, learned from the training part of each fold only. Every ticked option is compared as its own configuration.":
        "輸入與目標的縮放方式，只從每一折的訓練部分學得。每個勾選的選項都會作為獨立設定比較。",
    "Repeat each model": "每個模型重複",
    "Repeats the whole cross-validation with a new random fold assignment and a new random start. More repeats give more paired scores, so the report's confidence intervals narrow and real differences become detectable. Multiplies the run time.":
        "以新的隨機分折與新的隨機起點重做整個交叉驗證。重複越多，成對的分數越多，報告中的信賴區間越窄，真正的差異才看得出來。執行時間會成倍增加。",
    "5 · Synthetic training rows (optional)": "5 · 合成訓練資料（資料擴增，選用）",
    "Mode": "模式",
    "Off — train on real rows only": "關閉——只用真實資料訓練",
    "Compare each method against no augmentation": "逐一比較每種方法與「不擴增」",
    "Synthetic rows are made only from the training part of each fold, so they can never leak into the score. 'Compare' trains one extra configuration per method; 'Combine' trains one with all methods together.":
        "合成資料只由每一折的訓練部分產生，因此不可能洩漏到評分中。「逐一比較」會為每種方法多訓練一個設定；「合併」則把所有方法一起用在一個設定。",
    "Keep the real rows in the training set": "訓練集中保留真實資料",
    "Synthetic rows per real row": "每筆真實資料產生的合成筆數",
    "0.5 adds about half as many synthetic rows as there are training rows.":
        "0.5 代表合成資料約為訓練資料筆數的一半。",
    "Multiply that by": "再乘以",
    "Repeats the synthetic-row generation. More rows and more time; this is not the same as repeating a model.":
        "重複產生合成資料。資料越多、時間越長；這和「每個模型重複」不同。",
    "Ticked: train on real plus synthetic rows. Cleared: synthetic rows only. The no-augmentation baseline is always trained as well.":
        "勾選：用真實＋合成資料訓練；取消：只用合成資料。「不擴增」的基準設定一定會一起訓練。",
    "Shape of the mixing weight between two rows. Larger mixes closer to the middle; smaller stays close to one of the two rows.":
        "兩筆資料混合權重的分布形狀。越大越接近中間；越小越貼近其中一筆。",
    "Noise level": "雜訊強度",
    "Noise as a fraction of each feature's standard deviation.": "雜訊大小，以各特徵標準差的比例表示。",
    "Chance that each feature is blanked to its mean in a synthetic row.":
        "合成資料中每個特徵被遮蔽成平均值的機率。",
    "Beta shape of the scaling applied to the minor joint X/y directions.":
        "套用在次要 X/y 聯合方向上之縮放的 Beta 形狀參數。",
    "FOMA kept components (k)": "FOMA 保留成分數（k）",
    "How many leading joint X/y directions FOMA leaves untouched.": "FOMA 保持不動的前幾個 X/y 聯合主方向數。",
    "Synthetic rows cannot add information the real rows do not have. They only help when they encode a real measurement tolerance.":
        "合成資料無法增加真實資料沒有的資訊；只有當它反映真實的量測誤差範圍時才有幫助。",
    "6 · Output": "6 · 輸出",
    "Report folder": "報告資料夾",
    "Each run creates its own run_<date>_<time> subfolder here, so earlier results are never overwritten.":
        "每次執行都會在這裡建立自己的 run_<日期>_<時間> 子資料夾，舊結果不會被覆蓋。",
    "e.g. NH3 first pass (blank uses the folder name)": "例如：NH3 第一次試跑（空白則使用資料夾名稱）",
    "Written into every kept model, and shown on the Model library tab.":
        "會寫入每個保留的模型，並顯示在「模型庫」分頁。",
    "Only the top {limit} models per target are saved, and only if their R² is above 0 (better than always predicting the mean).":
        "每個目標只儲存前 {limit} 名模型，且 R² 必須大於 0（比「永遠猜平均值」好）。",
    "Generate the combinations on the Data tab to see how large this run is.":
        "在「資料」分頁產生排列組合後，這裡會顯示本次執行的規模。",
    "Settings incomplete: {reason}": "設定不完整：{reason}",
    "This run trains about {fits:,} models: {combos} combination(s) × {models} model(s) × settings × {splits} split(s).":
        "本次約訓練 {fits:,} 個模型：{combos} 個組合 × {models} 個模型 × 設定 × {splits} 次切分。",
    "The double-check stage adds many more.": "複核階段還會再增加許多。",
    "Load data on the Data tab first.": "請先在「資料」分頁載入資料。",
    "✓ Rows are grouped by “{column}”: rows of one group are never split between training and testing.":
        "✓ 資料依「{column}」分組：同一組的資料絕不會同時出現在訓練與測試中。",
    "⚠ No Group ID. If several rows come from the same day, tank or subject, set that column as Group ID on the Data tab — otherwise the score is too optimistic.":
        "⚠ 未設定 Group ID。如果多筆資料來自同一天、同一缸或同一個體，請在「資料」分頁把該欄設為 Group ID——否則分數會過度樂觀。",
    "  Warning: no Group ID. If several rows come from the same day, tank or subject, this score is optimistic.":
        "  警告：未設定 Group ID。如果多筆資料來自同一天、同一缸或同一個體，這個分數會過度樂觀。",
    "  Holdout uses the most recent rows (data order) as the test set.":
        "  Holdout 以最新的資料列（依資料順序）作為測試集。",
    "Suggested as the Group ID: several rows share the same value, so they are not independent. Rows of one group are kept together when splitting. Set it back to Skip if every row is independent.":
        "建議作為 Group ID：多筆資料共用相同的值，彼此並不獨立。切分時同一組會放在一起。若每一筆都是獨立的，請改回「略過」。",
    "{count} extreme value(s), e.g. {value:g} — typo or another population?":
        "{count} 個極端值，例如 {value:g}——輸入錯誤，或是另一個族群？",
    "constant column — carries no information": "常數欄位——不含任何資訊",
    "exactly {value:.4g} × {other} — the same information": "恰好是 {value:.4g} × {other}——資訊完全相同",
    "ρ = {value:.2f} with {other} — nearly the same information": "與 {other} 的 ρ = {value:.2f}——資訊幾乎相同",
    "⚠ {count} data check(s) flagged in the Audit column.": "⚠ 稽核欄標出 {count} 項資料檢查。",
    # ------------------------------------------------------------------
    # 啟動檢查
    # ------------------------------------------------------------------
    "Start-up check: {gpu}; {workspace}": "啟動檢查：{gpu}；{workspace}",
    "GPU ready: {name}": "GPU 可用：{name}",
    "CPU mode (GPU disabled by REGRESSION_FORCE_CPU)": "CPU 模式（已用 REGRESSION_FORCE_CPU 停用 GPU）",
    "CPU mode — no usable GPU": "CPU 模式——沒有可用的 GPU",
    "The program runs on the CPU instead. Neural networks and TabPFN train more slowly; every other model is unaffected.":
        "程式會改用 CPU 執行。神經網路與 TabPFN 會訓練得比較慢，其他模型不受影響。",
    "An NVIDIA driver is installed, but this copy of the program contains the CPU-only PyTorch build ({torch}), so it cannot use the GPU. Use the CUDA release, or run install.bat for a source installation.":
        "已安裝 NVIDIA 驅動程式，但這份程式內含的是 CPU 版 PyTorch（{torch}），無法使用 GPU。請改用 CUDA 版發行檔；若是原始碼安裝，請執行 install.bat。",
    "This copy of the program contains the CPU-only PyTorch build.": "這份程式內含的是 CPU 版 PyTorch。",
    "No NVIDIA graphics driver was found. If this computer has an NVIDIA card, install the latest driver from nvidia.com and restart the program.":
        "找不到 NVIDIA 顯示卡驅動程式。如果這台電腦有 NVIDIA 顯示卡，請到 nvidia.com 安裝最新驅動程式後重新啟動程式。",
    "An NVIDIA driver is installed, but CUDA {cuda} cannot start on it. Update the NVIDIA driver to the latest version and restart the program.":
        "已安裝 NVIDIA 驅動程式，但 CUDA {cuda} 無法在上面啟動。請將 NVIDIA 驅動程式更新到最新版後重新啟動程式。",
    "The GPU {name} was found, but a test calculation failed: {detail}. The card may be too old or too new for this CUDA {cuda} build, or the driver may be outdated.":
        "偵測到 GPU {name}，但測試運算失敗：{detail}。可能是顯示卡對這個 CUDA {cuda} 版本來說太舊或太新，或驅動程式版本過舊。",
    "No usable GPU": "沒有可用的 GPU",
    "CUDA GPU acceleration is not available.": "無法使用 CUDA GPU 加速。",
    "Don't show this again": "不要再顯示",
    "TabPFN weights missing": "缺少 TabPFN 權重",
    "Download the TabPFN v2 weights now (about 45 MB, no account needed)?": "要現在下載 TabPFN v2 權重嗎？（約 45 MB，不需註冊帳號）",
    "They are saved to {path}. Without them TabPFN downloads them the first time it is used, which fails on an offline computer.":
        "會存到 {path}。沒有預先下載的話，TabPFN 會在第一次使用時才下載，離線電腦上就會失敗。",
    "Don't ask again": "不要再詢問",
    "Downloading the TabPFN v2 weights…": "正在下載 TabPFN v2 權重…",
    "Downloading the TabPFN v2 weights… {done:.1f} MB": "正在下載 TabPFN v2 權重… {done:.1f} MB",
    "TabPFN weights": "TabPFN 權重",
    "Saved to {path}.": "已儲存到 {path}。",
    "The download failed: {error}\n\nOn an offline computer, copy tabpfn-v2-regressor.ckpt into {folder} by hand.":
        "下載失敗：{error}\n\n離線電腦請手動把 tabpfn-v2-regressor.ckpt 複製到 {folder}。",
    "created folders: {names}": "已建立資料夾：{names}",
    "created settings.json": "已建立 settings.json",
    "installed example models: {names}": "已安裝範例模型：{names}",
    "TabPFN weights ready": "TabPFN 權重已就緒",
    "Download": "下載",
    "Not now": "暫不下載",
    # --- Auto Digging and XAI
    '0 · How to choose the settings': '0 · 如何決定設定',
    'Manual: I pick the models and settings': '手動：由我挑選模型與設定',
    'Auto Digging: plan and run the search for me': 'Auto Digging：由程式規劃並執行搜尋',
    'Every ticked combination of model, scaler, loss and augmentation is compared.':
        '所有勾選的模型、縮放方式、損失函數與資料擴增組合都會互相比較。',
    'The program profiles the data, then searches in stages ordered by how much each setting usually matters, narrowing the candidates after every stage.':
        '程式先分析資料特性，再依各設定通常的影響大小分階段搜尋，每個階段結束後縮小候選範圍。',
    'Stages, in order of expected influence: 1 model architecture → 2 augmentation → 3 early-stopping patience → 4 scaler and loss → 5 hyperparameters (coarse, then fine) → 6 final check on fresh fold partitions. A stage keeps a change only if it lowers the error by at least 1 %; the report lists every trial.':
        '依預期影響排序的階段：1 模型架構 → 2 資料擴增 → 3 提早停止的耐心值 → 4 縮放方式與損失函數 → 5 超參數（先粗後細）→ 6 在全新分折上做最後確認。每個階段只有在誤差至少降低 1 % 時才採用變更；報告會列出每一次試驗。',
    'You choose the evaluation, models, training settings and augmentation below.':
        '在下方自行選擇評估方式、模型、訓練設定與資料擴增。',
    'Search budget': '搜尋預算',
    'Standard (recommended)': '標準（建議）',
    "How wide each stage's grid is and how many repetitions (new fold partitions) each stage uses. Small data automatically gets extra repetitions.":
        '決定每個階段的搜尋範圍有多寬，以及使用幾次重複（每次都是新的分折）。資料量小時會自動增加重複次數。',
    'Quick: 1 repetition while screening, 2 on the final partitions, small search grids. Good for a first look or a large dataset.':
        '快速：篩選時重複 1 次、最後確認重複 2 次，搜尋範圍較小。適合初步了解或大型資料。',
    'Standard: wider augmentation, patience, scaler/loss and hyperparameter grids; 3 repetitions on fresh final partitions. Recommended.':
        '標準：較寬的資料擴增、耐心值、縮放／損失與超參數範圍；最後在全新分折上重複 3 次。建議使用。',
    'Thorough: the widest grids, 5 final repetitions and a repeated nested Confirmation of the finalists. Takes several times longer.':
        '完整：最寬的搜尋範圍、最後重複 5 次，並對決選者做重複的巢狀確認。耗時是標準的數倍。',
    'Consider every installed model (recommended)': '考慮所有已安裝的模型（建議）',
    'Start from every installed model; models that do not suit the data size or input structure are left out automatically. Untick to start only from the models ticked in box 2.':
        '從所有已安裝的模型開始；不適合資料量或輸入結構的模型會自動排除。取消勾選則只從第 2 區勾選的模型開始。',
    'Preview the plan': '預覽計畫',
    'Folds: {folds}; repetitions (screen / refine / final): {repeats}': '分折數：{folds}；重複次數（篩選／精煉／最後）：{repeats}',
    'Stage 1 · architecture: {models}': '階段 1 · 模型架構：{models}',
    'Stage 2 · augmentation (best {keep}): original, {methods}': '階段 2 · 資料擴增（前 {keep} 名）：original、{methods}',
    'Stage 3 · patience: {grid}': '階段 3 · 耐心值：{grid}',
    'Stage 4 · scaler: {scalers}; loss: {losses}': '階段 4 · 縮放方式：{scalers}；損失函數：{losses}',
    'Stage 5 · hyperparameters: {coarse} coarse + {fine} fine trials (best {keep})':
        '階段 5 · 超參數：粗搜 {coarse} 組 + 細搜 {fine} 組（前 {keep} 名）',
    'Stage 6 · final check of {count} finalist(s) on fresh fold partitions': '階段 6 · 在全新分折上最後確認 {count} 個決選者',
    'Then: repeated nested Confirmation of the finalists': '接著：對決選者做重複的巢狀確認',
    'Then: XAI of the winner and a re-test without the inputs it marks as removable':
        '接著：對最佳模型做 XAI，並在拿掉可移除的輸入後重新測試',
    'Left out: {items}': '已排除：{items}',
    'About {fits:,} model fits in total.': '總共約 {fits:,} 次模型訓練。',
    'Auto Digging always uses cross-validation and chooses the number of folds and repetitions from the number of rows or groups.':
        'Auto Digging 一律使用交叉驗證，並依資料列數或群組數決定分折與重複次數。',
    'Auto Digging plan: about {fits:,} model fits for {combos} combination(s).':
        'Auto Digging 計畫：{combos} 個組合，約 {fits:,} 次模型訓練。',
    'Auto Digging sizes the search from the data. Press “Preview the plan” to see the stages and the approximate number of model fits.':
        'Auto Digging 會依資料決定搜尋規模。按「預覽計畫」可查看各階段與大約的模型訓練次數。',
    'Explain the best model of each target (XAI)': '解釋每個目標的最佳模型（XAI）',
    "After the run, the report's rank-1 model of every target is explained: permutation importance with confidence intervals, SHAP values, ALE and partial-dependence curves, and a correlation map of the inputs. Each input gets a verdict: keep, redundant (a correlated partner carries the same information) or a candidate for removal.":
        '執行結束後，解釋報告中每個目標排名第 1 的模型：含信賴區間的置換重要性、SHAP 值、ALE 與部分相依曲線，以及輸入之間的相關圖。每個輸入都會得到判定：保留、冗餘（有高度相關的輸入帶有相同資訊），或可考慮移除。',
    'Also retrain without each input (drop-column test)': '另外逐一拿掉每個輸入重新訓練（drop-column 測試）',
    'Retrains the model once per input with that input removed, on identical folds. The most direct test of whether an input can be dropped; costs one extra cross-validation per input (skipped above 30 inputs).':
        '每個輸入各拿掉一次，在相同分折上重新訓練。這是判斷輸入能否移除最直接的檢驗；每個輸入多花一次交叉驗證（超過 30 個輸入時略過）。',
    'Writing the report (tables, figures and statistics)…': '正在撰寫報告（表格、圖表與統計）…',

    # ------------------------------------------------------------------
    # ⑤ 邊緣部署
    # ------------------------------------------------------------------
    "⑤ Edge deployment": "⑤ 邊緣部署",
    "Edge deployment finished: {path} — refreshing the model library…":
        "邊緣部署完成：{path}　正在更新模型庫…",
    "no limit": "不限",
    "1. Original model and its training data": "1. 原始模型與其訓練資料",
    "Training data:": "訓練資料：",
    "Choose…": "選擇…",
    "Group ID column:": "群組 ID 欄位：",
    "2. Target device": "2. 目標裝置",
    "3. Smaller variants to try": "3. 要嘗試的小型變體",
    "Distilled students (trained on the original model's answers):": "蒸餾學生模型（以原始模型的輸出為訓練目標）：",
    "Also compress the original model directly when its form allows it": "原始模型的形式允許時，也直接壓縮原始模型",
    "Linear models are exported exactly; Linear/BatchNorm/ReLU networks are folded into dense layers; random and extra-trees forests are exported tree by tree (and as smaller forests).":
        "線性模型可精確匯出；Linear/BatchNorm/ReLU 網路會摺疊成全連接層；隨機森林與極端隨機樹會逐棵匯出（也會嘗試較小的森林）。",
    "Number formats (quantization):": "數值格式（量化）：",
    "Magnitude pruning of neural networks (share of weights removed):": "神經網路的幅值剪枝（移除權重的比例）：",
    "Reset to the device's defaults": "還原為此裝置的預設",
    "4. Evaluation": "4. 評估",
    "Cross-validation folds:": "交叉驗證分折數：",
    "Repeats:": "重複次數：",
    "Non-inferiority margin:": "非劣性界限：",
    "Random seed:": "隨機種子：",
    "Every variant is rebuilt inside each fold from an original model refitted on that fold, then scored on the held-out rows. A variant is non-inferior when its NMAE is credibly within the margin (a share of the original's NMAE) of the original's (corrected paired t-test, Holm-adjusted).":
        "每個變體都在各分折內，由在該分折重新訓練的原始模型重新建立，再於保留資料上評分。若變體的 NMAE 可信地落在原始模型 NMAE 的界限內（界限為原始 NMAE 的一定比例；校正配對 t 檢定，Holm 調整），即判定為非劣。",
    "5. Run and results": "5. 執行與結果",
    "▶ Start edge deployment": "▶ 開始邊緣部署",
    "Stop": "停止",
    "Open the output folder": "開啟輸出資料夾",
    "Open the PDF report": "開啟 PDF 報告",
    "Export the selected variant": "匯出選取的變體",
    "Export the selected row for the device chosen above": "依上方選擇的裝置匯出選取的那一列",
    "Variants": "變體",
    "Choose the model's training data": "選擇模型的訓練資料",
    "(none: rows are independent)": "（無：各列彼此獨立）",
    "Running…": "執行中…",
    "The run failed; see the run log.": "執行失敗，請查看執行紀錄。",
    "Edge deployment failed": "邊緣部署失敗",
    "Variant": "變體",
    "95% CI": "95% 信賴區間",
    "Loss vs original": "相對原始模型的損失",
    "Agreement R²": "與原始模型一致度 R²",
    "Non-inferiority p (Holm)": "非劣性 p（Holm）",
    "Non-inferior": "非劣",
    "Flash": "Flash",
    "Est. latency": "預估延遲",
    "Fits the device": "符合裝置限制",
    "Exported {variant} for {device} to {path}": "已將 {variant} 針對 {device} 匯出至 {path}",
    "Export finished": "匯出完成",
    "Exported to:\n{path}\n\nFiles: {count}. The README.md in that folder explains how to build and call the model on {device}.":
        "已匯出至：\n{path}\n\n檔案數：{count}。該資料夾中的 README.md 說明如何在 {device} 上編譯與呼叫此模型。",
    "Edge deployment in progress": "邊緣部署執行中",
    "An edge deployment run is still in progress. Stop it and close?": "邊緣部署仍在執行中。要停止並關閉嗎？",
    "Results appear here: accuracy loss, size and estimated speed of every variant, with the recommended one marked ★.":
        "結果會顯示在這裡：每個變體的準確度損失、大小與預估速度，推薦的變體以 ★ 標示。",
    "(no model trained by this program in the library yet)": "（模型庫中還沒有本程式訓練的模型）",
    "Train a model on tab ① first; edge deployment starts from a saved model.": "請先在分頁 ① 訓練模型；邊緣部署從已儲存的模型開始。",
    "NMAE recorded at training: {value}": "訓練時記錄的 NMAE：{value}",
    "As recorded with the model: {column}": "沿用模型記錄的欄位：{column}",
    "Not recorded with this model: choose the file it was trained on": "此模型未記錄訓練資料：請選擇它訓練時使用的檔案",
    "Not found: {path}": "找不到：{path}",
    "Training data needed": "需要訓練資料",
    "Choose the data file the original model was trained on.": "請選擇原始模型訓練時使用的資料檔。",
    "Nothing to try": "沒有可嘗試的變體",
    "Tick at least one number format.": "請至少勾選一種數值格式。",
    "Tick at least one student, or direct compression of the original model.": "請至少勾選一種學生模型，或勾選直接壓縮原始模型。",
    "Stopping at the next safe point…": "將在下一個安全點停止…",
    "Exported to: {path}": "已匯出至：{path}",
    "Choose a variant": "請選擇變體",
    "Select a smaller variant in the table; the original model is not exported.": "請在表格中選擇一個小型變體；原始模型不會被匯出。",
    "Larger than the device budget": "超出裝置預算",
    "{variant} needs {flash} of flash and {ram} of RAM; the budget for {device} is {budget_flash} and {budget_ram}. Export anyway?":
        "{variant} 需要 {flash} 的 Flash 與 {ram} 的 RAM；{device} 的預算為 {budget_flash} 與 {budget_ram}。仍要匯出嗎？",
    "Edge deployment cancelled.": "邊緣部署已取消。",
    "Export formats: {formats}": "匯出格式：{formats}",
    "Invalid settings": "設定無效",
    "yes": "是",
    "no": "否",
    "Export failed": "匯出失敗",
    "Budget for the model: {flash} flash, {ram} RAM": "模型可用預算：Flash {flash}、RAM {ram}",
    "★ Recommended for {device}: {variant}": "★ 推薦給 {device}：{variant}",
    "Xtensa LX6/LX7, 240 MHz, single-precision FPU, 520 KB SRAM": "Xtensa LX6/LX7，240 MHz，單精度 FPU，520 KB SRAM",
    "Cortex-M4F, ~64 MHz, single-precision FPU, 256 KB SRAM": "Cortex-M4F，約 64 MHz，單精度 FPU，256 KB SRAM",
    "8-bit AVR, 16 MHz, no FPU, 32 KB flash, 2 KB SRAM": "8 位元 AVR，16 MHz，無 FPU，32 KB Flash，2 KB SRAM",
    "Cortex-A72/A76, 1.5–2.4 GHz, NEON, 1–8 GB RAM": "Cortex-A72/A76，1.5–2.4 GHz，NEON，1–8 GB RAM",
    "ARMv8 big core, ~2.4 GHz": "ARMv8 大核心，約 2.4 GHz",
    "x86-64 / Apple silicon, ~3.5 GHz": "x86-64 / Apple silicon，約 3.5 GHz",
    "Builds with the Arduino-ESP32 core or ESP-IDF; const arrays stay in flash (.rodata).":
        "可用 Arduino-ESP32 core 或 ESP-IDF 編譯；const 陣列會留在 Flash（.rodata）。",
    "Compile with -O2; keep the model call out of interrupt handlers.": "以 -O2 編譯；不要在中斷處理常式中呼叫模型。",
    "ESP32-S3 can accelerate int8 dot products further with Espressif's ESP-NN library.":
        "ESP32-S3 可再用 Espressif 的 ESP-NN 函式庫加速 int8 內積。",
    "Builds with Arduino (mbed / STM32duino cores), STM32CubeIDE, Zephyr or plain arm-none-eabi-gcc.":
        "可用 Arduino（mbed / STM32duino core）、STM32CubeIDE、Zephyr 或 arm-none-eabi-gcc 編譯。",
    "Compile with -O2 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard.": "以 -O2 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard 編譯。",
    "int8 layers map onto CMSIS-NN style SMLAD multiply-accumulates.": "int8 層對應到 CMSIS-NN 風格的 SMLAD 乘加運算。",
    "Weights are stored with PROGMEM and read with pgm_read_*, so they use flash, not the 2 KB of SRAM.":
        "權重以 PROGMEM 儲存並用 pgm_read_* 讀取，因此佔用 Flash，而不是僅有 2 KB 的 SRAM。",
    "There is no FPU: integer models are far faster than float32 here.": "沒有 FPU：在此裝置上整數模型遠比 float32 快。",
    "Leave at least half of the SRAM for the sketch's own variables and stack.": "請至少保留一半的 SRAM 給 sketch 自己的變數與堆疊。",
    "The numpy runtime needs only `pip install numpy`; no PyTorch or scikit-learn.": "numpy 執行環境只需 `pip install numpy`，不需要 PyTorch 或 scikit-learn。",
    "For lowest latency compile the C version: gcc -O3 -mcpu=native -o edge_test main.c -lm.":
        "若要最低延遲，請編譯 C 版本：gcc -O3 -mcpu=native -o edge_test main.c -lm。",
    "The original model also runs here with the full Python stack, at much higher cost.": "原始模型也能在此以完整 Python 環境執行，但成本高得多。",
    "Android: add edge_model.h to the NDK/CMake target and call edge_predict through JNI.":
        "Android：把 edge_model.h 加入 NDK/CMake 目標，透過 JNI 呼叫 edge_predict。",
    "iOS: add edge_model.h to the Xcode target and expose it through the bridging header.":
        "iOS：把 edge_model.h 加入 Xcode 目標，透過 bridging header 公開。",
    "edge_model.json carries the same weights for a pure Kotlin/Swift/JavaScript port.":
        "edge_model.json 含有相同的權重，可用於純 Kotlin/Swift/JavaScript 移植。",
    "The saved .joblib bundle runs in this program's model library and inference tabs.":
        "儲存的 .joblib 套件可在本程式的模型庫與推論分頁中執行。",
    "edge_predict.py runs anywhere numpy does; the C header builds with gcc, clang or MSVC.":
        "edge_predict.py 可在任何有 numpy 的環境執行；C 標頭檔可用 gcc、clang 或 MSVC 編譯。",
    "Linear": "線性",
    "MLP 8": "MLP 8",
    "MLP 16-8": "MLP 16-8",
    "MLP 32-16": "MLP 32-16",
    "Decision tree d4": "決策樹 d4",
    "Decision tree d6": "決策樹 d6",
    "Boosted trees 30×d3": "梯度提升樹 30×d3",
    "float32 (no quantization)": "float32（不量化）",
    "float16 weights": "float16 權重",
    "integer (int8 weights, int16 trees)": "整數（int8 權重、int16 樹）",
    "It is the smallest variant that fits the device and is non-inferior to the original model (Holm-adjusted p = {p} for a loss below the margin).":
        "這是符合裝置限制、且對原始模型非劣的最小變體（損失低於界限的 Holm 調整 p = {p}）。",
    "No variant met the non-inferiority margin, so the most accurate variant that fits the device is recommended; expect about {loss} NMAE relative to the original.":
        "沒有變體通過非劣性界限，因此推薦符合裝置限制中最準確的變體；預期 NMAE 相對原始模型約變化 {loss}。",
    "The original model itself also runs on this device.": "原始模型本身也能在此裝置上執行。",
    "No variant fits the device budget; the smallest one is shown, but it will not fit as is.":
        "沒有變體符合裝置預算；顯示的是最小的變體，但它無法直接放入此裝置。",
}
