# CPEN 502 Part 3 完整執行步驟

本套件使用 Classic Robocode 1.9.5.6。沿用 Part 2 的六種動作與獎勵，但以連續狀態神經網路取代 LUT。請使用 C:\CPEN502_Part3 等短路徑，避免 OneDrive 長路徑問題。

## 1. 解壓與環境

在 repository 裡的 part3 資料夾開啟 PowerShell，執行下列指令。

```powershell
$env:ROBOCODE_HOME = "C:\robocode"
$jdk17 = Get-ChildItem "C:\Program Files\Eclipse Adoptium" -Directory -Filter "jdk-17*" | Select-Object -First 1
if (-not $jdk17) { throw "找不到 JDK 17，請先確認安裝位置" }
$env:JAVA_HOME = $jdk17.FullName
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
java -version
javac -version
Test-Path "$env:ROBOCODE_HOME\libs\robocode.jar"
python -m pip install numpy pandas matplotlib
```

Java/javac 應為 17，Test-Path 應為 True。這份交付的實測使用 Linux/OpenJDK 21.0.13，透過 ECJ 3.37.0 編譯為 Java 17 相容 class；你的 Windows JDK 17 可直接用以下 build.py 重新編譯。隨機種子相同仍可能因 JVM、排程或 skipped turns 產生不同勝率。

## 2. 編譯及測試

```powershell
python build.py --home "$env:ROBOCODE_HOME"
```

預期顯示 PASS，最後顯示 BUILD AND CHECKS PASSED。會檢查所有權重的數值梯度、特徵連續性、終局 target、replay 容量與更新次數、學習效果、權重與 momentum 存取、損壞模型檔拒絕。

build.py 把 Java class 放在 classes/，控制器放在 runner/。使用 minimal engine 複製，不會將 C:\robocode\robots\deps\venv 複製到實驗資料夾，也不會修改 Part 2 機器人。

## 3. 快速對戰測試

本套件已附經實測的 models/pretrained.nn。先用它測試，不必先重跑整個超參數搜尋：

```powershell
python run_online.py --home "$env:ROBOCODE_HOME" --rounds 20 --evaluation 10 --seeds 1 --output smoke
```

九個學習條件各跑 20 訓練 + 10 評估回合，另有 10 回合不更新的預訓練參考，共 280 回合。正常結束會顯示 DONE。只會寫入 smoke/，不會覆寫隨附的正式 results/。

每組評估 updates 必須為 0，並由程式檢查模型與訓練後的模型位元組完全一致。這包含 momentum 狀態，評估期間不會清空 momentum 或進行反向傳播。

## 4. 重跑 LUT 靜態訓練與超參數搜尋

若要完全保留交付結果，請先複製整份套件到另一個短路徑後再重跑。下列指令會更新 offline/ 與 models/pretrained.nn：

```powershell
python run_offline.py --home "$env:ROBOCODE_HOME" --epochs 400
```

使用的是你 Part 2 的 q_dense_e01_seed0.lut。prepare_data.py 驗證並匯出 987 個已訪問的 Q 值；固定依 state 分割 675/155/157 個 train/validation/test 樣本。同一 state 的不同動作不會跨分割。未訪問的零值不當成已知的監督標籤。

搜尋 hidden={16,32,64}、learning rate={0.001,0.01,0.05}、momentum={0,0.9}，每組 seeds={0,1,2}，共 54 次訓練。每個 seed 依最小驗證 RMS 保留 checkpoint，再依三個 seeds 的平均驗證 RMS 選超參數；選該組中驗證 RMS 居中的 seed 作為代表模型。test 不用來挑參數或 epoch。

每組最多 400 epochs。數值發散的 run 明確標示 best_epoch=-1、val_rmse=Infinity，該組超參數不會勝選，不會悄悄刪除失敗試驗。

主要輸出：offline/grid.csv、curves.csv、selected.csv、predictions.csv，以及 models/pretrained.nn。

## 5. 重跑正式線上實驗

要保留交付的 results/，使用不同的輸出資料夾：

```powershell
python run_online.py --home "$env:ROBOCODE_HOME" --rounds 600 --evaluation 200 --seeds 3 --output my_results
```

九組條件包含預訓練與隨機初始化、gamma={0,0.5,0.9,0.95,0.99}、replay n={1,4,16,32}。共 9×3×(600+200)+3×200=22,200 個分析回合。

訓練 epsilon=0.1，評估 epsilon=0 且 learning=false。每個條件從相同的預訓練權重或指定 seed 的隨機權重開始；條件間不沿用已學過的模型。每個條件在自己的 600 個 rounds 內跨 round 保留網路與 replay。

若中斷，使用相同指令即可續跑。完整階段會 SKIP；不完整訓練從零/指定預訓練模型重新開始，評估缺失則只重新評估。最多自動嘗試三次，所有失敗紀錄保留在該輸出資料夾的 diagnostics/。不會補造缺失資料。

若更改 rounds、seeds 或預訓練模型，請改用新的 --output，避免不同設定混在一起。

## 6. 驗證與分析

```powershell
python verify_results.py --results results
python analyze.py --results results
```

如需分析自行重跑的實驗，將兩行的 results 參數值改為 my_results。分析會更新 summary.csv、summary.json、offline/grid_aggregated.csv 以及 figures/。

## 7. GUI 觀看已訓練模型

先完成 build.py，再執行：

```powershell
New-Item -ItemType Directory -Force "$env:ROBOCODE_HOME\robots\nnrobot" | Out-Null
Copy-Item .\classes\nnrobot\*.class "$env:ROBOCODE_HOME\robots\nnrobot\" -Force
$dataDir = "$env:ROBOCODE_HOME\robots\nnrobot\NeuralTank.data"
New-Item -ItemType Directory -Force $dataDir | Out-Null
Copy-Item .\results\warm_g095_n1_seed0.nn "$dataDir\initial.nn" -Force
@'
seed=10000
epsilon=0
gamma=0.95
replay=1
intermediate=true
learning=false
initial=initial.nn
'@ | Set-Content -Encoding ascii "$dataDir\config.properties"
```

開啟 Classic Robocode，選 nnrobot.NeuralTank 與 sample.SpinBot，戰場 800×600。此設定只觀察策略，不改權重。也可以換成另一個你想觀察的 .nn checkpoint。

## 報告與實作的重要說明

- live state 沒有 energy/distance/bearing bins 或 near-wall flag；只有連續縮放、sin/cos 與合理範圍 clipping。動作仍為六個離散選項。
- 網路是 12-H-1、tanh hidden、linear output；Q 值不限制在 sigmoid 的輸出範圍。
- 預訓練使用 bin 代表值，無法還原 Part 2 當時真正的連續觀測，因此靜態 RMS 不等於對戰勝率。
- Replay 儲存最近 n 筆 transition，每次 decision 對目前 buffer 做一次隨機順序的逐筆 backprop；buffer 尚未填滿時做 min(n,已觀測筆數) 次，n=1 即單筆更新。target 每次更新時重新計算，terminal 不 bootstrap。
- 線上保留 Part 2 的 alpha=0.1：先算 Q+alpha×TD error，再作網路回歸；此 alpha 與 NN learning rate 是兩個不同的參數。
- gamma 比較固定共用來自 Part 2 gamma=0.95 的預訓練初始化，因此結論限於這個 warm-start 設定。
- n 越大也代表更多計算量，並非只有去相關效果；報告同時提供更新次數及 backprop 耗時。
- 依題意只實作一個網路。報告解釋第二個 target network 的用途，但不假稱已在這次實驗中實作。
