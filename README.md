# BimVFI-interp-python (BIP)

BiM-VFIエンジンを活用し、GUIで簡単に操作できる動画フレーム補間ツールです。
重複フレームの削除やシーンチェンジの検出機能を備え、自然で滑らかな補間動画を生成します。

## ✨ 主な機能
 Intel GPU（`torch.xpu`）と CUDA（NVIDIA）環境を自動で認識します。
自動選択・検出済みデバイスの個別選択・CPUのみを選べます（下記の「複数GPUで並列補間」参照）。
* **高精度な補間ロジック**:
  * PySceneDetect（`AdaptiveDetector`）によるシーンチェンジ（カット変わり）の検出。不自然なブレンドを防ぎます（既定のしきい値は 3.0）。
  * 重複フレームを自動検出し、無駄な処理を省きつつ必要な箇所だけを的確に補間。
* **SSDに優しい一時処理**:
 中間JPEG（何千枚にもなるフレーム画像）は既定で **メモリディスク (tmpfs)** 上で処理します。<br>
  SSDへの書き込みがほぼ消えます。メモリが足りない人向けに
  GUIから従来どおりディスク (`./temp`) を使うこともできます（下記の「一時ファイルはメモリ上で処理」参照）。
* **計算エンジンの切り替え**:
 「相関計算（costvol）の方式」と「事前コンパイル（実行形式）」をGUIから切り替えられます。
 Intel Arc（XPU）専用の Triton costvol カーネル、`torch.compile`、bf16重み＋channels_last（NHWC）などを
 バックエンド／オプションで有効化できます（下記の「バックエンドと事前コンパイル」参照）。
* **処理の中断**:<br>
 実行中の処理は STOP ボタンで中断できます。ステージの区切りで停止要求を確認し、一時フォルダを掃除して終了します。

## ⚙️ バックエンドと事前コンパイル

GUIの「設定の変更」→「計算エンジン・事前コンパイル」で設定します。
「相関計算（costvol）の方式」と「事前コンパイル（実行形式）」は独立した設定です。

### 相関計算（costvol）の方式（configキー: `backend`）

| 選択肢 | configキー | 内容 |
|---|---|---|
| 自動（GPUなら Triton優先 costvol）※既定 | `"backend": "auto"` | GPUでは Triton優先のArc専用経路を試行（失敗時は Inductor → 標準へ降格）、CPUでは標準経路 |
| PyTorch標準（安定・Arc専用最適化なし） | `"backend": "pytorch"` | 標準実装 |
| PyTorch標準（ベクトル化 costvol） | `"backend": "pytorch_vec"` | 標準実装のベクトル化版 |
| Intel Arc専用（Triton優先・失敗時フォールバック） | `"backend": "arc"` | Triton → Inductor → ベクトル化の順に試行 |
| Intel Arc専用（Inductor版 costvol） | `"backend": "arc_inductor"` | `torch.compile` で生成した costvol |

Arc専用オプション（`arc_compile` / `arc_lowp`、いずれも既定は `1`）は、
**XPU かつ Arc系バックエンド（`auto` / `arc` / `arc_inductor`）のときだけ**有効です。
CPU実行や PyTorch標準系バックエンドでは無視されます。CUDAでは重み軽量化や全体の
`torch.compile` は効かず、costvol の Triton → Inductor 経路のみ試行されます。

* `arc_compile`: 非AOTI（`.pt2`）時にモデル全体を `torch.compile` する。
* `arc_lowp`: 重みを bf16 にし、channels_last（NHWC）にする（暗部に画質差が出る場合あり）。
  XPUではチェックを外しても、途中計算（autocast）の bf16 は維持されます。

ワンクリックで切り替える「かんたんプリセット」も用意されています。
「画質安定（推奨）」「速度優先（Arc実験）」「コンパイルなし（検証用）」の3種です。

### 事前コンパイル（実行形式）（configキー: `precompile`）

`torch.compile` は起動のたびに計算グラフを作り直すため、処理が始まるまで待ちます。
既定ではモデルを**一度だけ**コンパイルして `.pt2` ファイルに保存し、次回からはそのファイルを
読み込むだけで処理が始まります。`.pt2` の生成は GPU（XPU / CUDA）でのみ行われます。
保存先は `"precompile_dir"`

ファイルには解像度・ピラミッド段数・精度・重み・costvol方式・デバイス・コードの指紋が記録されており、
設定や重みが変わると自動で別ファイルになり、古いものは使われません（ログに理由が出ます）。
生成や読み込みに失敗しても、従来の `torch.compile` 経路や通常実行に自動で戻るだけで処理は止まりません。
生成は複数プロセス間のロックで直列化され、待機したワーカーは生成済みファイルを再利用します。

## 複数GPUで並列補間

GUIの「設定の変更」→「実行デバイス」で、次の3つから選べます。

* **自動で選ぶ（GPU優先）**: 従来どおり自動でGPUを選択します。
* **検出されたデバイスから選ぶ**: 検出されたXPU / CUDAをチェックボックスで単数・複数選択します。
  「再検出」で最新のデバイス構成に更新できます。内蔵GPUや未検出の保存値も表示します。
* **CPUのみ**: CPUで実行します。

## 一時ファイルはメモリ上で処理（SSD保護）

このアプリは補間中に **数千枚の中間JPEG** を作ります。従来はアプリフォルダの
`temp/`（＝SSD/HDD）に書いていたため、動画1本で数GB〜十数GBを無駄に書き込んでいました。

既定では **メモリディスク (tmpfs / RAMディスク)** 上の
`bimvfi_temp` フォルダ（空き容量が最大の tmpfs。Linuxでは通常 `/dev/shm/bimvfi_temp`）で処理します。
最終出力の動画だけがディスクに書き出されます。

* **自動降格**: メモリディスクが見つからない、または必要容量（解像度・フレーム数・補間倍率から見積もった
  約 `2×倍率×フレーム数` 枚分）が空きに収まらない場合は、**自動でディスク使用に切り替わります**。
  切り替わった場合はログに `[WARN]` が出ます。
  `ram_temp_path` にアプリフォルダや `material` フォルダ内を指定した場合も、安全のためディスク使用に切り替わります。
* **メモリ使用量の目安** (ログにも実際の見積もりが表示されます):
  * HD (1280x720)・30fps・5分・2倍補間 → 約 7〜8GB
  * フルHD (1920x1080)・60fps・5分・2倍補間 → 約 30GB

  足りない場合は「SSD / HDD」を選ぶか、メモリを増やす / tmpfs を大きくしてください。
* **解放タイミング**: 処理完了時（`tempフォルダを残す` を外したとき）、処理中断時、
  そして **アプリ終了時** に解放されます。「tempフォルダを残す」を有効にすると
  完了直後は残りますが、アプリを閉じればメモリは返ります。
  RAMモードではフォルダの中身を空にしてメモリを返します（フォルダ自体は残ります）。

### Windows で使うには

windowsでの動作は未検証です。

### Linux で使うには

`/dev/shm`（既定でメモリサイズの半分）を自動で使用します。専用領域を作りたい場合:

```bash
sudo mkdir -p /mnt/ramdisk && sudo mount -t tmpfs -o size=16G tmpfs /mnt/ramdisk
# GUIの「RAMディスクのパス」に /mnt/ramdisk を指定
```

## 💻 動作環境

* **OS**: Linux (Ubuntu推奨)
* **Python**: 3.10 以上
* **必須ソフトウェア**: `ffmpeg` / `ffprobe`（動画のエンコード/デコード用）
  * Linux: システムパッケージからインストールしてください（自動ダウンロードは行いません）。
* **ハードウェア**:
  * 推奨: Intel Arc, Radeon, GeForce（フルHD解像度の場合、VRAM12GB以上）
  * 最小: メモリ容量に余裕のあるマルチコアCPU

## 🛠 インストール方法

リポジトリには `requirements.txt` は含まれていません。以下の手順で必要なパッケージをインストールしてください。

1. **リポジトリのクローン**

   ```bash
   git clone https://github.com/toaru-ubuntu/bimvfi-interp-python.git
   cd bimvfi-interp-python
   ```

2. **Python仮想環境の作成と有効化**

   ```bash
   sudo apt install python3-venv
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **必要なパッケージのインストール**

   ```bash
   # XPU(Intel GPU)対応版のPyTorchをインストールする場合
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu

   # その他の必須ライブラリ
   pip install opencv-python pyyaml scenedetect tqdm av
   ```

   Linux で GUI が起動しない場合は tkinter が入っていないことがあります。

   ```bash
   sudo apt install python3-tk
   ```

   Radeon,GeForceの場合は以下のリンクを参照してください。
   https://pytorch.org/

4. **学習済み重みファイルの配置**<br>
   モデルの重みファイルはファイルサイズが大きいため、GitHubリポジトリには含まれていません。
   [BiM-VFIの公式](https://github.com/KAIST-VICLab/BiM-VFI)から重みファイル (bim_vfi.pth) をダウンロードし、以下の階層に配置してください。

   ```text
   bim_vfi/pretrained/bim_vfi.pth
   ```

5. **使い方**

   仮想環境を有効化した状態で、メインスクリプトを実行します。

   ```bash
   python ./bimvfi_interp_python.py
   ```

   初回は「設定の変更」から設定を一度保存してください（`config` ファイルが無いと処理を開始できません）。
   補間したい動画は `material/` フォルダに1本置きます。
   出力はプロジェクト直下に `{動画名}_x{倍率}.mkv` として書き出されます。
   重みファイルが未配置の場合は、処理の前半で対処方法付きのメッセージが表示されて終了します。

# 注意事項

Windows では [gyan.devのffmpegビルド](https://www.gyan.dev/ffmpeg/builds/) を自動ダウンロードして利用します。
**このビルドは商用利用できません。個人利用・学習用途専用です。**
商用利用を希望する場合は、公式サイト [ffmpeg.org](https://ffmpeg.org/download.html) などから入手してください。
Linux では自動ダウンロードは行わず、システムにインストールした `ffmpeg` / `ffprobe` を使います。

## 📄 ライセンス・謝辞 / License & Acknowledgements

本ソフトウェア（BimVFI-interp-python）は、以下の優れたプロジェクトを利用して構築されています。各プロジェクトの開発者に深く感謝いたしますとともに、ご利用の際は各ライセンスを遵守してください。

### 1. BiM-VFI (動画補間エンジン)
* **リポジトリ**: [KAIST-VICLab/BiM-VFI](https://github.com/KAIST-VICLab/BiM-VFI)
* **利用条件**: 本ツールおよび内部で使用されているBiM-VFIのソースコード・学習済みモデル（チェックポイント）は、**研究および教育目的でのみ**無償で使用できます。
* **商用利用について**: YouTubeの収益化動画、有料販売ツールへの組み込みなど、いかなる**商業利用も原則禁止**されています。商業目的で使用を希望する場合は、BiM-VFIの主任研究員から正式な許可を得る必要があります。

### 2. PySceneDetect (シーンチェンジ検出)
* **リポジトリ**: [breakthrough/PySceneDetect](https://github.com/breakthrough/pyscenedetect)
* **ライセンス**: BSD 3-Clause License
* **利用条件**: オープンソースであり、商用・非商用問わず自由に利用・改変が可能です。不自然なブレンドを防ぐためのカット検出処理として活用させていただいています。
