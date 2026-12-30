# BimVFI-interp-python (BIP)

BiM-VFIエンジンを活用し、GUIで簡単に操作できる動画フレーム補間ツールです。
重複フレームの削除やシーンチェンジの検出機能を備え、自然で滑らかな補間動画を生成します。

## ✨ 主な機能

* **使いやすいGUI**:<br> 
 直感的なインターフェースで、コマンドラインの知識がなくても操作可能。
* **スマートなデバイス自動判定**: 
  * Intel GPU (`torch.xpu` / Battlemage等) にネイティブ対応。
  * CUDA (NVIDIA) や ROCm (AMD) 環境も自動で認識して動作します。
  * GUIから「強制CPU動作 (GPU番号: 1)」への切り替えも可能。
* **高精度な補間ロジック**: 
  * PySceneDetectによるシーンチェンジ（カット変わり）の検出。不自然なブレンドを防ぎます。
  * 重複フレームを自動検出し、無駄な処理を省きつつ必要な箇所だけを的確に補間。
* **SSDに優しい一時処理**: 
 中間JPEG（何千枚にもなるフレーム画像）は既定で **メモリディスク (tmpfs)** 上で処理します。<br>
  SSDへの書き込みがほぼ消え、速度も上がります。メモリが足りない人向けに
  GUIから従来どおりディスク (`./temp`) を使うこともできます（下記の「🧠 一時ファイルはメモリ上で処理」参照）。
* **マルチスレッド対応**:<br> 
CPU動作時でも、PyTorchのマルチスレッドを活かして効率的に計算を行います。
* **Intel Arc 専用高速化**:<br>
 「処理バックエンド」で *pytorch標準処理* と *Intel Arc専用処理* をGUIから切り替えられます。<br>
 Intel Arc専用処理では、cost volume（相関体積）を専用Tritonカーネルで融合し、
 `torch.compile`・bf16重み・channels_last(NHWC)を適用します。<br>
 詳細と実測値は [docs/arc_acceleration.md](docs/arc_acceleration.md) を参照してください。
* **⚡ 推論モデルのプリコンパイル**:<br>
 既定では、モデルを**一度だけ**コンパイルして `cache/precompiled/*.pt2` に保存し、
 次回からはそのファイルを読み込むだけで処理が始まります（約1秒、コンパイル無し）。<br>
 1920x1080 の実測で「処理開始までの待ち時間 約460秒 → 約9秒」です。<br>
 詳細は [docs/precompiled_model.md](docs/precompiled_model.md) を参照してください。

## 🔀 複数GPUで並列補間

GUIの「設定の変更」→「実行デバイス」で、次の3つから選べます。

* **自動で選ぶ（GPU優先）**: 従来どおり自動でGPUを選択します。
* **検出されたデバイスから選ぶ**: 検出されたXPU / CUDAをチェックボックスで単数・複数選択します。
  「再検出」で最新のデバイス構成に更新できます。内蔵GPUや未検出の保存値も表示します。
* **CPUのみ**: CPUで実行します。

個別選択を保存すると、選択したデバイス仕様のリストが `gpus` に保存されます。

```json
{
  "gpu": "0",
  "gpus": ["xpu:0", "xpu:1"]
}
```

従来の文字列形式も読み込めます。無変更で保存する場合は、元の `gpu` / `gpus` の値と型を維持します。

* `gpu: "0"` は従来どおり自動GPU、`gpu: "1"` は従来どおりCPUです。
  新形式の `gpus: "1"` は旧設定と違い **GPU番号1** を意味します。CPUは `"cpu"` と指定してください。
  `gpu: "0,1"` も複数GPU指定として使えます。
* 複数台を指定すると、各GPUに専用のワーカープロセスとモデルインスタンスを1つずつ
  起動してフレームペアを分担します。出力ファイルの連番と原フレームの並びは従来どおりです。
* `xpu:N` / `cuda:N` を指定した場合は、その番号が使えないときに別GPUへ黙って切り替えません。
  複数台の `auto` 指定、同じデバイスの重複指定、不正な番号は設定エラーになります。
* 異種GPUを同時に選択した場合 `.pt2` のプリコンパイルが作り直され、競合する可能性があります。
* 自動 `.pt2` 生成はプロセス間のロックで直列化し、待機後に生成済みファイルを再利用します。
  モデル初期化と、インライン compile の初回グラフ生成（形状・時刻ごと）を共有ロックで直列化し、Inductor/SYCLキャッシュの競合を防ぎます。通常の推論は並列のままです。

## 🧠 一時ファイルはメモリ上で処理（SSD保護）

このアプリは補間中に **数千枚の中間JPEG** を作ります。従来はアプリフォルダの
`temp/`（＝SSD/HDD）に書いていたため、動画1本で数GB〜十数GBを無駄に書き込んでいました。

既定では **メモリディスク (tmpfs / RAMディスク)** 上の
`/dev/shm/bimvfi_temp`（Linux）や RAMディスクドライブ（Windows）で処理します。
最終出力の動画だけがディスクに書き出されます。

### 設定（GUI「設定の変更」→「一時フォルダの場所」）

| 項目 | configキー | 意味 |
|---|---|---|
| メインメモリ (RAM) ※既定 | `"temp_storage": "ram"` | 中間画像をメモリ上で処理。SSDの書換をほぼゼロに |
| SSD / HDD | `"temp_storage": "disk"` | 従来どおり `./temp` を使う（メモリに余裕がないPC向け） |
| RAMディスクのパス（任意） | `"ram_temp_path": "/mnt/ramdisk"` | 空欄なら自動検出。手動で場所を決めたいとき用 |

* **自動降格**: メモリディスクが見つからない、または必要容量（解像度・フレーム数・補間倍率から見積もった
  約 `2×倍率×フレーム数` 枚分）が空きに収まらない場合は、**自動でディスク使用に切り替わります**。
  切り替わった場合はログに `[WARN]` が出ます。
* **メモリ使用量の目安** (ログにも実際の見積もりが表示されます):
  * HD (1280x720)・30fps・5分・2倍補間 → 約 7〜8GB
  * フルHD (1920x1080)・60fps・5分・2倍補間 → 約 30GB

  足りない場合は「SSD / HDD」を選ぶか、メモリを増やす / tmpfs を大きくしてください。
* **解放タイミング**: 処理完了時（`tempフォルダを残す` を外したとき）、処理中断時、
  そして **アプリ終了時** に解放されます。「tempフォルダを残す」を有効にすると
  完了直後は残りますが、アプリを閉じればメモリは返ります。

### Windows で使うには

Windows には tmpfs が無いため、RAMディスクを作るツールが必要です。

```powershell
# 例: ImDisk を使って 12GB のRAMディスクを R: に作る（管理者権限）
imdisk -a -t vm -s 12G -p "/fs:ntfs /q /y" R:
```

作成後は自動検出されます（`GetDriveType == DRIVE_RAMDISK`）。手動で指定したい場合は
「RAMディスクのパス」に `R:/` のように入力してください。
RAMディスクが無い環境では、自動的にディスク使用へ切り替わります（動作は従来どおり）。

### Linux で使うには

`/dev/shm`（既定でメモリサイズの半分）を自動で使用します。専用領域を作りたい場合:

```bash
sudo mkdir -p /mnt/ramdisk && sudo mount -t tmpfs -o size=16G tmpfs /mnt/ramdisk
# GUIの「RAMディスクのパス」に /mnt/ramdisk を指定
```

## ⚡ 推論モデルのプリコンパイル（起動時の待ち時間を減らす）

`torch.compile` は起動のたびに計算グラフを作り直すため、処理が始まるまで待ちます。
実測（Arc B580・1920x1080）では、実処理の前に **約7分40秒** のコンパイル待ちが発生していました。

GUI「設定の変更」→「プリコンパイル」で次を選べます。

| 項目 | configキー | 意味 |
|---|---|---|
| プリコンパイル済みファイルを使う（既定・推奨） | `"precompile": "file"` | 一度だけコンパイルして `cache/precompiled/*.pt2` に保存。次回からは読み込みだけ（約0.1〜0.5秒） |
| 該当ファイルが無ければ最初のフレームで作る | `"precompile_auto": 1` | 1回目はコンパイルがかかりますが、以降は高速 |
| キャッシュだけ残す | `"precompile": "cache"` | Inductor/Tritonのキャッシュを `./cache`（ディスク）に保存。挙動は従来と同じ |
| しない | `"precompile": "off"` | 従来どおり毎回その場でコンパイル |

よく使う解像度を先に作っておくこともできます。

```bash
python tools/precompile_model.py --list                # 今あるファイルの一覧
python tools/precompile_model.py --presets 1080p 720p  # 解像度用にまとめて作成
python tools/precompile_model.py --video material/2_test_video.mkv
python tools/precompile_model.py --size 1920x1080 --check   # 読み込み確認と実測
```

ファイルには解像度・精度・重み・コードの指紋が記録されており、設定や重みが変わると
自動で別ファイルになり、古いものは使われません（ログに理由が出ます）。
生成や読み込みに失敗しても、従来の `torch.compile` 経路に自動で戻るだけで処理は止まりません。

実測値・仕組み・制限は [docs/precompiled_model.md](docs/precompiled_model.md) にまとめています。

## 💻 動作環境

* **OS**: Linux (Ubuntu推奨)
* **Python**: 3.10 以上
* **必須ソフトウェア**: `ffmpeg` (動画のエンコード/デコード用)
* **ハードウェア**: 
  * 推奨: Intel Arc, Radeon, GeForce（フルHD解像度の場合、VRAM12GB以上）
  * 最小: メモリ容量に余裕のあるマルチコアCPU (Ryzen等で動作確認済み)

## 🛠 インストール方法

1. **リポジトリのクローン**
   ```bash
   git clone https://github.com/toaru-ubuntu/bimvfi-interp-python.git
   cd bimvfi-interp-python
   
2. **Python仮想環境の作成と有効化**
    ```bash
    sudo apt install python3-venv
    python3 -m venv venv
    source venv/bin/activate
    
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
    
Radeon,GeForceの場合は以下のリンクを参照
https://pytorch.org/
     
4. **学習済み重みファイルの配置**<br>
モデルの重みファイルはファイルサイズが大きいため、GitHubリポジトリには含まれていません。[BiM-VFIの公式](https://github.com/KAIST-VICLab/BiM-VFI)から重みファイル (bim_vfi.pth) をダウンロードし、以下の階層に配置してください。
    
    ```Plaintext
    bim_vfi/pretrained/bim_vfi.pth
    
5. **使い方**<br> 
仮想環境を有効化した状態で、メインスクリプトを実行します。
    ```bash
    python ./bimvfi_interp_python.py

### Intel Arc 向けの検証用スクリプト

学習済み重みが無くても、最適化の効き目を確認できます。

```bash
# cost volume 単体の比較 (pytorch標準 / Intel Arc専用)
python tools/bench_costvol.py --device xpu --size 272x480 --channels 128

# モデル全体の比較 (ランダム重み)
python tools/bench_model.py --presets pytorch arc_costvol arc

# 推論モデルを前もって .pt2 にコンパイルしておく / 一覧 / 検証
python tools/precompile_model.py --presets 1080p 720p
python tools/precompile_model.py --list

# アプリと同じ起動経路で「起動＋初回フレーム」の時間を測る
python testbed/probe_engine.py --mode off    # 従来
python testbed/probe_engine.py --mode file   # プリコンパイル済みファイルを使う
```

GUIの「設定の変更」→「処理バックエンド」でも切り替えられます。

## 📦 別マシンへ持ち運ぶ

実行に必要なファイルの一覧と、移行先での環境再構築手順は
[docs/porting.md](docs/porting.md) にまとめています。アーカイブは次で生成できます。

```bash
bash tools/make_portable.sh              # 入力動画・出力動画を除く (約 73 MB)
WITH_MATERIAL=1 bash tools/make_portable.sh   # 入力動画も含める
```

`.venv/` (約7.4 GB) は含めず、`requirements-xpu.txt` / `requirements-app.txt`
で移行先に再構築します。

# 注意事項

このスクリプトは [gyan.devのffmpegビルド](https://www.gyan.dev/ffmpeg/builds/) を自動ダウンロードして利用します。  
**このビルドは商用利用できません。個人利用・学習用途専用です。**
商用利用を希望する場合は、公式サイト [ffmpeg.org](https://ffmpeg.org/download.html) などから入手してください。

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
