import os
import shutil
import subprocess
from multiprocessing import Pool
import time

from python_script.interrupt import raise_if_stopped

def info(msg, queue=None):
    """キューがあればqueue.put、なければprintする共通メッセージ関数"""
    if queue is not None:
        queue.put(msg + "\n")
    else:
        print(msg)

def convert_image(args):
    """1枚だけ yuvj420p に変換して、その場で差し替える。

    従来は final_jpg → output_jpg と別フォルダへ書き出していたため、
    中間画像が 2 倍 (ピークで 4 倍) 必要でした。
    同じフォルダ内に一時ファイルを作り、成功した時だけ差し替えることで、
    必要な容量 (とSSDへの書き込み) を半分にし、失敗時は元ファイルが残るようにしています。
    """
    ffmpeg_path, folder, filename, lang = args
    input_path = os.path.join(folder, filename)
    tmp_path = os.path.join(folder, "tmp_" + filename)
    cmd = [
        ffmpeg_path, "-nostdin",
        "-i", input_path,
        "-pix_fmt", "yuvj420p",
        "-q:v", "5",
        tmp_path
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        os.replace(tmp_path, input_path)
        return True
    except Exception as e:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        if lang == "ja":
            info(f"[ERROR] 変換失敗: {filename} - {e}")
        elif lang == "en":
            info(f"[ERROR] Conversion failed: {filename} - {e}")
        return False

def convert_to_yuvj420p(
    ffmpeg_path,
    final_jpg,
    output_jpg=None,
    queue=None,
    lang="en",
    stop_event=None
):
    # 古い方式で残っていたコピー先は捨てる (容量の無駄になるため)
    if output_jpg and os.path.isdir(output_jpg):
        shutil.rmtree(output_jpg)

    # ファイル一覧
    jpg_files = sorted([
        f for f in os.listdir(final_jpg)
        if f.lower().endswith(".jpg") and not f.startswith("tmp_")
    ])
    total_files = len(jpg_files)

    if lang == "ja":
        info("yuvj420p形式に変換しています・・・。", queue)
    elif lang == "en":
        info("Converting to yuvj420p format...", queue)

    tasks = [
        (ffmpeg_path, final_jpg, filename, lang)
        for filename in jpg_files
    ]

    start_time = time.time()
    last_report = 0.0
    completed = 0
    failed = 0

    with Pool() as pool:
        for ok in pool.imap_unordered(convert_image, tasks, chunksize=16):
            raise_if_stopped(stop_event)  # Pool の __exit__ が terminate する
            completed += 1
            if not ok:
                failed += 1
            now = time.time()
            if now - last_report >= 0.5 or completed == total_files:
                elapsed = now - start_time
                fps = completed / elapsed if elapsed > 0 else 0
                info(f"[PROGRESS] {completed}/{total_files} (avg: {fps:.2f} fps)", queue)
                last_report = now

    if lang == "ja":
        info("yuvj420p形式に変換が完了しました。", queue)
    elif lang == "en":
        info("Conversion to yuvj420p format completed.", queue)
    if failed:
        if lang == "ja":
            info(f"[WARN] {failed}枚の変換に失敗しました。", queue)
        else:
            info(f"[WARN] {failed} frame(s) failed to convert.", queue)
