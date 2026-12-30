import glob
import json
import os
import shutil
import sys
import time
from collections import deque
from threading import Lock, Thread

import cv2

# --- このファイルがある場所から bim_vfi フォルダの絶対パスを作る ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
bim_vfi_dir = os.path.join(project_root, 'bim_vfi')

if bim_vfi_dir not in sys.path:
    sys.path.append(bim_vfi_dir)

try:
    from vip_bimvfi import VIP_Interpolator
except ImportError as e:
    print(f"BiM-VFIの読み込みに失敗しました: {e}")

from python_script.backend_config import read_engine_config, read_device_config
from python_script.interrupt import raise_if_stopped
from python_script.parallel_interp import FrameTask, run_parallel_tasks
from python_script.weight_check import require_weight_file


def info(msg, queue=None):
    """queue経由で進捗を通知する共通関数"""
    if queue is not None:
        queue.put(msg + "\n")
    else:
        print(msg)


class SlidingFPS:
    """直近 window_sec 秒間の移動平均FPSを計算する（プリコンパイル時間を除外）。"""

    def __init__(self, window_sec=5.0, min_elapsed=0.5):
        self.window_sec = window_sec
        self.min_elapsed = min_elapsed
        self.samples = deque()
        self._first_sample = None
        self._last_sample = None
        self._lock = Lock()

    def update(self, count, now=None):
        if count <= 0:
            return None
        if now is None:
            now = time.monotonic()
        with self._lock:
            if self._first_sample is None:
                self._first_sample = (now, count)
            if self.samples and count <= self.samples[-1][1]:
                return self._calc_locked()
            self.samples.append((now, count))
            self._last_sample = (now, count)
            while len(self.samples) > 2 and (now - self.samples[1][0]) >= self.window_sec:
                self.samples.popleft()
            return self._calc_locked()

    def _calc_locked(self):
        if len(self.samples) < 2:
            return None
        t0, c0 = self.samples[0]
        t1, c1 = self.samples[-1]
        dt = t1 - t0
        if dt < self.min_elapsed:
            return None
        return max(0.0, (c1 - c0) / dt)

    def effective_avg(self):
        """計測開始（最初の進捗）から最後までの実効平均FPSを返す。"""
        with self._lock:
            if self._first_sample is None or self._last_sample is None:
                return None
            t0, c0 = self._first_sample
            t1, c1 = self._last_sample
            dt = t1 - t0
            if dt < self.min_elapsed:
                return None
            return max(0.0, (c1 - c0) / dt)


def interpolate_final_frames(
    config_path,
    jpg_folder,
    output_jpg,
    final_jpg,
    queue=None,
    lang="en",
    stop_event=None
):
    # 設定ファイルから値を読み込む（JSON形式）
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        if not isinstance(config_data, dict):
            config_data = {}
        magnification = int(config_data.get("scale", "2"))
    except Exception:
        # 設定が読めない場合の従来のフォールバック。
        config_data = {}
        magnification = 2

    if magnification < 1:
        raise ValueError(f"scale は1以上の整数を指定してください: {magnification}")

    engine = read_engine_config(config_data)
    # デバイス指定のエラーは隠さず、不正な複数指定を単一GPUへ silently に
    # 切り替えないようにする。
    device_specs = read_device_config(config_data)

    raw_gpu = config_data.get("gpu", 0)
    gpu_id = int(raw_gpu) if str(raw_gpu).strip().isdigit() else 0

    if magnification == 1:
        if os.path.exists(jpg_folder):
            shutil.rmtree(jpg_folder)
        shutil.move(output_jpg, final_jpg)
        if lang == "ja":
            info("最終フレーム補間なし。", queue)
        elif lang == "en":
            info("No final frame interpolation.", queue)
        return

    # 補間を行う場合のみ、モデル初期化の前に重みの存在を確認する。
    require_weight_file(
        os.path.join(bim_vfi_dir, 'pretrained', 'bim_vfi.pth'), lang=lang
    )

    if lang == "ja":
        info("最終フレーム補完をしています・・・。", queue)
    elif lang == "en":
        info("Performing final frame interpolation...", queue)

    os.makedirs(final_jpg, exist_ok=True)
    if os.path.exists(jpg_folder):
        shutil.rmtree(jpg_folder)
    shutil.move(output_jpg, jpg_folder)

    # process_folder() と同じ画像一覧・ソート順を使う。
    img_paths = sorted(glob.glob(os.path.join(jpg_folder, '*.[pj][pn]*[g]')))
    file_count = len(img_paths)
    # process_folder() は先頭1枚＋各ペアの (ratio-1) 枚の補間＋現在の原フレーム
    # を出力するので、実際の出力枚数は 1 + (N-1)*ratio です。
    file_count2 = 1 + max(0, file_count - 1) * magnification if file_count else 0

    counter_thread = None
    stop_thread = None
    shared_data = {"fps": None}
    fps_tracker = SlidingFPS(window_sec=5.0)

    try:
        if len(device_specs) > 1:
            if file_count < 2:
                info("エラー: 補間には最低2枚の画像が必要です。", queue)
                return

            # 先頭の原フレームは process_folder() と同じく cv2 で読み直して保存する。
            first_image = cv2.imread(img_paths[0])
            if first_image is None:
                raise ValueError(f"画像を読み込めません: {img_paths[0]}")
            cv2.imwrite(os.path.join(final_jpg, "00000001.jpg"), first_image)

            out_idx = 2
            tasks = []
            for i in range(1, file_count):
                pair_outputs = []
                for r in range(1, magnification):
                    output_path = os.path.join(final_jpg, f"{out_idx:08d}.jpg")
                    pair_outputs.append((r / magnification, output_path))
                    out_idx += 1
                final_output = os.path.join(final_jpg, f"{out_idx:08d}.jpg")
                out_idx += 1
                tasks.append(FrameTask(
                    task_id=i - 1,
                    file1=img_paths[i - 1],
                    file2=img_paths[i],
                    outputs=tuple(pair_outputs),
                    final_output=final_output,
                ))

            def on_progress(completed, total):
                current = 1 + completed  # 先頭の原フレーム
                fps = fps_tracker.update(completed)
                if fps is not None:
                    shared_data["fps"] = fps
                    info(f"[PROGRESS] {current}/{file_count2} (avg: {fps:.2f} fps)", queue)
                else:
                    info(f"[PROGRESS] {current}/{file_count2}", queue)

            run_parallel_tasks(
                tasks, device_specs, engine,
                cfg_path=os.path.join(bim_vfi_dir, 'bim_vfi.yaml'),
                weight_path=os.path.join(bim_vfi_dir, 'pretrained', 'bim_vfi.pth'),
                target_queue=queue, lang=lang, progress_callback=on_progress,
                stop_event=stop_event,
            )
            info(f"[PROGRESS] {file_count2}/{file_count2}", queue)
        else:
            # 進捗計算用のファイル数。単一デバイスの既存経路ではファイル監視を維持する。
            interval = 0.5
            stop_thread = {"flag": False}

            def count_files():
                while not stop_thread["flag"]:
                    current_frame = len(os.listdir(final_jpg))
                    fps = fps_tracker.update(max(0, current_frame - 1))
                    if fps is not None:
                        shared_data["fps"] = fps
                        info(f"[PROGRESS] {current_frame}/{file_count2} "
                             f"(avg: {fps:.2f} fps)", queue)
                    else:
                        info(f"[PROGRESS] {current_frame}/{file_count2}", queue)
                    time.sleep(interval)

            counter_thread = Thread(target=count_files, daemon=True)
            counter_thread.start()

            info("BiM-VFIエンジンで最終補間を開始します...", queue)
            interpolator = VIP_Interpolator(
                cfg_path=os.path.join(bim_vfi_dir, 'bim_vfi.yaml'),
                weight_path=os.path.join(bim_vfi_dir, 'pretrained', 'bim_vfi.pth'),
                gpu_id=gpu_id,
                device=device_specs[0],
                backend=engine["backend"],
                arc_compile=engine["arc_compile"],
                arc_lowp=engine["arc_lowp"],
                precompile=engine["precompile"],
                precompile_auto=engine["precompile_auto"],
                precompile_dir=engine["precompile_dir"],
                log=lambda msg: info(msg, queue),
                stop_event=stop_event,
            )
            interpolator.process_folder(
                input_dir=jpg_folder,
                output_dir=final_jpg,
                ratio=magnification,
            )
    except Exception as e:
        if stop_event is not None and stop_event.is_set():
            raise  # STOP はエラーではないので、エラー表示をしない
        if lang == "ja":
            info(f"[ERROR] BiM-VFIエラー: {e}", queue)
        elif lang == "en":
            info(f"[ERROR] BiM-VFI error: {e}", queue)
        raise
    finally:
        if stop_thread is not None:
            stop_thread["flag"] = True
        if counter_thread is not None:
            counter_thread.join()
        if os.path.exists(jpg_folder):
            shutil.rmtree(jpg_folder)

    final_count = len([entry.name for entry in os.scandir(final_jpg) if entry.is_file()])
    fps = fps_tracker.effective_avg()
    if fps is None:
        fps = shared_data["fps"]
    if lang == "ja":
        info("最終フレーム補間が完了しました。", queue)
        if fps is not None:
            info(f"実効平均速度（プリコンパイル除く）: {fps:.2f} fps", queue)
    elif lang == "en":
        info("Final frame interpolation completed.", queue)
        if fps is not None:
            info(f"Effective average speed (excluding precompile): {fps:.2f} fps", queue)
    if fps is not None:
        info(f"[PROGRESS] {final_count}/{file_count2} (avg: {fps:.2f} fps)", queue)
    else:
        info(f"[PROGRESS] {final_count}/{file_count2}", queue)
