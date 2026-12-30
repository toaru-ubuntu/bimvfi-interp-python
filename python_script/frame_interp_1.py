import os
import shutil
import threading
import time
import json
import platform
import sys
from collections import deque

# 「このファイルがある場所」から計算して、bim_vfiフォルダの絶対的な住所（パス）を作る
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
bim_vfi_dir = os.path.join(project_root, 'bim_vfi')

# Pythonに「ここも探し物リストに追加して！」と頼む
sys.path.append(bim_vfi_dir)


# 【追加】VIP専用のBiM-VFIラッパーを読み込む
try:
    from vip_bimvfi import VIP_Interpolator
except ImportError as e:
    print(f"インポート中にエラーが発生しました: {e}")
    import traceback
    traceback.print_exc()

from python_script.backend_config import read_engine_config, read_device_config
from python_script.interrupt import raise_if_stopped
from python_script.parallel_interp import FrameTask, run_parallel_tasks
from python_script.weight_check import require_weight_file

def info(msg, queue=None):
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
        self._lock = threading.Lock()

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


def progress_bar(output_jpg, total_files, queue=None, lang="en", stop_event=None):
    if lang == "ja":
        info("重複フレームを削除した分を補間中・・・。", queue)
    elif lang == "en":
        info("Interpolating for removed duplicate frames...", queue)
    initial_files = len([f for f in os.listdir(output_jpg) if f.endswith('.jpg')])
    fps_tracker = SlidingFPS(window_sec=5.0)
    interval = 0.5
    fps = None
    current_files = initial_files
    while True:
        if stop_event is not None and stop_event.is_set():
            return
        current_files = len([f for f in os.listdir(output_jpg) if f.endswith('.jpg')])
        processed_files = current_files - initial_files
        fps = fps_tracker.update(processed_files)
        if fps is not None:
            info(f"[PROGRESS] {current_files}/{total_files} (avg: {fps:.2f} fps)", queue)
        else:
            info(f"[PROGRESS] {current_files}/{total_files}", queue)
        if current_files >= total_files:
            break
        time.sleep(interval)
    if lang == "ja":
        info("重複フレームを削除した分の補間が終わりました。", queue)
    elif lang == "en":
        info("Interpolation for removed duplicate frames finished.", queue)
    final_fps = fps_tracker.effective_avg()
    if final_fps is None:
        final_fps = fps
    if final_fps is not None:
        info(f"[PROGRESS] {current_files}/{total_files} (avg: {final_fps:.2f} fps)", queue)
        if lang == "ja":
            info(f"実効平均速度（プリコンパイル除く）: {final_fps:.2f} fps", queue)
        else:
            info(f"Effective average speed (excluding precompile): {final_fps:.2f} fps", queue)
    else:
        info(f"[PROGRESS] {current_files}/{total_files}", queue)

def interpolate_frames(
    config_path,
    jpg_folder,
    output_jpg,
    gap_file,
    scene_change_frame_file,
    file_count_path,
    queue=None,
    lang="en",
    stop_event=None
):
    os.makedirs(output_jpg, exist_ok=True)

    input_files = sorted([f for f in os.listdir(jpg_folder) if f.endswith('.jpg')])

    with open(gap_file, 'r', encoding='utf-8') as f:
        gap_values = [int(line.strip()) for line in f]

    with open(scene_change_frame_file, 'r', encoding='utf-8') as f:
        scene_change_frames = [f"{int(frame.strip()):08d}.jpg" for frame in f]

    with open(file_count_path, 'r', encoding='utf-8') as f:
        total_files = int(f.readline().strip())

    output_file_number = 1
    file_count = len(input_files)
    tasks = []

    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = json.load(f)
    if not isinstance(config_data, dict):
        config_data = {}
    device_specs = read_device_config(config_data)
    raw_gpu = config_data.get('gpu', 0)
    gpu_id = int(raw_gpu) if str(raw_gpu).strip().isdigit() else 0
    engine = read_engine_config(config_data)

    # 重み未配置なら、単一デバイスのモデル初期化・並列ワーカー起動の
    # 前に分岐して対処方法を伝える（ワーカ内の traceback を避ける）。
    require_weight_file(
        os.path.join(project_root, 'bim_vfi', 'pretrained', 'bim_vfi.pth'),
        lang=lang,
    )

    if lang == "ja":
        info("BiM-VFIエンジンを起動します...", queue)
    else:
        info("Starting the BiM-VFI engine...", queue)

    # 単一デバイスの既存経路では親プロセスでモデルを作る。複数デバイスでは
    # 親側でモデルを作らず、各ワーカープロセスが専用のモデルを初期化する。
    interpolator = None
    if len(device_specs) == 1:
        interpolator = VIP_Interpolator(
            cfg_path='bim_vfi/bim_vfi.yaml',
            weight_path='bim_vfi/pretrained/bim_vfi.pth',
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

    for i in range(file_count - 1):
        file1 = os.path.join(jpg_folder, input_files[i])
        file2 = os.path.join(jpg_folder, input_files[i + 1])
        gap = gap_values[i]
        scene_change_detected = input_files[i + 1] in scene_change_frames

        if os.path.isfile(file1):
            padded_number = f"{output_file_number:08d}"
            shutil.copy(file1, f"{output_jpg}/{padded_number}.jpg")
            output_file_number += 1

        if os.path.isfile(file1) and os.path.isfile(file2):
            if scene_change_detected:
                for _ in range(1, gap + 1):
                    padded_number = f"{output_file_number:08d}"
                    shutil.copy(file1, f"{output_jpg}/{padded_number}.jpg")
                    output_file_number += 1
            else:
                pair_outputs = []
                for b in range(1, gap + 1):
                    result = 1 / (gap + 1) * b
                    padded_number = f"{output_file_number:08d}"
                    pair_outputs.append((
                        result, os.path.join(output_jpg, padded_number + ".jpg")
                    ))
                    output_file_number += 1
                if pair_outputs:
                    # 同じペアの時刻を1タスクにまとめて、ワーカー内の
                    # 前フレームキャッシュを活用する。
                    tasks.append(FrameTask(
                        task_id=len(tasks), file1=file1, file2=file2,
                        outputs=tuple(pair_outputs),
                    ))

    file_last = os.path.join(jpg_folder, input_files[-1])
    last_file_exists = os.path.isfile(file_last)
    # file_count_path はフレーム間引き前の枚数なので、実際に生成する
    # 連番の枚数を別に計算する。単一デバイス経路でも進捗が止まらないようにする。
    planned_total = output_file_number - 1 + (1 if last_file_exists else 0)

    if len(device_specs) > 1:
        # 並列経路では最後の原フレームも先に配置し、進捗の分母を確定させる。
        if last_file_exists:
            padded_number = f"{output_file_number:08d}"
            shutil.copy(file_last, f"{output_jpg}/{padded_number}.jpg")
            output_file_number += 1

        base_count = planned_total - sum(task.output_count for task in tasks)
        fps_tracker = SlidingFPS(window_sec=5.0)

        def on_progress(completed, total):
            current = base_count + completed
            fps = fps_tracker.update(completed)
            if fps is not None:
                info(f"[PROGRESS] {current}/{planned_total} (avg: {fps:.2f} fps)", queue)
            else:
                info(f"[PROGRESS] {current}/{planned_total}", queue)

        run_parallel_tasks(
            tasks, device_specs, engine,
            cfg_path=os.path.join(project_root, 'bim_vfi', 'bim_vfi.yaml'),
            weight_path=os.path.join(project_root, 'bim_vfi', 'pretrained', 'bim_vfi.pth'),
            target_queue=queue, lang=lang, progress_callback=on_progress,
            stop_event=stop_event,
        )
        final_fps = fps_tracker.effective_avg()
        if final_fps is not None:
            info(f"[PROGRESS] {planned_total}/{planned_total} (avg: {final_fps:.2f} fps)", queue)
            if lang == "ja":
                info(f"実効平均速度（プリコンパイル除く）: {final_fps:.2f} fps", queue)
            else:
                info(f"Effective average speed (excluding precompile): {final_fps:.2f} fps", queue)
        else:
            info(f"[PROGRESS] {planned_total}/{planned_total}", queue)
        return

    # 単一デバイスの既存経路。タスクを1つずつ処理し、キャッシュを維持する。
    progress_stop = threading.Event()
    progress_thread = threading.Thread(
        target=progress_bar,
        args=(output_jpg, planned_total, queue, lang, progress_stop),
        daemon=True,
    )
    progress_thread.start()
    try:
        for task in tasks:
            for result, output_path in task.outputs:
                raise_if_stopped(stop_event)
                interpolator.interpolate_single_frame(
                    file1=task.file1,
                    file2=task.file2,
                    output_path=output_path,
                    timestep=result,
                )
    except Exception:
        progress_stop.set()
        progress_thread.join()
        raise

    # 最後のファイルをコピー
    file_last = os.path.join(jpg_folder, input_files[-1])
    if os.path.isfile(file_last):
        padded_number = f"{output_file_number:08d}"
        shutil.copy(file_last, f"{output_jpg}/{padded_number}.jpg")

    progress_thread.join()
