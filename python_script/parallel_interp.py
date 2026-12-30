"""マルチGPU用のフレーム補間ワーカー.

各GPUに永続的なプロセスを1つ割り当て、同じプロセス内でモデルと画像キャッシュを
再利用します。親プロセスの GUI 用 ``queue.Queue`` を子プロセスへ引き渡さず、
子プロセス用に ``multiprocessing.Queue`` だけを使うため、spawn 起動
（Windowsを含む）でも動作します。
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from dataclasses import dataclass

from python_script.backend_config import read_engine_config
from python_script.interrupt import StopRequested, raise_if_stopped
from python_script.weight_check import require_weight_file


@dataclass(frozen=True)
class FrameTask:
    """1組のフレームペアと、そのペアから作る出力の一覧。"""

    task_id: int
    file1: str
    file2: str
    # (timestep, output_path) のタプル。同じペアの時刻をまとめる。
    outputs: tuple[tuple[float, str], ...]
    # 2段階目の処理で、補間画像の後に保存する file2 の出力パス。
    final_output: str | None = None

    @property
    def output_count(self) -> int:
        return len(self.outputs) + (1 if self.final_output is not None else 0)


def split_tasks(tasks, worker_count):
    """タスクを連続した塊に分ける。

    連続したペアを同じワーカーへ渡すことで、``VIP_Interpolator`` の前フレーム
    キャッシュを有効にします。先頭のワーカーほどわずかに多く割り当てます。
    """
    tasks = list(tasks)
    if worker_count < 1:
        raise ValueError("worker_count は1以上である必要があります")
    if not tasks:
        return [[] for _ in range(worker_count)]
    base, remainder = divmod(len(tasks), worker_count)
    chunks = []
    start = 0
    for index in range(worker_count):
        size = base + (1 if index < remainder else 0)
        chunks.append(tasks[start:start + size])
        start += size
    return chunks


def _info(message, target_queue=None):
    text = str(message).rstrip("\n")
    if target_queue is not None:
        target_queue.put(text + "\n")
    else:
        print(text, flush=True)


def _worker_main(worker_id, device, engine, cfg_path, weight_path,
                 task_queue, result_queue, init_lock, stop_event=None):
    """子プロセス本体。モデルはこのプロセス内で一度だけ作る。

    ``init_lock`` はモデル import/初期化を直列化する。実エンジンは
    ``compile_lock`` 経由で初回のコンパイル済みグラフ生成も同じロックで
    直列化し、Inductor/SYCL の共有キャッシュへの同時 access を避ける。
    通常の eager / AOTI 推論はロックせずにGPU並列処理する。
    """
    def log(message):
        result_queue.put(("log", worker_id, str(message)))

    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        bim_vfi_dir = os.path.join(root, "bim_vfi")
        for path in (root, bim_vfi_dir):
            if path not in sys.path:
                sys.path.insert(0, path)

        # 子プロセスで初めてエンジンを import し、モデルを初期化する。
        # torch.compile の smoke test まで含めて直列化する。
        with init_lock:
            from vip_bimvfi import VIP_Interpolator

            interpolator = VIP_Interpolator(
                cfg_path=cfg_path,
                weight_path=weight_path,
                gpu_id=0,
                device=device,
                backend=engine["backend"],
                arc_compile=engine["arc_compile"],
                arc_lowp=engine["arc_lowp"],
                precompile=engine["precompile"],
                precompile_auto=engine["precompile_auto"],
                precompile_dir=engine["precompile_dir"],
                log=log,
                stop_event=stop_event,
            )
        # 実エンジンが compile_lock を公開している場合だけ共有する。
        # 同属性を持たない軽量な代替エンジンにも、追加のロックを要求しない。
        if hasattr(interpolator, "compile_lock"):
            interpolator.compile_lock = init_lock
        log(f"worker {worker_id} ready on {interpolator.device}")

        def run_task(task):
            interpolator.interpolate_frame_pair(
                task.file1,
                task.file2,
                [item[0] for item in task.outputs],
                [item[1] for item in task.outputs],
                final_output_path=task.final_output,
            )

        while True:
            task = task_queue.get()
            if task is None:
                break
            if stop_event is not None and stop_event.is_set():
                break
            run_task(task)
            result_queue.put((
                "task_done", worker_id, task.task_id, task.output_count,
            ))
        result_queue.put(("worker_done", worker_id))
    except Exception:
        # 停止要求中ならエラーではなく停止として親へ知らせる。
        if stop_event is not None and stop_event.is_set():
            result_queue.put(("stopped", worker_id))
            return
        # traceback を親へ送り、親側で全ワーカーを確実に終了させる。
        result_queue.put(("error", worker_id, traceback.format_exc()))


def _drain_logs(result_queue, target_queue):
    """終了時に残ったログを親の進捗キューへ移す。"""
    while True:
        try:
            message = result_queue.get_nowait()
        except queue.Empty:
            return
        if message and message[0] == "log":
            _info(f"[worker {message[1]}] {message[2]}", target_queue)


def run_parallel_tasks(tasks, devices, engine, cfg_path, weight_path,
                       target_queue=None, lang="en", progress_callback=None,
                       start_method="spawn", stop_event=None):
    """GPUごとのワーカーで ``FrameTask`` を並列実行する。

    ``progress_callback(completed, total)`` は親プロセスでのみ呼ばれ、
    出力画像数（補間画像＋file2 の保存分）を表します。いずれかのワーカーが
    失敗した場合は、他のワーカーも終了させて例外を送出します。
    """
    tasks = list(tasks)
    devices = list(devices)
    if not tasks:
        return
    if not devices:
        raise ValueError("少なくとも1つのデバイスを指定してください")
    raise_if_stopped(stop_event)
    engine = read_engine_config(engine)

    # ワーカーを spawn する前に親プロセスで確認し、重み未配置を
    # 子プロセスの FileNotFoundError トレースバックではなく、
    # 対処方法付きの例外として返します。
    require_weight_file(weight_path, lang=lang)

    chunks = split_tasks(tasks, len(devices))
    assignments = [
        (device, chunk) for device, chunk in zip(devices, chunks) if chunk
    ]
    if not assignments:
        return

    ctx = mp.get_context(start_method)
    result_queue = ctx.Queue()
    init_lock = ctx.Lock()
    # 親の stop_event をワーカーへ共有するための multiprocessing Event。
    # 親が停止を検知したら set し、ワーカーは次のタスクから処理を止める。
    shared_stop = ctx.Event()
    workers = []
    task_queues = []
    failed = False
    started = time.monotonic()
    total = sum(task.output_count for task in tasks)
    completed = 0

    try:
        for worker_id, (device, chunk) in enumerate(assignments):
            task_queue = ctx.Queue()
            task_queues.append(task_queue)
            process = ctx.Process(
                target=_worker_main,
                args=(
                    worker_id, device, dict(engine),
                    os.path.abspath(cfg_path), os.path.abspath(weight_path),
                    task_queue, result_queue, init_lock, shared_stop,
                ),
                name=f"bimvfi-worker-{worker_id}",
                daemon=True,
            )
            process.start()
            workers.append({"id": worker_id, "process": process, "device": device})
            for task in chunk:
                task_queue.put(task)
            task_queue.put(None)
            _info(
                f"[GPU worker {worker_id}] device={device}, tasks={len(chunk)}",
                target_queue,
            )

        finished = set()
        dead_since = {}
        while len(finished) < len(workers):
            if stop_event is not None and stop_event.is_set():
                # 停止要求: ワーカーへ知らせて全プロセスを終了させる。
                shared_stop.set()
                raise StopRequested("並列補間を停止しました")
            try:
                message = result_queue.get(timeout=0.25)
            except queue.Empty:
                # 異常終了を検知するが、正常終了メッセージがキューに届くまでの
                # わずかな時間は待つ。
                now = time.monotonic()
                for worker in workers:
                    worker_id = worker["id"]
                    process = worker["process"]
                    if process.exitcode is not None and worker_id not in finished:
                        dead_since.setdefault(worker_id, now)
                        if now - dead_since[worker_id] > 1.0:
                            raise RuntimeError(
                                f"GPU worker {worker_id} ({worker['device']}) が "
                                f"終了しました (exitcode={process.exitcode})"
                            )
                    else:
                        dead_since.pop(worker_id, None)
                continue

            kind = message[0]
            if kind == "log":
                _info(f"[worker {message[1]}] {message[2]}", target_queue)
            elif kind == "task_done":
                completed += int(message[3])
                if progress_callback is not None:
                    progress_callback(completed, total)
            elif kind == "stopped":
                shared_stop.set()
                raise StopRequested("並列補間を停止しました")
            elif kind == "worker_done":
                finished.add(int(message[1]))
            elif kind == "error":
                raise RuntimeError(
                    f"GPU worker {message[1]} failed:\n{message[2]}"
                )
            else:
                _info(f"[worker] unknown message: {message}", target_queue)

        if completed != total:
            raise RuntimeError(
                f"GPU worker の結果が不一致です (完了 {completed}/{total})"
            )

        for worker in workers:
            worker["process"].join(timeout=10)
            if worker["process"].is_alive():
                raise RuntimeError(f"GPU worker {worker['id']} が終了しません")
            if worker["process"].exitcode not in (0, None):
                raise RuntimeError(
                    f"GPU worker {worker['id']} failed (exitcode={worker['process'].exitcode})"
                )
        _drain_logs(result_queue, target_queue)
    except Exception:
        failed = True
        raise
    finally:
        if failed:
            for worker in workers:
                if worker["process"].is_alive():
                    worker["process"].terminate()
        for worker in workers:
            worker["process"].join(timeout=5)
        _drain_logs(result_queue, target_queue)
        for task_queue in task_queues:
            try:
                task_queue.close()
            except Exception:
                pass
        try:
            result_queue.close()
        except Exception:
            pass

    _info(f"parallel interpolation finished in {time.monotonic() - started:.1f}s",
          target_queue)
