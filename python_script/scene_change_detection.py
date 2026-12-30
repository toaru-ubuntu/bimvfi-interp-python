import os
import time
import json
import subprocess
from fractions import Fraction

from scenedetect import SceneManager, open_video, AdaptiveDetector


def info(msg, queue=None):
    """キューがあればqueue.put、なければprintする共通メッセージ関数"""
    if queue is not None:
        queue.put(msg + "\n")
    else:
        print(msg)


# ----------------------------------------------------------------------
# フレームレート取得の互換性対策
#
# PyAV 19 系では stream.average_rate / guessed_rate が返す AVRational が
# fractions.Fraction のサブクラスではなく、PySceneDetect 0.7.1 の
# framerate_to_fraction() 内で int(fps) が呼ばれて TypeError になる。
#   TypeError: int() argument ... not 'av.rational.AVRational'
# そこでフレームレートをこちらで割り出して open_video(frame_rate=...) に
# 明示的に渡す (PySceneDetect 側は Fraction を渡されると変換をスキップする)。
# ----------------------------------------------------------------------
def _to_fraction(value):
    """AVRational / float / '30000/1001' 等を Fraction に変換する。"""
    if value is None:
        return None
    if isinstance(value, Fraction):
        return value if value > 0 else None
    num = getattr(value, "num", None) or getattr(value, "numerator", None)
    den = getattr(value, "den", None) or getattr(value, "denominator", None)
    try:
        if num and den:
            rate = Fraction(int(num), int(den))
            return rate if rate > 0 else None
    except Exception:
        pass
    try:
        text = str(value).strip()
        if "/" in text:
            n, _, d = text.partition("/")
            rate = Fraction(int(n.strip()), int(d.strip() or 1))
        else:
            rate = Fraction(float(text)).limit_denominator(100000)
        return rate if rate > 0 else None
    except Exception:
        return None


def _frame_rate_from_av(video_path):
    try:
        import av
    except Exception:
        return None
    try:
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            for attr in ("guessed_rate", "average_rate", "base_rate"):
                rate = _to_fraction(getattr(stream, attr, None))
                if rate is not None:
                    return rate
            ctx_rate = getattr(getattr(stream, "codec_context", None), "framerate", None)
            return _to_fraction(ctx_rate)
    except Exception:
        return None


def _frame_rate_from_ffprobe(video_path, ffprobe_path=None):
    candidates = []
    if ffprobe_path:
        candidates.append(ffprobe_path)
    candidates += ["ffprobe", os.path.join("ffmpeg_bin", "ffprobe.exe")]
    for exe in candidates:
        try:
            result = subprocess.run(
                [exe, "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=avg_frame_rate,r_frame_rate",
                 "-of", "default=noprint_wrappers=1:nokey=1", video_path],
                capture_output=True, text=True, timeout=60)
            for line in result.stdout.strip().splitlines():
                rate = _to_fraction(line)
                if rate is not None:
                    return rate
        except Exception:
            continue
    return None


def _frame_rate_from_temp(temp_dir):
    """convert_to_image.py が書き出した temp/frate.txt を拾う。"""
    try:
        path = os.path.join(temp_dir, "frate.txt")
        with open(path, "r", encoding="utf-8") as f:
            return _to_fraction(f.readline().strip())
    except Exception:
        return None


def open_video_compat(video_path, temp_dir=None, ffprobe_path=None, queue=None):
    """PyAV のバージョンに左右されず動画を開く (バックエンドも自動降格)。"""
    rates = []
    for getter in (lambda: _frame_rate_from_av(video_path),
                   lambda: _frame_rate_from_ffprobe(video_path, ffprobe_path),
                   lambda: _frame_rate_from_temp(temp_dir) if temp_dir else None):
        try:
            rate = getter()
        except Exception:
            rate = None
        if rate is not None and rate not in rates:
            rates.append(rate)

    errors = []
    for backend in ("pyav", "opencv"):
        for rate in (rates + [None]):
            try:
                video = open_video(video_path, backend=backend, frame_rate=rate)
                if queue is not None and rate is not None:
                    info(f"フレームレート {float(rate):.3f} fps で動画を開きました "
                         f"(backend={backend})", queue)
                return video
            except Exception as exc:
                errors.append(f"backend={backend}, frame_rate={rate}: "
                              f"{type(exc).__name__}: {exc}")
    raise RuntimeError("動画を開けません: " + " | ".join(errors))


def value_definitions(config_path, psnr_file_path, file_count_file, scene_change_frame_file,
                      queue=None, lang="en", ffprobe_path=None, stop_event=None):
    if lang == "ja":
        info("PySceneDetectでシーンチェンジを検出しています・・・。", queue)
    elif lang == "en":
        info("Detecting scene changes with PySceneDetect...", queue)

    # 1. 設定ファイルからしきい値を読み込む
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        # ※注意: GUIのデフォルト値(19)がそのまま渡ってくると高すぎるため、
        # 万が一に備えてデフォルトは3.0にしています
        scene_change_threshold = float(config_data.get("scene_thresh", "3.0"))
    except Exception:
        scene_change_threshold = 3.0

    # 2. 動画ファイルのパスを特定する
    # filename.txt は psnr_file_path (tempフォルダ) と同じ階層にあることを利用します
    temp_dir = os.path.dirname(psnr_file_path)
    filename_txt_path = os.path.join(temp_dir, "filename.txt")

    if os.path.exists(filename_txt_path):
        with open(filename_txt_path, "r", encoding="utf-8") as f:
            video_filename = f.readline().strip()
        video_path = os.path.join("material", video_filename)
    else:
        info("[ERROR] filename.txtが見つからないため、動画を特定できません。", queue)
        _write_scenes(scene_change_frame_file, [])
        return

    if not os.path.exists(video_path):
        info(f"[ERROR] 動画ファイルが見つかりません: {video_path}", queue)
        _write_scenes(scene_change_frame_file, [])
        return

    # 3. PySceneDetectの実行
    #    失敗しても後続処理が止まらないように、結果ファイルは必ず書き出す。
    #    detect_scenes() 自体はライブラリ内部で完結するため途中では止められず、
    #    前後でのみ確認する。
    from python_script.interrupt import raise_if_stopped
    raise_if_stopped(stop_event)
    scene_change_frames = []
    try:
        video = open_video_compat(video_path, temp_dir=temp_dir,
                                  ffprobe_path=ffprobe_path, queue=queue)
        scene_manager = SceneManager()
        scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=scene_change_threshold))

        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        for i, scene in enumerate(scene_list):
            if i == 0:
                continue
            # PySceneDetectのフレーム番号(0始まり)を、FFmpegで連番出力した画像(1始まり)に合わせるため +1 しています
            start_frame = scene[0].get_frames() + 1
            scene_change_frames.append(start_frame)

        if lang == "ja":
            info("シーンチェンジのフレーム検出が終了しました。", queue)
        elif lang == "en":
            info("Scene change frame detection finished.", queue)
    except Exception as exc:
        # シーンチェンジ無し (= 全カットを補間) で続行する
        if lang == "ja":
            info(f"[ERROR] シーンチェンジ検出に失敗しました。シーンチェンジ無しとして続行します: {exc}", queue)
        else:
            info(f"[ERROR] Scene change detection failed. Continuing without scene cuts: {exc}", queue)

    # 4. 結果の書き出し
    raise_if_stopped(stop_event)
    _write_scenes(scene_change_frame_file, scene_change_frames)


def _write_scenes(scene_change_frame_file, scene_change_frames):
    with open(scene_change_frame_file, "w", encoding="utf-8") as f:
        for value in scene_change_frames:
            f.write(f"{value}\n")
