import os
import platform
import select
import subprocess
import shutil
import re
import time
import json

from python_script.interrupt import StopRequested, raise_if_stopped
from python_script.temp_storage import cleanup_workspace

def info(msg, queue=None):
    if queue is not None:
        queue.put(msg + "\n")
    else:
        print(msg)

def encode_video(
    temp="temp",
    config_path="config",
    queue=None,
    lang="en",
    workspace=None,
    stop_event=None
):
    if lang == "ja":
        info("エンコード中・・・。", queue)
    elif lang == "en":
        info("Encoding...", queue)

    is_os = platform.system().lower()
    if is_os == "windows":
        ffmpeg_path = os.path.join("ffmpeg_bin", "ffmpeg.exe")
    elif is_os == "linux":
        ffmpeg_path = "ffmpeg"
    else:
        raise RuntimeError("Unsupported OS")

    base_file_count = os.path.join(temp, "file_count.txt")
    base_filename   = os.path.join(temp, "filename.txt")
    base_frate      = os.path.join(temp, "frate.txt")
    input_folder    = os.path.join(temp, "final_jpg", "%08d.jpg")

    with open(base_filename, "r", encoding="utf-8") as f:
        filename = f.readline().strip()
    with open(base_frate, "r", encoding="utf-8") as f:
        frate = f.readline().strip()
    with open(base_file_count, "r", encoding="utf-8") as f:
        file_count_line = f.readline().strip()
        
    # 設定を読み込む (JSON形式)
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        
        # JSONから各値を取得。キーが無い場合はデフォルト値を設定
        magnification = int(config_data.get("scale", "2"))
        video_codec = config_data.get("video_codec", "libx264")
        bitrate = config_data.get("bitrate", "3000k")
        # keep_tempは数値の0/1で保存されているため、文字列に変換しておく
        temp_del = str(config_data.get("keep_temp", "0"))
        
    except Exception:
        # 万が一のエラー時の安全策
        magnification = 2
        video_codec = "libx264"
        bitrate = "3000k"
        temp_del = "0"

    file_count = int(file_count_line) * magnification
    Frate = round(float(frate), 3)
    Frate2 = round(Frate * magnification, 3)

    filename2 = os.path.splitext(os.path.basename(filename))[0]
    # 中間動画・中間音声も作業フォルダ (RAM設定ならメモリ上) に置く。
    # 最終出力だけをディスクへ書き出すので、SSDへの二重書き込みが減ります。
    if workspace is not None:
        video_output = workspace.path("temp_output.mkv")
        audio_output = workspace.path("temp_audio.wav")
    else:
        video_output = os.path.join(temp, "temp_output.mkv")
        audio_output = os.path.join(temp, "temp_audio.wav")
    final_output = f"{filename2}_x{int(magnification)}.mkv"

    windows_codec_map = {
        "cpu_h264": "libx264",
        "cpu_h265": "libx265",
        "h264_nvenc":  "h264_nvenc",
        "hevc_nvenc": "hevc_nvenc",
        "av1_nvenc": "av1_nvenc",
        "h264_qsv": "h264_qsv",
        "hevc_qsv": "hevc_qsv",
        "av1_qsv": "av1_qsv",
        "h264_amf": "h264_amf",
        "hevc_amf": "hevc_amf",
        "av1_amf": "av1_amf"
    }
    linux_codec_map = {
        "cpu_h264": "libx264",
        "cpu_h265": "libx265",
        "cpu_av1":  "libsvtav1",
        "h264_vaapi": "h264_vaapi",
        "hevc_vaapi": "hevc_vaapi",
        "av1_vaapi": "av1_vaapi"
    }

    if is_os == "windows":
        codec = windows_codec_map.get(video_codec, "libx264")
        ffmpeg_command = [
            ffmpeg_path,
            '-framerate', str(Frate2),
            '-i', input_folder,
            '-c:v', codec,
            '-b:v', bitrate,
            '-pix_fmt', 'yuv420p',
            video_output
        ]
    elif is_os == "linux":
        codec = linux_codec_map.get(video_codec, "libx264")
        if codec in ["libx264", "libx265", "libsvtav1"]:
            ffmpeg_command = [
                ffmpeg_path,
                '-framerate', str(Frate2),
                '-i', input_folder,
                '-c:v', codec,
                '-b:v', bitrate,
                '-pix_fmt', 'yuv420p',
                video_output
            ]
        elif codec in ["h264_vaapi", "hevc_vaapi", "av1_vaapi"]:
            ffmpeg_command = [
                ffmpeg_path,
                "-vaapi_device", "/dev/dri/renderD128",
                '-framerate', str(Frate2),
                '-i', input_folder,
                '-vf', 'format=nv12,hwupload',
                '-c:v', codec,
                '-b:v', bitrate,
                '-pix_fmt', 'yuv420p',
                video_output
            ]
        else:
            codec = "libx264"
            ffmpeg_command = [
                ffmpeg_path,
                '-framerate', str(Frate2),
                '-i', input_folder,
                '-c:v', codec,
                '-b:v', bitrate,
                '-pix_fmt', 'yuv420p',
                video_output
            ]
    else:
        codec = "libx264"
        ffmpeg_command = [
            ffmpeg_path,
            '-framerate', str(Frate2),
            '-i', input_folder,
            '-c:v', codec,
            '-b:v', bitrate,
            '-pix_fmt', 'yuv420p',
            video_output
        ]

    def show_progress(process, total_frames):
        # ffmpeg は進捗を改行なしの \r で出すため、``for line in stderr``
        # では終了まで行が来ず、進捗表示も STOP も効かない。チャンクで
        # 読み、\r / \n で分割して解析する。
        progress_pattern = r'frame=\s*(\d+)'
        start_time = time.time()
        buffer = ""
        fd = process.stderr.fileno()
        while True:
            if stop_event is not None and stop_event.is_set():
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except Exception:
                    pass
                raise StopRequested("エンコードを停止しました")
            # データが来なくても 0.1 秒で止まって STOP を確認できるよう、
            # select でポーリングしてから読む。
            try:
                readable, _, _ = select.select([fd], [], [], 0.1)
            except (OSError, ValueError):
                break
            if not readable:
                continue
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buffer += chunk.decode("utf-8", errors="ignore")
            parts = re.split(r'[\r\n]+', buffer)
            buffer = parts.pop()  # 未完の末尾は次チャンクへ残す
            for part in parts:
                match_progress = re.search(progress_pattern, part)
                if match_progress:
                    current_frames = int(match_progress.group(1))
                    elapsed = time.time() - start_time
                    fps = current_frames / elapsed if elapsed > 0 else 0.0
                    info(f"[PROGRESS] {current_frames}/{total_frames} (avg: {fps:.2f} fps)", queue)

    process = subprocess.Popen(
        ffmpeg_command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        universal_newlines=True
    )
    show_progress(process, file_count)
    process.wait()
    raise_if_stopped(stop_event)

    # 音声抽出
    audio_extract_command = [
        ffmpeg_path,
        '-i', os.path.join("material", filename),
        '-vn',
        '-acodec', 'pcm_s16le',
        '-f', 'wav',
        audio_output
    ]
    try:
        subprocess.run(audio_extract_command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
        audio_exists = True
    except subprocess.CalledProcessError:
        if lang == "ja":
            info("音声ファイルはありません。動画のみ出力します。", queue)
        elif lang == "en":
            info("No audio file found. Outputting video only.", queue)
        audio_exists = False

    raise_if_stopped(stop_event)
    final_merge_command = [
        ffmpeg_path,
        '-i', video_output,
        '-i', audio_output,
        '-c', 'copy',
        final_output
    ]
    if os.path.exists(final_output):
        os.remove(final_output)
    if audio_exists and os.path.exists(audio_output):
        try:
            subprocess.run(final_merge_command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
            os.remove(video_output)
            os.remove(audio_output)
        except subprocess.CalledProcessError:
            if lang == "ja":
                info("音声と動画の結合に失敗しました。動画のみ保存されます。", queue)
            elif lang == "en":
                info("Failed to merge audio and video. Only video will be saved.", queue)
            shutil.move(video_output, final_output)
    else:
        shutil.move(video_output, final_output)

    if lang == "ja":
        info("エンコードが終了しました。", queue)
        info("[PROGRESS] エンコードが終了しました。", queue)
    elif lang == "en":
        info("Encoding finished.", queue)
        info("[PROGRESS] Encoding finished.", queue)

    if temp_del == "0":
        if workspace is not None:
            cleanup_workspace(workspace, keep_temp=False, queue=queue, lang=lang)
        else:
            shutil.rmtree(temp)
    else:
        if workspace is not None:
            cleanup_workspace(workspace, keep_temp=True, queue=queue, lang=lang)
        else:
            if lang == "ja":
                info("tempフォルダを残します。", queue)
            elif lang == "en":
                info("Leaving temp folder as is.", queue)

