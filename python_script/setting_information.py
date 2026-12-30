import os
import sys
import json

from python_script.backend_config import (
    describe_effective_engine, label_for_key,
    precompile_label_for_key, read_device_config, read_engine_config,
)


def _load_xpu_compile():
    """bim_vfi/xpu_compile を遅延 import (重いので必要な時だけ)。"""
    try:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        bim_vfi_dir = os.path.join(here, "bim_vfi")
        if bim_vfi_dir not in sys.path:
            sys.path.append(bim_vfi_dir)
        import xpu_compile
        return xpu_compile
    except Exception:
        return None


def info(msg, queue=None):
    if queue is not None:
        queue.put(msg + "\n")
    else:
        print(msg)


def setting_information(config_path, queue=None, lang="en", workspace=None):
    # configファイルから値取得 (JSON形式で読み込み)
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
    except Exception:
        # 万が一読み込みに失敗した場合は空の辞書にして、デフォルト値を使わせる
        config_data = {}
    if not isinstance(config_data, dict):
        config_data = {}

    magnification = config_data.get("scale", "2")
    video_codec = config_data.get("video_codec", "h264")
    bitrate = config_data.get("bitrate", "3000k")
    scene_change = config_data.get("scene_thresh", "3")
    ratio = config_data.get("thin", "1.05")

    display_lang = lang if lang in ("ja", "en") else "en"
    device_specs = []
    try:
        device_specs = read_device_config(config_data)
        if len(device_specs) > 1:
            use_device = ("マルチGPU (" if display_lang == "ja" else "Multi-GPU (") \
                + ", ".join(device_specs) + ")"
        elif device_specs[0] == "cpu":
            use_device = "CPU"
        elif device_specs[0] == "auto":
            use_device = "GPU (自動選択)" if display_lang == "ja" else "GPU (automatic)"
        else:
            use_device = "GPU (" + device_specs[0].replace("default:", "") + ")"
    except ValueError as exc:
        use_device = (f"エラー: {exc}" if display_lang == "ja" else f"Error: {exc}")

    engine = read_engine_config(config_data)
    eff = describe_effective_engine(
        config_data, device_specs=device_specs, detected_devices=None, lang=display_lang
    )

    backend_name = label_for_key(engine["backend"], display_lang)
    pre_mode = engine["precompile"]
    pre_name = precompile_label_for_key(pre_mode, display_lang)
    if pre_mode == "file" and engine["precompile_auto"]:
        pre_name = (
            f"{pre_name} + 無ければ自動生成" if display_lang == "ja"
            else f"{pre_name} + auto-build if missing"
        )

    xpu_compile = _load_xpu_compile() if pre_mode == "file" else None

    if display_lang == "ja":
        info(f"補間倍率{magnification}倍。", queue)
        info(f"{use_device}を使って処理をします。", queue)
        info(f"{video_codec}でエンコードします。", queue)
        info(f"ビットレートは{bitrate}。", queue)
        info(f"シーンチェンジのしきい値は{scene_change}。", queue)
        info(f"間引き係数は{ratio}。", queue)
        info(f"相関計算 (costvol): {backend_name}", queue)
        info(f"事前コンパイル (実行形式): {pre_name}", queue)
        info(eff["summary_line"], queue)
        for hint in eff["hints"]:
            info(hint, queue)
        if xpu_compile is not None:
            try:
                d = xpu_compile.resolve_dir(engine["precompile_dir"],
                                            xpu_compile.default_artifact_dir())
                info(xpu_compile.describe_artifact_dir(d, lang="ja"), queue)
            except Exception:
                pass
        if workspace is not None:
            info(workspace.describe("ja"), queue)
    else:
        info(f"Interpolation magnification: {magnification}x.", queue)
        info(f"Starting processing with {use_device}...", queue)
        info(f"Encoding with {video_codec}.", queue)
        info(f"Bitrate: {bitrate}.", queue)
        info(f"Scene change threshold: {scene_change}.", queue)
        info(f"Frame thinning coefficient: {ratio}.", queue)
        info(f"Cost-volume (costvol) backend: {backend_name}.", queue)
        info(f"Precompilation (execution mode): {pre_name}.", queue)
        info(eff["summary_line"], queue)
        for hint in eff["hints"]:
            info(hint, queue)
        if xpu_compile is not None:
            try:
                d = xpu_compile.resolve_dir(engine["precompile_dir"],
                                            xpu_compile.default_artifact_dir())
                info(xpu_compile.describe_artifact_dir(d, lang="en"), queue)
            except Exception:
                pass
        if workspace is not None:
            info(workspace.describe("en"), queue)
