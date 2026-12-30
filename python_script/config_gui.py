import os
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from python_script.backend_config import (
    DEFAULTS, ENGINE_PRESETS, as_flag, describe_effective_engine,
    labels as backend_labels, key_for_label, label_for_key,
    read_device_config,
    precompile_labels, precompile_key_for_label, precompile_label_for_key,
)
from python_script.temp_storage import (
    DEFAULT_MODE, DISK_MODE, labels as storage_labels,
    key_for_label as storage_key_for_label,
    label_for_key as storage_label_for_key, memory_mounts,
)
from python_script import device_utils as _device_utils


def detect_devices(*args, **kwargs):
    """Resolve the module attribute at call time so tests can replace it."""
    return _device_utils.detect_devices(*args, **kwargs)


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PRECOMPILE_DIR = os.path.join(PROJECT_ROOT, "cache", "precompiled")


def _resolve_precompile_dir(raw_dir):
    text = str(raw_dir or "").strip()
    if not text:
        return DEFAULT_PRECOMPILE_DIR
    path = os.path.expanduser(text)
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    return os.path.abspath(path)


def _summarize_precompiled_dir(raw_dir, lang="ja"):
    """torch を import せずに .pt2 の保存状況だけを軽く確認する。"""
    target = _resolve_precompile_dir(raw_dir)
    if not os.path.isdir(target):
        if lang == "ja":
            return f"保存先: {target}（未作成・保存済み .pt2: 0 件）"
        return f"Folder: {target} (not created yet; 0 .pt2 files)"
    try:
        files = sorted(f for f in os.listdir(target) if f.endswith(".pt2"))
    except OSError as exc:
        if lang == "ja":
            return f"保存先: {target}（読み取り不可: {exc}）"
        return f"Folder: {target} (unreadable: {exc})"
    if not files:
        if lang == "ja":
            return f"保存先: {target}（保存済み .pt2: 0 件）"
        return f"Folder: {target} (0 .pt2 files)"

    samples = []
    for name in files[:3]:
        meta_path = os.path.join(target, name + ".json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                samples.append(
                    f"{m.get('width', '?')}x{m.get('height', '?')} "
                    f"{m.get('weights', '?')}/{'NHWC' if m.get('nhwc') else 'NCHW'} "
                    f"cv={m.get('costvol', '?')}"
                )
                continue
            except Exception:
                pass
        samples.append(name)
    more = f" +{len(files) - 3}" if len(files) > 3 else ""
    joined = ", ".join(samples) + more
    if lang == "ja":
        return f"保存済み .pt2: {len(files)} 件（{joined}）\n保存先: {target}"
    return f"Saved .pt2 files: {len(files)} ({joined})\nFolder: {target}"


MESSAGES = {
    "en": {
        "title": "Settings",
        "save": "Save Settings",
        "saved": "Settings saved.",
        "error": "Error",
        "save_error": "Error occurred while saving settings:",
        "basic_section": "Basic settings",
        "encode_section": "Encoding & temp files",
        "engine_section": "Compute engine & precompilation",
        "preset_label": "Quick presets",
        "preset_match": "Current preset: {name}",
        "preset_custom": "Current preset: Custom",
        "bitrate_label": "Bitrate",
        "scene_thresh_label": "Scene Change Threshold",
        "scene_thresh_desc": "With PySceneDetect, the optimal value is 3.0",
        "thin_label": "Thinning Factor",
        "thin_desc": "Lower value means stricter thinning (Normal: 0.8-1.2, Default: 1.05)",
        "no_thin_chk": "Check for no thinning",
        "keep_temp": "Keep temp folder",
        "storage_label": "Temp folder location",
        "storage_desc": "\"Main memory\" keeps intermediate images in a RAM disk (tmpfs), so the SSD is barely written.\nIf no RAM disk is found, or free memory is too small, it falls back to disk automatically.",
        "ram_path_label": "RAM disk path (optional)",
        "ram_path_desc": "Empty = auto detect (Linux: /dev/shm, Windows: RAM disk drive). e.g. /mnt/ramdisk or R:/",
        "ram_detected": "Detected RAM disks: ",
        "ram_none": "none (disk will be used)",
        "ram_disabled_note": "(Not used when SSD / HDD is selected)",
        "save_error_num": "Please enter a number for bitrate.",
        "magnification_label": "magnification",
        "device_label": "Execution devices",
        "device_desc": "Choose automatic GPU selection, individual detected devices, or CPU only.",
        "device_auto": "Automatic (prefer GPU)",
        "device_select": "Choose detected devices",
        "device_cpu": "CPU only",
        "detecting": "Detecting devices...",
        "redetect": "Redetect",
        "detect_error": "Device detection failed: {error}",
        "no_devices": "No GPU devices were detected.",
        "undetected": " (currently not detected; saved value kept)",
        "integrated": " [Integrated GPU]",
        "select_device_error": "Select at least one execution device.",
        "mixed_gpu_warning": "Different GPU models are selected. Precompiled .pt2 files may be rebuilt and conflict.",
        "invalid_device": "Invalid device configuration",
        "backend_label": "Cost-volume (costvol) backend",
        "backend_desc": "Selects how feature correlation (costvol) is computed and whether Intel Arc optimizations are allowed.\nWhole-model compilation is controlled separately by Precompilation below.",
        "arc_section_label": "Intel Arc (XPU) options",
        "arc_compile_label": "Inline torch.compile of the whole model (only when AOTI is not used)",
        "arc_lowp_label": "Arc lightweight weights (bf16 weights + NHWC; may affect dark areas)",
        "arc_note": "Note: On Intel Arc (XPU), bf16 autocast remains active even when this checkbox is off.",
        "precompile_label": "Precompilation (execution mode)",
        "precompile_desc": "Independent of the costvol backend: \".pt2 AOTI file\" compiles the whole model once into cache/precompiled/*.pt2 (works with PyTorch backend too).\n\"Keep cache only\" stores Inductor's cache on disk without creating .pt2 files.",
        "precompile_auto_label": "Auto-build the .pt2 file on the first frame if missing",
        "precompile_dir_label": "Precompiled .pt2 folder (optional; empty = cache/precompiled)",
        "browse": "Browse...",
        "browse_precompile_title": "Select precompiled .pt2 folder",
        "python_label": "Python Cmd",
        "codec_label": "Video Codec",
        "lang_label": "Language",
        "japanese": "Japanese",
        "english": "English",
        "restart_needed": "Language setting has changed.\nPlease restart the app for the language change to take effect.",
    },
    "ja": {
        "title": "設定の変更",
        "save": "設定を保存",
        "saved": "設定が保存されました。",
        "error": "エラー",
        "save_error": "設定の保存中にエラーが発生しました:",
        "basic_section": "基本設定",
        "encode_section": "エンコード・一時ファイル",
        "engine_section": "計算エンジン・事前コンパイル",
        "preset_label": "かんたんプリセット",
        "preset_match": "現在の構成: {name}",
        "preset_custom": "現在の構成: カスタム",
        "bitrate_label": "ビットレート",
        "scene_thresh_label": "シーンチェンジしきい値",
        "scene_thresh_desc": "PySceneDetectの導入により適正値は3.0になります",
        "thin_label": "間引き係数",
        "thin_desc": "低いほど厳しく間引きます（通常:0.8〜1.2, デフォルト:1.05）",
        "no_thin_chk": "間引きしない場合はチェック",
        "keep_temp": "tempフォルダを残す",
        "storage_label": "一時フォルダの場所",
        "storage_desc": "「メインメモリ」は中間画像をメモリディスク(tmpfs)上で処理するので、SSDの書き込みをほぼゼロにできます。\nメモリディスクが無い・空きが足りない場合は自動でディスクに切り替わります。",
        "ram_path_label": "RAMディスクのパス (任意)",
        "ram_path_desc": "空欄なら自動検出 (Linux: /dev/shm, Windows: RAMディスクドライブ)。例: /mnt/ramdisk や R:/",
        "ram_detected": "検出したメモリディスク: ",
        "ram_none": "見つかりません (ディスク使用に自動切替)",
        "ram_disabled_note": "（SSD / HDD 選択時は未使用）",
        "save_error_num": "ビットレートには数字のみ入力してください。",
        "magnification_label": "倍率",
        "device_label": "実行デバイス",
        "device_desc": "自動（GPU優先）、検出されたデバイスの個別選択、CPUのみから選べます。",
        "device_auto": "自動で選ぶ（GPU優先）",
        "device_select": "検出されたデバイスから選ぶ",
        "device_cpu": "CPUのみ",
        "detecting": "デバイスを検出中...",
        "redetect": "再検出",
        "detect_error": "デバイス検出に失敗しました: {error}",
        "no_devices": "GPUが検出されませんでした。",
        "undetected": "（現在未検出・設定値を維持）",
        "integrated": " [内蔵GPU]",
        "select_device_error": "実行デバイスを1つ以上選択してください。",
        "mixed_gpu_warning": "異種GPUを同時に選択しています。.pt2のプリコンパイルが作り直され、競合する可能性があります。",
        "invalid_device": "デバイス指定が不正です",
        "backend_label": "相関計算（costvol）の方式",
        "backend_desc": "切り替えているのは costvol（特徴マップの相関計算）と Arc専用最適化の許可だけです。\nモデル全体のコンパイル有無は右の「事前コンパイル（実行形式）」で決まります。",
        "arc_section_label": "Intel Arc（XPU）追加オプション",
        "arc_compile_label": "非AOTI時のみモデル全体を torch.compile する",
        "arc_lowp_label": "Arc用軽量化（重みbf16＋NHWC）※暗部に画質差が出る場合あり",
        "arc_note": "※ XPU ではチェックを外しても、途中計算（autocast）の bf16 は維持されます。",
        "precompile_label": "事前コンパイル（実行形式）",
        "precompile_desc": "相関計算とは独立した設定です。「.pt2 ファイル」は PyTorch標準を選んだ場合でもモデル全体を AOTI で一度コンパイルします。\n「キャッシュのみ保存」は Inductor のキャッシュだけをディスクに残します。",
        "precompile_auto_label": "該当 .pt2 が無ければ初回フレームで自動生成する",
        "precompile_dir_label": ".pt2 保存先フォルダ（任意・空欄で cache/precompiled）",
        "browse": "参照...",
        "browse_precompile_title": ".pt2 保存先フォルダを選択",
        "python_label": "Pythonコマンド",
        "codec_label": "ビデオコーデック",
        "lang_label": "言語",
        "japanese": "日本語",
        "english": "English",
        "restart_needed": "言語設定が変更されました。\n反映するにはアプリを再起動してください。",
    }
}


def open_settings_window(CONFIG_PATH, is_os, parent=None):
    config_dict = {}
    lang = "en"

    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                config_dict = json.load(f)
            if not isinstance(config_dict, dict):
                config_dict = {}
            lang = config_dict.get("lang", "en")
        except json.JSONDecodeError:
            print("旧形式の設定ファイルが検出されたため、初期値で起動します。")
            config_dict = {}

    if lang not in MESSAGES:
        lang = "en"
    ui_lang = lang

    # Read the existing device settings once, using the same normalization as
    # the inference engine.  The original values are retained unless the user
    # actually changes the device controls.
    try:
        initial_specs = read_device_config(config_dict)
    except Exception:
        raw = config_dict.get("gpus", config_dict.get("gpu", "0"))
        if isinstance(raw, (list, tuple)):
            initial_specs = [str(value).strip() for value in raw if str(value).strip()]
        else:
            initial_specs = [part.strip() for part in str(raw or "").split(",") if part.strip()]
    if initial_specs == ["auto"]:
        initial_mode = "auto"
    elif initial_specs == ["cpu"]:
        initial_mode = "cpu"
    else:
        initial_mode = "select"
    initial_selected = [spec for spec in initial_specs if spec not in ("auto", "cpu")]
    device_state = {
        "mode": initial_mode,
        "mode_var": None,
        "dirty": False,
        "initial_selected": initial_selected,
        "vars": {},
        "infos": {},
        "checks": [],
        "detecting": False,
        "detection_error": None,
        "generation": 0,
        "has_rendered": False,
        "list_frame": None,
        "status_label": None,
        "warning_label": None,
        "redetect_button": None,
        "detection_queue": None,
        "poll_generation": 0,
    }
    save_outcome = {
        "restart_needed": False,
        "title": "",
        "message": "",
    }

    def getmsg(key):
        return MESSAGES[ui_lang][key]

    def getmsg_current(key):
        return MESSAGES[lang if lang in MESSAGES else "en"][key]

    def _current_device_preview_args():
        mode = device_mode_var.get() if device_state["mode_var"] is not None else device_state["mode"]
        if mode == "auto":
            specs = ["auto"]
        elif mode == "cpu":
            specs = ["cpu"]
        elif not device_state["has_rendered"]:
            specs = list(device_state["initial_selected"])
        else:
            specs = [spec for spec, var in device_state["vars"].items() if var.get()]

        if device_state["has_rendered"] and not device_state["detection_error"]:
            detected = {
                spec: info for spec, info in device_state["infos"].items()
                if not info.get("_undetected")
            }
        else:
            detected = None
        return specs, detected

    def save_config_and_close(widget_dict, window, original_lang):
        try:
            # --- 入力値の取得 ---
            scale = widget_dict["scale"].get()
            python_path = widget_dict["python_path"].get()
            video_codec = widget_dict["video_codec"].get()
            bitrate = widget_dict["bitrate"].get().strip()
            scene_thresh = widget_dict["scene_thresh"].get()
            thin = widget_dict["thin"].get()
            keep_temp = widget_dict["keep_temp"].get()
            temp_storage_mode = storage_key_for_label(widget_dict["temp_storage"].get(), ui_lang)
            ram_temp_path = widget_dict["ram_temp_path"].get().strip()
            new_lang = lang_var.get()

            if not bitrate.isdigit():
                messagebox.showerror(
                    getmsg_current("error"),
                    getmsg_current("save_error_num"),
                    parent=window,
                )
                return
            bitrate += "k"

            # 未知の手動キーを消さないよう元の辞書をベースに更新
            new_config = dict(config_dict)
            new_config.update({
                "scale": scale,
                "python_path": python_path,
                "video_codec": video_codec,
                "bitrate": bitrate,
                "scene_thresh": scene_thresh,
                "thin": thin,
                "keep_temp": int(keep_temp),
                "temp_storage": temp_storage_mode,
                "ram_temp_path": ram_temp_path,
                "lang": new_lang,
                "backend": key_for_label(widget_dict["backend"].get(), ui_lang),
                "arc_compile": int(widget_dict["arc_compile"].get()),
                "arc_lowp": int(widget_dict["arc_lowp"].get()),
                "precompile": precompile_key_for_label(widget_dict["precompile"].get(), ui_lang),
                "precompile_auto": int(widget_dict["precompile_auto"].get()),
                "precompile_dir": widget_dict["precompile_dir"].get().strip(),
            })

            if not device_state["dirty"]:
                # In particular, do not turn [0], "01", or "0,1" into a
                # different legacy value merely because the window was opened.
                new_config["gpu"] = config_dict.get("gpu", "0")
                if "gpus" in config_dict:
                    new_config["gpus"] = config_dict["gpus"]
            else:
                mode = device_state["mode_var"].get()
                if mode == "auto":
                    new_config["gpu"] = "0"
                    new_config.pop("gpus", None)
                elif mode == "cpu":
                    new_config["gpu"] = "1"
                    new_config.pop("gpus", None)
                else:
                    selected = [spec for spec, var in device_state["vars"].items() if var.get()]
                    if not selected and not device_state["has_rendered"]:
                        selected = list(device_state["initial_selected"])
                    if not selected:
                        messagebox.showerror(
                            getmsg_current("error"),
                            getmsg_current("select_device_error"),
                            parent=window,
                        )
                        return
                    new_config["gpu"] = "0"
                    new_config["gpus"] = selected

            try:
                read_device_config(new_config)
            except ValueError as exc:
                error_text = str(exc)
                if new_lang == "en":
                    error_text = getmsg_current("invalid_device") + ": " + error_text
                messagebox.showerror(getmsg_current("error"), error_text, parent=window)
                return

            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(new_config, f, indent=4, ensure_ascii=False)

            if original_lang != new_lang:
                target_lang = new_lang if new_lang in MESSAGES else "en"
                save_outcome["restart_needed"] = True
                save_outcome["title"] = MESSAGES[target_lang]["title"]
                save_outcome["message"] = MESSAGES[target_lang]["restart_needed"]

            window.destroy()

        except Exception as e:
            messagebox.showerror(
                getmsg_current("error"),
                f"{getmsg_current('save_error')} {e}",
                parent=window,
            )

    def on_lang_change():
        nonlocal lang
        lang = lang_var.get()
        settings_win.title(getmsg_current("title"))

    settings_win = tk.Toplevel(parent)
    if parent is not None:
        settings_win.transient(parent)
    lang_var = tk.StringVar(master=settings_win, value=lang)
    original_lang = lang
    settings_win.title(getmsg("title"))

    # 画面サイズに合わせてウィンドウを決める（小さい画面では自動で縮小）
    screen_w = settings_win.winfo_screenwidth()
    screen_h = settings_win.winfo_screenheight()
    win_w = max(620, min(980, screen_w - 60))
    win_h = max(520, min(860, screen_h - 100))
    settings_win.geometry(
        f"{win_w}x{win_h}+{max(0, (screen_w - win_w) // 2)}+{max(0, (screen_h - win_h) // 2)}"
    )
    settings_win.minsize(560, 440)
    settings_win.resizable(True, True)
    wrap_w = max(240, (win_w - 140) // 2)
    full_wrap_w = max(320, win_w - 110)
    widget_dict = {}

    lang_frame = tk.Frame(settings_win)
    lang_frame.pack(pady=5)
    tk.Label(lang_frame, text=getmsg("lang_label")).pack(side=tk.LEFT)
    tk.Radiobutton(lang_frame, text=getmsg("japanese"), variable=lang_var,
                   value="ja", command=on_lang_change).pack(side=tk.LEFT)
    tk.Radiobutton(lang_frame, text=getmsg("english"), variable=lang_var,
                   value="en", command=on_lang_change).pack(side=tk.LEFT)

    # --- 保存ボタンは常にウィンドウ下部に固定 ---
    bottom_bar = tk.Frame(settings_win)
    bottom_bar.pack(side=tk.BOTTOM, fill=tk.X)
    save_button = tk.Button(
        bottom_bar,
        text=getmsg("save"),
        font=("Meiryo", 12, "bold"),
        width=18,
        command=lambda: save_config_and_close(widget_dict, settings_win, original_lang)
    )
    save_button.pack(pady=(10, 12))

    # --- 設定欄はスクロール可能なキャンバスに ---
    content_frame = tk.Frame(settings_win)
    content_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(5, 0))
    canvas = tk.Canvas(content_frame, highlightthickness=0, yscrollincrement=1)
    vsb = ttk.Scrollbar(content_frame, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vsb.set)
    vsb.pack(side=tk.RIGHT, fill=tk.Y)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    body_frame = tk.Frame(canvas)
    body_id = canvas.create_window((0, 0), window=body_frame, anchor="nw")
    body_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

    def _relayout(width):  # 後で本物のレイアウト関数に差し替え
        pass

    def _on_canvas_resize(event):
        canvas.itemconfigure(body_id, width=event.width)
        _relayout(event.width)

    canvas.bind("<Configure>", _on_canvas_resize)

    def _on_wheel(event):
        step = 60  # ホイール1目盛りのスクロール量（ピクセル）
        if getattr(event, "num", None) == 4:
            canvas.yview_scroll(-step, "units")
        elif getattr(event, "num", None) == 5:
            canvas.yview_scroll(step, "units")
        elif getattr(event, "delta", 0):
            canvas.yview_scroll(-step if event.delta > 0 else step, "units")

    def _bind_wheel(widget):
        widget.bind("<MouseWheel>", _on_wheel)
        widget.bind("<Button-4>", _on_wheel)
        widget.bind("<Button-5>", _on_wheel)
        for child in widget.winfo_children():
            _bind_wheel(child)

    def _update_scrollregion():
        try:
            if not settings_win.winfo_exists():
                return
            canvas.update_idletasks()
            canvas.configure(scrollregion=canvas.bbox("all") or (0, 0, 0, 0))
        except tk.TclError:
            return

    if is_os == "linux":
        config_options = [
            ("scale", getmsg("magnification_label"), ["1", "2", "3", "4", "6", "8", "16"], "2"),
            ("python_path", getmsg("python_label"), ["python", "python3"], "python3"),
            ("video_codec", getmsg("codec_label"),
             ["h264", "h265", "av1", "h264_vaapi", "hevc_vaapi", "av1_vaapi"], "h264"),
        ]
    else:
        config_options = [
            ("scale", getmsg("magnification_label"), ["1", "2", "3", "4", "6", "8", "16"], "2"),
            ("python_path", getmsg("python_label"), ["python", "python3"], "python"),
            ("video_codec", getmsg("codec_label"), [
                "cpu_h264", "cpu_h265",
                "h264_nvenc", "hevc_nvenc", "av1_nvenc",
                "h264_qsv", "hevc_qsv", "av1_qsv",
                "h264_amf", "hevc_amf", "av1_amf"
            ], "cpu_h264"),
        ]

    main_frame = tk.Frame(body_frame)
    main_frame.pack(fill=tk.X, pady=(6, 10))
    left_frame = tk.Frame(main_frame)
    right_frame = tk.Frame(main_frame)

    engine_section = tk.LabelFrame(
        body_frame, text=f" {getmsg('engine_section')} ", padx=12, pady=10
    )
    engine_section.pack(fill=tk.X, pady=(0, 12))

    wrap_labels = []
    full_wrap_labels = []
    layout_box = {"stacked": None, "engine_stacked": None}

    # --- 左カラム: 基本設定 / 実行デバイス ---
    basic_section = tk.LabelFrame(
        left_frame, text=f" {getmsg('basic_section')} ", padx=10, pady=8
    )
    basic_section.pack(fill=tk.X, pady=(0, 10))

    for i, (key, label_text, choices, default) in enumerate(config_options):
        tk.Label(basic_section, text=label_text, anchor="w").pack(
            pady=(2 if i == 0 else 8, 0), anchor="w"
        )
        combo = ttk.Combobox(basic_section, values=choices, state="readonly",
                             justify="center", width=16)
        saved_val = config_dict.get(key, default)
        combo.set(saved_val if saved_val in choices else default)
        combo.pack(anchor="w", pady=(2, 0))
        widget_dict[key] = combo

    device_section = tk.LabelFrame(
        left_frame, text=f" {getmsg('device_label')} ", padx=10, pady=8
    )
    device_section.pack(fill=tk.X)

    _lbl = tk.Label(device_section, text=getmsg("device_desc"), font=("Meiryo", 9),
                    fg="gray", wraplength=wrap_w, justify="left")
    _lbl.pack(pady=(0, 2), anchor="w")
    wrap_labels.append(_lbl)

    device_mode_var = tk.StringVar(master=settings_win, value=device_state["mode"])
    device_state["mode_var"] = device_mode_var
    for mode, message_key in (
            ("auto", "device_auto"), ("select", "device_select"), ("cpu", "device_cpu")):
        tk.Radiobutton(
            device_section, text=getmsg(message_key), variable=device_mode_var, value=mode,
            anchor="w", justify="left", command=lambda: _on_device_mode_change(),
        ).pack(anchor="w", padx=(6, 0), pady=(2, 0))

    device_list_frame = tk.Frame(device_section)
    device_list_frame.pack(fill=tk.X, anchor="w", pady=(4, 0))
    device_state["list_frame"] = device_list_frame

    device_status_label = tk.Label(device_section, text="", font=("Meiryo", 9), fg="gray",
                                   wraplength=wrap_w, justify="left")
    device_status_label.pack(pady=(2, 0), anchor="w")
    device_state["status_label"] = device_status_label
    wrap_labels.append(device_status_label)

    device_warning_label = tk.Label(device_section, text="", font=("Meiryo", 9),
                                    fg="dark orange", wraplength=wrap_w, justify="left")
    device_state["warning_label"] = device_warning_label
    wrap_labels.append(device_warning_label)

    device_redetect_button = tk.Button(
        device_section, text=getmsg("redetect"), command=lambda: _start_detection())
    device_redetect_button.pack(anchor="w", padx=(6, 0), pady=(4, 0))
    device_state["redetect_button"] = device_redetect_button

    # --- 右カラム: エンコード・一時ファイル ---
    encode_section = tk.LabelFrame(
        right_frame, text=f" {getmsg('encode_section')} ", padx=10, pady=8
    )
    encode_section.pack(fill=tk.X)

    tk.Label(encode_section, text=getmsg("bitrate_label"), anchor="w").pack(pady=(2, 0), anchor="w")
    bitrate_frame = tk.Frame(encode_section)
    bitrate_frame.pack(anchor="w", pady=(2, 0))
    bitrate_entry = ttk.Entry(bitrate_frame, justify="center", width=10)

    default_bitrate = "3000"
    saved_bitrate = config_dict.get("bitrate", "")
    if saved_bitrate:
        if str(saved_bitrate).endswith("k"):
            saved_bitrate = str(saved_bitrate)[:-1]
        bitrate_entry.insert(0, saved_bitrate)
    else:
        bitrate_entry.insert(0, default_bitrate)
    bitrate_entry.pack(side=tk.LEFT)
    tk.Label(bitrate_frame, text="k").pack(side=tk.LEFT, padx=(5, 0))
    widget_dict["bitrate"] = bitrate_entry

    tk.Label(encode_section, text=getmsg("scene_thresh_label"), anchor="w").pack(
        pady=(10, 0), anchor="w")
    _lbl = tk.Label(encode_section, text=getmsg("scene_thresh_desc"), font=("Meiryo", 9),
                    fg="gray", wraplength=wrap_w, justify="left")
    _lbl.pack(anchor="w")
    wrap_labels.append(_lbl)
    threshold_entry = ttk.Entry(encode_section, justify="center", width=14)
    default_threshold = "3"
    saved_thresh = config_dict.get("scene_thresh", default_threshold)
    threshold_entry.insert(0, str(saved_thresh))
    threshold_entry.pack(anchor="w", pady=(2, 0))
    widget_dict["scene_thresh"] = threshold_entry

    tk.Label(encode_section, text=getmsg("thin_label"), anchor="w").pack(pady=(10, 0), anchor="w")
    _lbl = tk.Label(encode_section, text=getmsg("thin_desc"), font=("Meiryo", 9),
                    fg="gray", wraplength=wrap_w, justify="left")
    _lbl.pack(anchor="w")
    wrap_labels.append(_lbl)
    coef_frame = tk.Frame(encode_section)
    coef_frame.pack(pady=(2, 0), anchor="w")
    coef_entry = ttk.Entry(coef_frame, justify="center", width=10)

    raw_thin = str(config_dict.get("thin", "1.05"))
    is_no_thin = (raw_thin.strip() == "1000")
    prev_coef_val = {"val": "1.05" if is_no_thin else raw_thin}
    coef_entry.insert(0, raw_thin)
    if is_no_thin:
        coef_entry.config(state="readonly")
    coef_entry.pack(side=tk.LEFT)

    special_var = tk.BooleanVar(master=settings_win, value=is_no_thin)

    def on_special_toggle():
        if special_var.get():
            cur = coef_entry.get().strip()
            if cur and cur != "1000":
                prev_coef_val["val"] = cur
            coef_entry.config(state="normal")
            coef_entry.delete(0, tk.END)
            coef_entry.insert(0, "1000")
            coef_entry.config(state="readonly")
        else:
            coef_entry.config(state="normal")
            coef_entry.delete(0, tk.END)
            coef_entry.insert(0, prev_coef_val["val"])

    special_chk = tk.Checkbutton(coef_frame, text=getmsg("no_thin_chk"),
                                 variable=special_var, command=on_special_toggle)
    special_chk.pack(side=tk.LEFT, padx=8)
    widget_dict["thin"] = coef_entry
    widget_dict["no_thin_chk"] = special_var

    keep_temp_var = tk.BooleanVar(
        master=settings_win, value=(as_flag(config_dict.get("keep_temp"), 0) == 1)
    )
    tk.Checkbutton(encode_section, text=getmsg("keep_temp"),
                   variable=keep_temp_var).pack(pady=(12, 0), anchor="w")
    widget_dict["keep_temp"] = keep_temp_var

    tk.Label(encode_section, text=getmsg("storage_label"), anchor="w").pack(
        pady=(12, 0), anchor="w")
    storage_combo = ttk.Combobox(encode_section, values=storage_labels(ui_lang),
                                 state="readonly", justify="left", width=34)
    saved_storage = str(config_dict.get("temp_storage", DEFAULT_MODE))
    storage_combo.set(storage_label_for_key(saved_storage, ui_lang))
    storage_combo.pack(anchor="w", pady=(2, 0))
    widget_dict["temp_storage"] = storage_combo
    _lbl = tk.Label(encode_section, text=getmsg("storage_desc"), font=("Meiryo", 9),
                    fg="gray", wraplength=wrap_w, justify="left")
    _lbl.pack(pady=(2, 0), anchor="w")
    wrap_labels.append(_lbl)

    ram_path_label = tk.Label(encode_section, text=getmsg("ram_path_label"), anchor="w")
    ram_path_label.pack(pady=(10, 0), anchor="w")
    ram_path_entry = ttk.Entry(encode_section, justify="left", width=34)
    ram_path_entry.insert(0, str(config_dict.get("ram_temp_path", "") or ""))
    ram_path_entry.pack(anchor="w", pady=(2, 0))
    widget_dict["ram_temp_path"] = ram_path_entry

    ram_disabled_label = tk.Label(encode_section, text="", font=("Meiryo", 9),
                                  fg="gray", wraplength=wrap_w, justify="left")
    wrap_labels.append(ram_disabled_label)

    mounts = memory_mounts()
    detected_ram = ", ".join(f"{m} ({t})" for m, t in mounts) if mounts else getmsg("ram_none")
    ram_detected_label = tk.Label(encode_section, text=getmsg("ram_detected") + detected_ram,
                                  font=("Meiryo", 9), fg="gray",
                                  wraplength=wrap_w, justify="left")
    ram_detected_label.pack(pady=(2, 0), anchor="w")
    wrap_labels.append(ram_detected_label)
    ram_desc_label = tk.Label(encode_section, text=getmsg("ram_path_desc"),
                              font=("Meiryo", 9), fg="gray",
                              wraplength=wrap_w, justify="left")
    ram_desc_label.pack(pady=(0, 2), anchor="w")
    wrap_labels.append(ram_desc_label)

    def _update_storage_ui():
        try:
            if not settings_win.winfo_exists():
                return
            mode = storage_key_for_label(storage_combo.get(), ui_lang)
            is_ram = (mode != DISK_MODE)
            ram_path_entry.configure(state="normal" if is_ram else "disabled")
            ram_path_label.configure(fg="black" if is_ram else "gray")
            if is_ram:
                ram_disabled_label.configure(text="")
                ram_disabled_label.pack_forget()
            else:
                ram_disabled_label.configure(text=getmsg("ram_disabled_note"))
                ram_disabled_label.pack(anchor="w", before=ram_detected_label)
            _update_scrollregion()
        except tk.TclError:
            return

    storage_combo.bind("<<ComboboxSelected>>", lambda _e=None: _update_storage_ui())

    # --- 全幅ブロック: 計算エンジン・事前コンパイル ---
    preset_header = tk.Frame(engine_section)
    preset_header.pack(fill=tk.X, pady=(0, 4))
    tk.Label(preset_header, text=getmsg("preset_label"),
             font=("Meiryo", 10, "bold")).pack(side=tk.LEFT)
    preset_status_label = tk.Label(preset_header, text="", font=("Meiryo", 9), fg="gray")
    preset_status_label.pack(side=tk.LEFT, padx=(12, 0))

    preset_btn_frame = tk.Frame(engine_section)
    preset_btn_frame.pack(fill=tk.X, pady=(2, 2))
    preset_buttons = {}

    preset_desc_label = tk.Label(
        engine_section, text="", font=("Meiryo", 9), fg="gray",
        wraplength=full_wrap_w, justify="left"
    )
    preset_desc_label.pack(anchor="w", pady=(0, 6))
    full_wrap_labels.append(preset_desc_label)

    ttk.Separator(engine_section, orient="horizontal").pack(fill=tk.X, pady=(2, 8))

    engine_cols = tk.Frame(engine_section)
    engine_cols.pack(fill=tk.X)
    engine_left = tk.Frame(engine_cols)
    engine_right = tk.Frame(engine_cols)

    # 左側: 相関計算 (costvol) と Arc オプション
    tk.Label(engine_left, text=getmsg("backend_label"),
             font=("Meiryo", 10, "bold"), anchor="w").pack(anchor="w")
    backend_combo = ttk.Combobox(engine_left, values=backend_labels(ui_lang),
                                 state="readonly", justify="left", width=42)
    saved_backend = str(config_dict.get("backend", DEFAULTS["backend"]))
    backend_combo.set(label_for_key(saved_backend, ui_lang))
    backend_combo.pack(anchor="w", fill=tk.X, pady=(2, 0))
    widget_dict["backend"] = backend_combo
    _lbl = tk.Label(engine_left, text=getmsg("backend_desc"), font=("Meiryo", 9),
                    fg="gray", wraplength=wrap_w, justify="left")
    _lbl.pack(pady=(2, 8), anchor="w")
    wrap_labels.append(_lbl)

    arc_box = tk.Frame(engine_left)
    arc_box.pack(fill=tk.X, pady=(2, 4))
    arc_section_label = tk.Label(arc_box, text=getmsg("arc_section_label"),
                                 font=("Meiryo", 9, "bold"), anchor="w")
    arc_section_label.pack(anchor="w")

    arc_compile_var = tk.BooleanVar(
        master=settings_win,
        value=(as_flag(config_dict.get("arc_compile"), DEFAULTS["arc_compile"]) == 1)
    )
    arc_compile_chk = tk.Checkbutton(
        arc_box, text=getmsg("arc_compile_label"),
        variable=arc_compile_var, anchor="w", justify="left", wraplength=wrap_w,
        command=lambda: _update_engine_ui(),
    )
    arc_compile_chk.pack(pady=(2, 0), anchor="w")
    widget_dict["arc_compile"] = arc_compile_var
    wrap_labels.append(arc_compile_chk)

    arc_lowp_var = tk.BooleanVar(
        master=settings_win,
        value=(as_flag(config_dict.get("arc_lowp"), DEFAULTS["arc_lowp"]) == 1)
    )
    arc_lowp_chk = tk.Checkbutton(
        arc_box, text=getmsg("arc_lowp_label"),
        variable=arc_lowp_var, anchor="w", justify="left", wraplength=wrap_w,
        command=lambda: _update_engine_ui(),
    )
    arc_lowp_chk.pack(pady=(2, 0), anchor="w")
    widget_dict["arc_lowp"] = arc_lowp_var
    wrap_labels.append(arc_lowp_chk)

    arc_note_label = tk.Label(
        arc_box, text=getmsg("arc_note"), font=("Meiryo", 9), fg="gray",
        wraplength=wrap_w, justify="left"
    )
    arc_note_label.pack(pady=(2, 0), anchor="w")
    wrap_labels.append(arc_note_label)

    # 右側: 事前コンパイル (.pt2 / AOTI)
    tk.Label(engine_right, text=getmsg("precompile_label"),
             font=("Meiryo", 10, "bold"), anchor="w").pack(anchor="w")
    pre_combo = ttk.Combobox(engine_right, values=precompile_labels(ui_lang),
                             state="readonly", justify="left", width=42)
    saved_pre = str(config_dict.get("precompile", DEFAULTS["precompile"]))
    pre_combo.set(precompile_label_for_key(saved_pre, ui_lang))
    pre_combo.pack(anchor="w", fill=tk.X, pady=(2, 0))
    widget_dict["precompile"] = pre_combo
    _lbl = tk.Label(engine_right, text=getmsg("precompile_desc"), font=("Meiryo", 9),
                    fg="gray", wraplength=wrap_w, justify="left")
    _lbl.pack(pady=(2, 8), anchor="w")
    wrap_labels.append(_lbl)

    pre_auto_var = tk.BooleanVar(
        master=settings_win,
        value=(as_flag(config_dict.get("precompile_auto"), DEFAULTS["precompile_auto"]) == 1)
    )
    pre_auto_chk = tk.Checkbutton(
        engine_right, text=getmsg("precompile_auto_label"),
        variable=pre_auto_var, anchor="w", justify="left", wraplength=wrap_w,
        command=lambda: _update_engine_ui(),
    )
    pre_auto_chk.pack(pady=(2, 4), anchor="w")
    widget_dict["precompile_auto"] = pre_auto_var
    wrap_labels.append(pre_auto_chk)

    pre_dir_label = tk.Label(engine_right, text=getmsg("precompile_dir_label"), anchor="w")
    pre_dir_label.pack(pady=(4, 0), anchor="w")
    pre_dir_row = tk.Frame(engine_right)
    pre_dir_row.pack(fill=tk.X, pady=(2, 0))
    pre_dir_entry = ttk.Entry(pre_dir_row, justify="left")
    pre_dir_entry.insert(0, str(config_dict.get("precompile_dir", "") or ""))
    pre_dir_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
    widget_dict["precompile_dir"] = pre_dir_entry

    def _browse_precompile_dir():
        initial = _resolve_precompile_dir(pre_dir_entry.get())
        if not os.path.isdir(initial):
            initial = PROJECT_ROOT
        chosen = filedialog.askdirectory(
            parent=settings_win,
            title=getmsg("browse_precompile_title"),
            initialdir=initial,
        )
        if chosen:
            pre_dir_entry.delete(0, tk.END)
            pre_dir_entry.insert(0, chosen)
            _update_artifact_status()

    pre_dir_browse_btn = tk.Button(
        pre_dir_row, text=getmsg("browse"), command=_browse_precompile_dir
    )
    pre_dir_browse_btn.pack(side=tk.LEFT, padx=(6, 0))

    artifact_status_label = tk.Label(
        engine_right, text="", font=("Meiryo", 9), fg="gray",
        wraplength=wrap_w, justify="left"
    )
    artifact_status_label.pack(pady=(4, 0), anchor="w")
    wrap_labels.append(artifact_status_label)

    # 下部: 実動作1行プレビューと補足ヒント
    preview_box = tk.Frame(
        engine_section, bg="#f1f5f9", bd=1, relief=tk.SOLID, padx=10, pady=8
    )
    preview_box.pack(fill=tk.X, pady=(10, 0))
    engine_summary_label = tk.Label(
        preview_box, text="", font=("Meiryo", 10, "bold"),
        bg="#f1f5f9", fg="#0f172a", wraplength=full_wrap_w, justify="left"
    )
    engine_summary_label.pack(anchor="w", fill=tk.X)
    full_wrap_labels.append(engine_summary_label)

    engine_hints_label = tk.Label(
        preview_box, text="", font=("Meiryo", 9),
        bg="#f1f5f9", fg="#475569", wraplength=full_wrap_w, justify="left"
    )
    full_wrap_labels.append(engine_hints_label)

    def _update_artifact_status():
        try:
            if not settings_win.winfo_exists():
                return
            artifact_status_label.configure(
                text=_summarize_precompiled_dir(pre_dir_entry.get(), lang=ui_lang)
            )
            _update_scrollregion()
        except tk.TclError:
            return

    def _current_engine_dict():
        return {
            "backend": key_for_label(backend_combo.get(), ui_lang),
            "arc_compile": int(arc_compile_var.get()),
            "arc_lowp": int(arc_lowp_var.get()),
            "precompile": precompile_key_for_label(pre_combo.get(), ui_lang),
            "precompile_auto": int(pre_auto_var.get()),
            "precompile_dir": pre_dir_entry.get().strip(),
        }

    def _preset_matches(preset_values, cur):
        for key in ("backend", "precompile", "arc_compile", "arc_lowp"):
            if cur[key] != preset_values[key]:
                return False
        if preset_values["precompile"] == "file":
            return cur["precompile_auto"] == preset_values["precompile_auto"]
        return True

    def _update_preset_indicators(cur):
        matched_preset = None
        for preset in ENGINE_PRESETS:
            pid = preset["id"]
            lbl = preset["label_ja"] if ui_lang == "ja" else preset["label_en"]
            btn = preset_buttons[pid]
            if _preset_matches(preset["values"], cur):
                matched_preset = preset
                btn.configure(relief=tk.SUNKEN, text=f"✓ {lbl}")
            else:
                btn.configure(relief=tk.RAISED, text=lbl)

        if matched_preset is not None:
            m_lbl = matched_preset["label_ja"] if ui_lang == "ja" else matched_preset["label_en"]
            m_desc = matched_preset["desc_ja"] if ui_lang == "ja" else matched_preset["desc_en"]
            preset_status_label.configure(text=getmsg("preset_match").format(name=m_lbl))
            preset_desc_label.configure(text=m_desc)
        else:
            preset_status_label.configure(text=getmsg("preset_custom"))
            preset_desc_label.configure(
                text=" / ".join(
                    f"{p['label_ja'] if ui_lang == 'ja' else p['label_en']}: "
                    f"{p['desc_ja'] if ui_lang == 'ja' else p['desc_en']}"
                    for p in ENGINE_PRESETS
                )
            )

    def _update_engine_ui():
        try:
            if not settings_win.winfo_exists():
                return
            cur = _current_engine_dict()
            specs, detected = _current_device_preview_args()
            eff = describe_effective_engine(
                cur, device_specs=specs, detected_devices=detected, lang=ui_lang
            )

            arc_compile_chk.configure(
                state="normal" if eff["arc_compile_enabled"] else "disabled"
            )
            arc_lowp_chk.configure(
                state="normal" if eff["arc_lowp_enabled"] else "disabled"
            )
            arc_any_enabled = eff["arc_compile_enabled"] or eff["arc_lowp_enabled"]
            arc_section_label.configure(fg="black" if arc_any_enabled else "gray")

            pre_auto_chk.configure(
                state="normal" if eff["precompile_auto_enabled"] else "disabled"
            )
            pre_dir_enabled = eff["precompile_dir_enabled"]
            pre_dir_entry.configure(state="normal" if pre_dir_enabled else "disabled")
            pre_dir_browse_btn.configure(state="normal" if pre_dir_enabled else "disabled")
            pre_dir_label.configure(fg="black" if pre_dir_enabled else "gray")

            engine_summary_label.configure(text=eff["summary_line"])
            if eff["hints"]:
                engine_hints_label.configure(text="\n".join(eff["hints"]))
                engine_hints_label.pack(anchor="w", fill=tk.X, pady=(4, 0))
            else:
                engine_hints_label.configure(text="")
                engine_hints_label.pack_forget()

            _update_preset_indicators(cur)
            _update_artifact_status()
        except tk.TclError:
            return

    def _apply_preset(preset):
        vals = preset["values"]
        backend_combo.set(label_for_key(vals["backend"], ui_lang))
        pre_combo.set(precompile_label_for_key(vals["precompile"], ui_lang))
        arc_compile_var.set(bool(vals["arc_compile"]))
        arc_lowp_var.set(bool(vals["arc_lowp"]))
        pre_auto_var.set(bool(vals["precompile_auto"]))
        _update_engine_ui()

    for preset in ENGINE_PRESETS:
        btn_label = preset["label_ja"] if ui_lang == "ja" else preset["label_en"]
        btn = tk.Button(
            preset_btn_frame,
            text=btn_label,
            padx=10,
            pady=3,
            command=lambda p=preset: _apply_preset(p),
        )
        preset_buttons[preset["id"]] = btn

    backend_combo.bind("<<ComboboxSelected>>", lambda _e=None: _update_engine_ui())
    pre_combo.bind("<<ComboboxSelected>>", lambda _e=None: _update_engine_ui())
    pre_dir_entry.bind("<KeyRelease>", lambda _e=None: _update_artifact_status())
    pre_dir_entry.bind("<FocusOut>", lambda _e=None: _update_artifact_status())

    # --- レスポンシブレイアウト ---
    def _relayout(width):
        """幅が狭いときは2カラムとプリセットボタンを縦積みに切り替える。"""
        stacked = width < 820
        if layout_box["stacked"] != stacked:
            layout_box["stacked"] = stacked
            left_frame.pack_forget()
            right_frame.pack_forget()
            if stacked:
                left_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))
                right_frame.pack(side=tk.TOP, fill=tk.X)
            else:
                left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 16))
                right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        engine_stacked = width < 760
        if layout_box["engine_stacked"] != engine_stacked:
            layout_box["engine_stacked"] = engine_stacked
            engine_left.pack_forget()
            engine_right.pack_forget()
            for btn in preset_buttons.values():
                btn.pack_forget()
            if engine_stacked:
                for btn in preset_buttons.values():
                    btn.pack(side=tk.TOP, fill=tk.X, pady=2)
                engine_left.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))
                engine_right.pack(side=tk.TOP, fill=tk.X)
            else:
                for idx, btn in enumerate(preset_buttons.values()):
                    btn.pack(side=tk.LEFT, padx=(0 if idx == 0 else 8, 0))
                engine_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 18))
                engine_right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        wrap = max(240, width - 64) if stacked else max(240, (width - 92) // 2)
        full_wrap = max(260, width - 68)
        for lbl in wrap_labels:
            try:
                lbl.configure(wraplength=wrap)
            except tk.TclError:
                pass
        for lbl in full_wrap_labels:
            try:
                lbl.configure(wraplength=full_wrap)
            except tk.TclError:
                pass
        _update_scrollregion()

    # --- デバイス検出関連 ---
    def _refresh_device_scroll():
        try:
            if not settings_win.winfo_exists():
                return
            device_list_frame.update_idletasks()
            # Newly created checkbuttons are not covered by the original binding.
            _bind_wheel(device_list_frame)
            _update_scrollregion()
        except tk.TclError:
            return

    def _update_device_controls():
        try:
            select_mode = device_mode_var.get() == "select"
            enabled = select_mode and not device_state["detecting"]
            for check in device_state["checks"]:
                check.configure(state="normal" if enabled else "disabled")
            device_redetect_button.configure(
                state="normal" if enabled else "disabled")
        except tk.TclError:
            return

    def _update_device_warning():
        try:
            show_warning = False
            if device_mode_var.get() == "select":
                selected = [
                    (spec, device_state["infos"].get(spec, {}))
                    for spec, var in device_state["vars"].items() if var.get()
                ]
                names = [
                    str(info.get("raw_name") or info.get("name") or "")
                    for spec, info in selected
                    if not info.get("_undetected")
                    and (info.get("raw_name") or info.get("name"))
                ]
                show_warning = len(selected) >= 2 and len(names) >= 2 and len(set(names)) > 1
            device_warning_label.configure(
                text=getmsg("mixed_gpu_warning") if show_warning else "")
            if show_warning:
                device_warning_label.pack(
                    anchor="w", pady=(4, 0), before=device_redetect_button)
            else:
                device_warning_label.pack_forget()
            _refresh_device_scroll()
        except tk.TclError:
            return

    def _on_device_mode_change():
        device_state["mode"] = device_mode_var.get()
        device_state["dirty"] = True
        _update_device_controls()
        _update_device_warning()
        _update_engine_ui()

    def _on_device_check_change():
        device_state["dirty"] = True
        _update_device_warning()
        _update_engine_ui()

    def _format_device_label(spec, info, undetected):
        name = info.get("raw_name") or info.get("name") or info.get("display_name") or spec
        memory = int(info.get("total_memory_bytes") or 0)
        label = "%s — %s" % (spec, name)
        if memory:
            label += " (%.1f GiB)" % (memory / (1024 ** 3))
        if info.get("is_integrated_gpu") or info.get("is_integrated"):
            label += getmsg("integrated")
        if undetected:
            label += getmsg("undetected")
        return label

    def _render_devices(devices, error, generation):
        if generation != device_state["generation"]:
            return
        try:
            if not settings_win.winfo_exists():
                return
        except tk.TclError:
            return

        # Capture the current state before replacing any widgets.  On the first
        # pass use the saved selection; on later passes preserve every checkbox.
        previous_vars = device_state["vars"]
        previous_order = list(previous_vars)
        previous_infos = device_state["infos"]
        previous_checked = {spec for spec, var in previous_vars.items() if var.get()}
        checked = (set(device_state["initial_selected"]) if not device_state["has_rendered"]
                   else previous_checked)

        detected = {}
        for device in devices or []:
            if isinstance(device, dict) and device.get("id"):
                detected[str(device["id"])] = dict(device)

        ordered_ids = []
        for spec in list(detected) + previous_order + device_state["initial_selected"]:
            if spec in ("auto", "cpu") or spec in ordered_ids:
                continue
            ordered_ids.append(spec)

        for child in list(device_list_frame.winfo_children()):
            child.destroy()
        new_vars = {}
        new_infos = {}
        new_checks = []
        for spec in ordered_ids:
            is_detected = spec in detected
            info = dict(detected.get(spec) or previous_infos.get(spec) or {
                "id": spec, "raw_name": spec,
            })
            info["id"] = spec
            info["_undetected"] = not is_detected
            var = tk.BooleanVar(master=settings_win, value=spec in checked)
            check = tk.Checkbutton(
                device_list_frame,
                text=_format_device_label(spec, info, not is_detected),
                variable=var, command=_on_device_check_change,
                anchor="w", justify="left",
            )
            check.pack(anchor="w", padx=(6, 0), pady=1)
            new_vars[spec] = var
            new_infos[spec] = info
            new_checks.append(check)

        device_state["vars"] = new_vars
        device_state["infos"] = new_infos
        device_state["checks"] = new_checks
        device_state["detecting"] = False
        device_state["detection_error"] = error
        device_state["has_rendered"] = True
        if error:
            device_status_label.configure(text=getmsg("detect_error").format(error=error))
        elif not detected:
            device_status_label.configure(text=getmsg("no_devices"))
        else:
            device_status_label.configure(text="")
        _update_device_controls()
        _update_device_warning()
        _update_engine_ui()
        _refresh_device_scroll()

    def _poll_detection(generation):
        """Receive worker results through a main-thread ``after`` callback."""
        if generation != device_state["generation"]:
            return
        try:
            if not settings_win.winfo_exists():
                return
            result_queue = device_state["detection_queue"]
            if result_queue is not None:
                try:
                    devices, error, result_generation = result_queue.get_nowait()
                except queue.Empty:
                    pass
                else:
                    if result_generation == generation:
                        _render_devices(devices, error, generation)
            if (device_state["detecting"]
                    and generation == device_state["generation"]):
                settings_win.after(50, lambda: _poll_detection(generation))
        except (tk.TclError, RuntimeError):
            return

    def _start_detection():
        try:
            if not settings_win.winfo_exists():
                return
        except tk.TclError:
            return
        device_state["generation"] += 1
        generation = device_state["generation"]
        device_state["detecting"] = True
        device_state["detection_queue"] = queue.Queue()
        device_state["poll_generation"] = generation
        device_status_label.configure(text=getmsg("detecting"))
        _update_device_controls()

        def worker():
            try:
                result = detect_devices()
                if isinstance(result, tuple) and len(result) == 2:
                    devices, error = result
                else:
                    devices, error = result, None
            except Exception as exc:
                devices, error = [], str(exc)
            device_state["detection_queue"].put((devices, error, generation))

        settings_win.after(50, lambda: _poll_detection(generation))
        thread = threading.Thread(target=worker, daemon=True)
        device_state["thread"] = thread
        thread.start()

    # 初期UI状態を反映してからデバイス検出を開始
    _update_storage_ui()
    _update_engine_ui()
    _start_detection()

    # 初期レイアウトを決める
    _relayout(max(canvas.winfo_width(), win_w - 60))

    # マウスホイールでスクロールできるようにする（全子ウィジェットに適用）
    settings_win.update_idletasks()
    _bind_wheel(content_frame)

    settings_win.grab_set()
    settings_win.wait_window()

    if save_outcome["restart_needed"]:
        if parent is not None:
            messagebox.showinfo(
                save_outcome["title"],
                save_outcome["message"],
                parent=parent,
            )
        else:
            messagebox.showinfo(
                save_outcome["title"],
                save_outcome["message"],
            )
