"""GUI(config) と推論エンジンの間にある設定の共通定義。

config ファイル (JSON) のキー:
    backend         : "auto" | "pytorch" | "pytorch_vec" | "arc" | "arc_inductor"
    arc_compile     : 0/1  Intel Arc (XPU) で非AOTI時にモデル全体を torch.compile する
    arc_lowp        : 0/1  Intel Arc (XPU) で bf16 重み + channels_last を使う
    precompile      : "off" | "cache" | "file"
                        off   = .pt2 を使わない (必要時のみその場で compile)
                        cache = Inductorキャッシュを ./cache に保存するだけ (.pt2 は不使用)
                        file  = .pt2 (AOTInductor) を読み込む / 作りおく
    precompile_auto : 0/1  該当ファイルが無いときに、推論中に作って保存するか
    precompile_dir  : .pt2 を保存する場所 (空欄なら ./cache/precompiled)
"""

# (キー, 日本語ラベル, 英語ラベル)
BACKEND_CHOICES = [
    ("auto", "自動（GPUなら Triton優先 costvol）", "Auto (Triton-first costvol on GPU)"),
    ("pytorch", "PyTorch標準（安定・Arc専用最適化なし）", "Standard PyTorch (stable, no Arc opts)"),
    ("arc", "Intel Arc専用（Triton優先・失敗時フォールバック）",
     "Intel Arc (Triton first, fallback)"),
    ("arc_inductor", "Intel Arc専用（Inductor版 costvol）",
     "Intel Arc (Inductor costvol)"),
    ("pytorch_vec", "PyTorch標準（ベクトル化 costvol）",
     "Standard PyTorch (vectorized costvol)"),
]

# プリコンパイル (モデル全体を一度だけコンパイルして .pt2 ファイルにする) 設定
PRECOMPILE_CHOICES = [
    ("off", "使わない（通常実行／必要時のみcompile）",
     "Off (no .pt2; inline compile if enabled)"),
    ("cache", "キャッシュのみ保存（.pt2は使わない）",
     "Keep compile cache only (no .pt2)"),
    ("file", ".pt2 ファイルで高速起動・実行（AOTI・推奨）",
     "Use .pt2 AOTI file (fast start, recommended)"),
]

# 旧ラベル文字列との互換用
_LEGACY_BACKEND_LABELS = {
    "自動（GPUなら Intel Arc 専用）": "auto",
    "Auto (Intel Arc on GPU)": "auto",
    "pytorch標準処理": "pytorch",
    "Standard PyTorch": "pytorch",
    "Intel Arc専用処理（Triton + torch.compile）": "arc",
    "Intel Arc (Triton + torch.compile)": "arc",
    "Intel Arc専用処理（torch.compileのみ）": "arc_inductor",
    "Intel Arc (torch.compile only)": "arc_inductor",
    "pytorch標準処理（ベクトル化）": "pytorch_vec",
    "Standard PyTorch (vectorized)": "pytorch_vec",
}

_LEGACY_PRECOMPILE_LABELS = {
    "しない（毎回その場でコンパイル）": "off",
    "Off (compile on each run)": "off",
    "キャッシュだけ残す（挙動は従来と同じ）": "cache",
    "Keep compile cache only": "cache",
    "プリコンパイル済みファイルを使う（推奨）": "file",
    "Use precompiled file (recommended)": "file",
}

# GUI 用のワンクリックプリセット
ENGINE_PRESETS = [
    {
        "id": "stable",
        "label_ja": "画質安定（推奨）",
        "label_en": "Stable quality (recommended)",
        "desc_ja": "PyTorch標準の相関計算＋AOTI(.pt2)",
        "desc_en": "Standard PyTorch costvol + AOTI (.pt2)",
        "values": {
            "backend": "pytorch",
            "arc_compile": 0,
            "arc_lowp": 0,
            "precompile": "file",
            "precompile_auto": 1,
        },
    },
    {
        "id": "speed",
        "label_ja": "速度優先（Arc実験）",
        "label_en": "Speed (Arc experimental)",
        "desc_ja": "Triton＋重みbf16/NHWC＋AOTI（暗部に差が出る場合あり）",
        "desc_en": "Triton + bf16/NHWC + AOTI (may affect dark areas)",
        "values": {
            "backend": "arc",
            "arc_compile": 0,
            "arc_lowp": 1,
            "precompile": "file",
            "precompile_auto": 1,
        },
    },
    {
        "id": "nocompile",
        "label_ja": "コンパイルなし（検証用）",
        "label_en": "No compile (debug)",
        "desc_ja": "torch.compile・AOTIともに実行しない",
        "desc_en": "Disables both torch.compile and AOTI",
        "values": {
            "backend": "pytorch",
            "arc_compile": 0,
            "arc_lowp": 0,
            "precompile": "off",
            "precompile_auto": 0,
        },
    },
]

DEFAULTS = {
    "backend": "auto",
    "arc_compile": 1,
    "arc_lowp": 1,
    "precompile": "file",
    "precompile_auto": 1,
    "precompile_dir": "",
}


def labels(lang="ja"):
    """コンボボックスに表示するラベル一覧。"""
    idx = 1 if lang == "ja" else 2
    return [c[idx] for c in BACKEND_CHOICES]


def key_for_label(label, lang="ja"):
    """表示ラベル -> キー。言語をまたいだ値・旧ラベルも解決する。"""
    for c in BACKEND_CHOICES:
        if label in (c[1], c[2]):
            return c[0]
    if label in _LEGACY_BACKEND_LABELS:
        return _LEGACY_BACKEND_LABELS[label]
    text = str(label).strip().lower()
    valid = [c[0] for c in BACKEND_CHOICES]
    if text in valid:
        return text
    return DEFAULTS["backend"]


def label_for_key(key, lang="ja"):
    """キー -> 表示ラベル (ログ出力用)。"""
    idx = 1 if lang == "ja" else 2
    for c in BACKEND_CHOICES:
        if c[0] == str(key):
            return c[idx]
    return BACKEND_CHOICES[0][idx]


def precompile_labels(lang="ja"):
    """プリコンパイル設定のコンボボックス用ラベル。"""
    idx = 1 if lang == "ja" else 2
    return [c[idx] for c in PRECOMPILE_CHOICES]


def precompile_key_for_label(label, lang="ja"):
    for c in PRECOMPILE_CHOICES:
        if label in (c[1], c[2]):
            return c[0]
    if label in _LEGACY_PRECOMPILE_LABELS:
        return _LEGACY_PRECOMPILE_LABELS[label]
    text = str(label).strip().lower()
    valid = [c[0] for c in PRECOMPILE_CHOICES]
    if text in valid:
        return text
    return DEFAULTS["precompile"]


def precompile_label_for_key(key, lang="ja"):
    idx = 1 if lang == "ja" else 2
    for c in PRECOMPILE_CHOICES:
        if c[0] == str(key):
            return c[idx]
    return PRECOMPILE_CHOICES[-1][idx]


def as_flag(value, default=1):
    """0/1, True/False, "1"/"off"/"yes"/"on" などを 0 か 1 に揃える。"""
    if value is None:
        return int(default)
    if isinstance(value, bool):
        return 1 if value else 0
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on", "y"):
        return 1
    if text in ("0", "false", "no", "off", "n", ""):
        return 0
    return int(default)


_as_flag = as_flag


def read_engine_config(config_data):
    """config辞書からエンジン起動パラメータを取り出す (無いキーは既定値)。"""
    cfg = dict(DEFAULTS)
    if isinstance(config_data, dict):
        for key in DEFAULTS:
            if key in config_data:
                cfg[key] = config_data[key]
    backend = str(cfg.get("backend", DEFAULTS["backend"])).strip().lower()
    valid = [c[0] for c in BACKEND_CHOICES]
    if backend not in valid:
        backend = DEFAULTS["backend"]
    precompile = str(cfg.get("precompile", DEFAULTS["precompile"])).strip().lower()
    aliases = {"aoti": "file", "pt2": "file", "precompile": "file",
               "diskcache": "cache", "inductor_cache": "cache"}
    precompile = aliases.get(precompile, precompile)
    if precompile not in [c[0] for c in PRECOMPILE_CHOICES]:
        precompile = DEFAULTS["precompile"]
    return {
        "backend": backend,
        "arc_compile": as_flag(cfg.get("arc_compile"), 1) == 1,
        "arc_lowp": as_flag(cfg.get("arc_lowp"), 1) == 1,
        "precompile": precompile,
        "precompile_auto": as_flag(cfg.get("precompile_auto"), 1) == 1,
        "precompile_dir": str(cfg.get("precompile_dir", "") or "").strip(),
    }


def _resolve_device_types(device_specs, detected_devices=None):
    """デバイス指定の一覧からバックエンド種別 (xpu / cuda / cpu / unknown_gpu) を求める。"""
    detected_backends = set()
    detected_known = detected_devices is not None
    if detected_known:
        items = detected_devices.values() if isinstance(detected_devices, dict) else detected_devices
        for info in items or ():
            if isinstance(info, dict):
                backend = str(info.get("backend") or "").strip().lower()
                if not backend and info.get("id"):
                    backend = str(info["id"]).split(":", 1)[0].strip().lower()
                if backend in ("xpu", "cuda"):
                    detected_backends.add(backend)

    types = []
    for raw_spec in device_specs or ():
        spec = str(raw_spec).strip().lower()
        if spec == "cpu":
            types.append("cpu")
        elif spec.startswith("xpu"):
            types.append("xpu")
        elif spec.startswith("cuda"):
            types.append("cuda")
        elif spec == "auto" or spec.startswith("default:"):
            # vip_bimvfi.py と同じ優先順 (CUDA -> XPU -> CPU)
            if "cuda" in detected_backends:
                types.append("cuda")
            elif "xpu" in detected_backends:
                types.append("xpu")
            elif detected_known:
                types.append("cpu")
            else:
                types.append("unknown_gpu")
        else:
            types.append("unknown_gpu")
    return types


def describe_effective_engine(config_data, device_specs=None, detected_devices=None, lang="ja"):
    """現在の設定と実行デバイスから、実際に有効になる機能と表示用テキストを返す。

    GUI のグレーアウト判定・1行プレビューと setting_information.py のログを
    この1関数に集約し、表示と実動作 (vip_bimvfi.py / xpu_accel.py / costvol.py)
    の食い違いを防ぐ。
    """
    ja = (lang == "ja")
    engine = read_engine_config(config_data)
    if device_specs is None:
        try:
            device_specs = read_device_config(config_data)
        except ValueError:
            device_specs = []

    dev_types = _resolve_device_types(device_specs, detected_devices=detected_devices)
    no_device = not dev_types
    all_cpu = bool(dev_types) and all(t == "cpu" for t in dev_types)
    has_xpu = "xpu" in dev_types
    has_cuda = "cuda" in dev_types
    has_unknown_gpu = "unknown_gpu" in dev_types
    has_gpu = has_xpu or has_cuda or has_unknown_gpu
    mixed_cpu_gpu = ("cpu" in dev_types) and has_gpu
    mixed_xpu_cuda = has_xpu and has_cuda

    backend = engine["backend"]
    arc_backend_requested = backend in ("arc", "arc_triton", "arc_inductor", "auto")
    arc_enabled = has_xpu and arc_backend_requested
    arc_possible = (has_xpu or has_unknown_gpu) and arc_backend_requested

    precompile = engine["precompile"]
    precompile_auto = engine["precompile_auto"]
    skip_inline_compile = (precompile == "file" and precompile_auto)

    # GUI 上で操作可能にするかどうか (未検出の自動選択時は prematurely 無効化しない)
    arc_compile_enabled = arc_possible and not skip_inline_compile
    arc_lowp_enabled = arc_possible
    precompile_dir_enabled = (precompile == "file") and has_gpu
    precompile_auto_enabled = (precompile == "file") and has_gpu

    # 実際に有効になるフラグ
    arc_compile_effective = arc_enabled and engine["arc_compile"] and not skip_inline_compile
    arc_lowp_effective = arc_enabled and engine["arc_lowp"]
    aoti_enabled = (precompile == "file") and has_gpu

    hints = []

    if no_device:
        costvol_text = "未確定" if ja else "Pending"
        weights_text = "未確定" if ja else "Pending"
        amp_text = "未確定" if ja else "Pending"
        exec_text = "デバイス未選択" if ja else "No device selected"
        summary_line = (
            "実動作: 実行デバイスを1つ以上選択してください。"
            if ja else
            "Effective: Select at least one execution device."
        )
        return {
            "engine": engine,
            "device_types": dev_types,
            "all_cpu": False,
            "has_xpu": False,
            "has_cuda": False,
            "has_unknown_gpu": False,
            "has_gpu": False,
            "arc_backend_requested": arc_backend_requested,
            "arc_enabled": False,
            "skip_inline_compile": skip_inline_compile,
            "arc_compile_enabled": False,
            "arc_lowp_enabled": False,
            "arc_compile_effective": False,
            "arc_lowp_effective": False,
            "aoti_enabled": False,
            "precompile_dir_enabled": (precompile == "file"),
            "precompile_auto_enabled": (precompile == "file"),
            "costvol_text": costvol_text,
            "weights_text": weights_text,
            "amp_text": amp_text,
            "exec_text": exec_text,
            "summary_line": summary_line,
            "hints": hints,
        }

    # --- 相関計算 (costvol) ---
    if all_cpu or backend == "pytorch":
        costvol_text = "PyTorch標準" if ja else "PyTorch standard"
    elif backend == "pytorch_vec":
        costvol_text = "PyTorch標準(ベクトル化)" if ja else "PyTorch standard (vec)"
    elif backend == "arc_inductor":
        costvol_text = "Inductor(torch.compile)"
    else:
        costvol_text = (
            "Triton優先(→Inductor→標準)" if ja else "Triton first (->Inductor->std)"
        )
    if mixed_cpu_gpu and arc_backend_requested:
        costvol_text += "/CPU:標準" if ja else "/CPU:std"

    # --- 重み / メモリ配置 ---
    if all_cpu:
        weights_text = "fp32・NCHW" if ja else "fp32 / NCHW"
    elif arc_lowp_effective:
        if mixed_xpu_cuda or mixed_cpu_gpu:
            weights_text = (
                "XPU:bf16・NHWC / 他:fp32・NCHW" if ja
                else "XPU:bf16/NHWC, other:fp32/NCHW"
            )
        else:
            weights_text = "bf16・NHWC" if ja else "bf16 / NHWC"
    elif has_unknown_gpu and not has_xpu and arc_backend_requested and engine["arc_lowp"]:
        weights_text = (
            "XPU時 bf16・NHWC（他:fp32）" if ja else "bf16/NHWC on XPU (else fp32)"
        )
    else:
        weights_text = "fp32・NCHW" if ja else "fp32 / NCHW"

    # --- 途中計算 (autocast / AMP) ---
    if all_cpu:
        amp_text = "fp32"
    elif has_xpu and not has_cuda and "cpu" not in dev_types:
        amp_text = "bf16(XPU固定)" if ja else "bf16 (fixed on XPU)"
    elif has_xpu:
        amp_text = "XPU:bf16 / 他は自動" if ja else "XPU:bf16, other:auto"
    elif has_cuda:
        amp_text = "bf16対応時bf16(他fp32)" if ja else "bf16 if supported else fp32"
    else:
        amp_text = "XPU:bf16 / CUDA:自動" if ja else "XPU:bf16 / CUDA:auto"

    # --- 実行形式 / コンパイル経路 ---
    if all_cpu:
        exec_text = "通常実行（コンパイルなし）" if ja else "Eager (no compile)"
    elif precompile == "file":
        if precompile_auto:
            if mixed_cpu_gpu:
                exec_text = (
                    "GPU:AOTI(.pt2・自動生成あり) / CPU:通常" if ja
                    else "GPU:AOTI (.pt2, auto-build) / CPU:eager"
                )
            else:
                exec_text = (
                    "AOTI(.pt2・無ければ自動生成)" if ja
                    else "AOTI (.pt2, auto-build if missing)"
                )
        elif arc_compile_effective:
            exec_text = (
                ".pt2読込（無ければ torch.compile）" if ja
                else "Load .pt2 (else torch.compile)"
            )
        elif has_unknown_gpu and arc_backend_requested and engine["arc_compile"]:
            exec_text = (
                ".pt2読込（無ければ XPU時 compile）" if ja
                else "Load .pt2 (else compile on XPU)"
            )
        elif backend == "arc_inductor":
            exec_text = (
                ".pt2読込（無ければ通常実行・costvolのみcompile）" if ja
                else "Load .pt2 (else eager; costvol compiled)"
            )
        elif arc_backend_requested:
            exec_text = (
                ".pt2読込（無ければ通常実行・Triton失敗時costvol compile）" if ja
                else "Load .pt2 (else eager; costvol may compile)"
            )
        else:
            exec_text = (
                ".pt2読込（無ければ通常実行）" if ja
                else "Load .pt2 (else eager)"
            )
    elif precompile == "cache":
        if arc_compile_effective:
            exec_text = "torch.compile（キャッシュ保存）" if ja else "torch.compile (cache saved)"
        elif has_unknown_gpu and arc_backend_requested and engine["arc_compile"]:
            exec_text = (
                "XPU時 torch.compile（キャッシュ保存）" if ja
                else "torch.compile on XPU (cache saved)"
            )
        elif backend == "arc_inductor":
            exec_text = (
                "通常実行（costvolのみcompile・キャッシュ保存）" if ja
                else "Eager (costvol compiled, cache saved)"
            )
        elif arc_backend_requested:
            exec_text = (
                "通常実行（Triton失敗時costvol compile・キャッシュ保存）" if ja
                else "Eager (costvol may compile, cache saved)"
            )
        else:
            exec_text = (
                "通常実行（コンパイルなし・キャッシュ設定のみ）" if ja
                else "Eager (no compile; cache dir only)"
            )
    else:
        if arc_compile_effective:
            exec_text = "torch.compile（毎回コンパイル）" if ja else "torch.compile (inline)"
        elif has_unknown_gpu and arc_backend_requested and engine["arc_compile"]:
            exec_text = (
                "XPU時 torch.compile（毎回コンパイル）" if ja
                else "torch.compile on XPU (inline)"
            )
        elif backend == "arc_inductor":
            exec_text = (
                "通常実行（costvolのみcompile）" if ja
                else "Eager (costvol compiled)"
            )
        elif arc_backend_requested:
            exec_text = (
                "通常実行（Triton失敗時costvol compile）" if ja
                else "Eager (costvol may compile)"
            )
        else:
            exec_text = "通常実行（コンパイルなし）" if ja else "Eager (no compile)"

    if ja:
        summary_line = (
            f"実動作: 相関計算={costvol_text} ／ 重み={weights_text} ／ "
            f"途中計算={amp_text} ／ 実行={exec_text}"
        )
    else:
        summary_line = (
            f"Effective: costvol={costvol_text} | weights={weights_text} | "
            f"AMP={amp_text} | exec={exec_text}"
        )

    # --- 条件に応じた補足ヒント ---
    if all_cpu:
        hints.append(
            "※ CPU実行のため、Arc専用オプションと .pt2 事前コンパイルは無効です。"
            if ja else
            "Note: On CPU, Arc optimizations and .pt2 precompilation are disabled."
        )
    else:
        if not arc_backend_requested:
            hints.append(
                "※ PyTorch標準系バックエンドでは Arc専用オプションは無効ですが、.pt2(AOTI) を選ぶとモデル全体が事前コンパイルされます。"
                if ja else
                "Note: Arc options are ignored on PyTorch backends, while .pt2 (AOTI) still compiles the full model."
            )
        if precompile == "file" and precompile_auto and arc_possible:
            hints.append(
                "※ .pt2 自動生成が有効なため、非AOTI用の torch.compile はスキップされ、AOTI側がコンパイルします。"
                if ja else
                "Note: With .pt2 auto-build enabled, inline torch.compile is skipped and AOTI compiles the model."
            )
        if precompile == "file" and not precompile_auto and arc_compile_effective:
            hints.append(
                "※ .pt2 が既にある場合でも初期化時に torch.compile が走る構成です（通常はオフ推奨）。"
                if ja else
                "Note: Inline torch.compile still runs at startup even when a .pt2 exists (usually keep this off)."
            )
        if has_cuda and not has_xpu and arc_backend_requested:
            hints.append(
                "※ CUDA では Arc専用オプション(重み/全体compile)は無効ですが、costvol は Triton→Inductor 経路を試みます。"
                if ja else
                "Note: On CUDA, Arc model options are ignored, but costvol still tries Triton -> Inductor."
            )
        if has_xpu:
            hints.append(
                "※ XPU では重み軽量化オフでも途中計算(autocast)の bf16 は維持されます。"
                if ja else
                "Note: On XPU, bf16 autocast remains active even when bf16 weights + NHWC is off."
            )

    return {
        "engine": engine,
        "device_types": dev_types,
        "all_cpu": all_cpu,
        "has_xpu": has_xpu,
        "has_cuda": has_cuda,
        "has_unknown_gpu": has_unknown_gpu,
        "has_gpu": has_gpu,
        "arc_backend_requested": arc_backend_requested,
        "arc_enabled": arc_enabled,
        "skip_inline_compile": skip_inline_compile,
        "arc_compile_enabled": arc_compile_enabled,
        "arc_lowp_enabled": arc_lowp_enabled,
        "arc_compile_effective": arc_compile_effective,
        "arc_lowp_effective": arc_lowp_effective,
        "aoti_enabled": aoti_enabled,
        "precompile_dir_enabled": precompile_dir_enabled,
        "precompile_auto_enabled": precompile_auto_enabled,
        "costvol_text": costvol_text,
        "weights_text": weights_text,
        "amp_text": amp_text,
        "exec_text": exec_text,
        "summary_line": summary_line,
        "hints": hints,
    }


# ---------------------------------------------------------------------------
# GPU / CPU の指定
# ---------------------------------------------------------------------------
def _device_values(value):
    """文字列・カンマ区切り・リストからデバイス指定の一覧を作る。"""
    if isinstance(value, (list, tuple)):
        values = []
        for item in value:
            values.extend(_device_values(item))
        return values
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [value]


def _normalize_device(value, legacy=False):
    """1つのデバイス指定を内部表現へ正規化する。

    内部表現は ``auto``、``cpu``、``default:N``、``xpu:N``、``cuda:N``。
    ``default:N`` は CUDA があれば CUDA、なければ XPU の N 番を使う。
    既存の ``gpu: "0"`` / ``"1"`` は、それぞれ自動GPU / CPUの意味を維持する。
    """
    if isinstance(value, bool):
        raise ValueError("gpu には bool ではなくデバイス番号を指定してください")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("GPU番号は0以上の整数を指定してください")
        if legacy and value == 1:
            return "cpu"
        if legacy and value == 0:
            return "auto"
        return f"default:{value}"

    text = str(value).strip().lower()
    if legacy and text.isdigit():
        # 旧設定は int(gpu) で解釈されていた。01 などの表記も互換性のため維持。
        number = int(text)
        if number in (0, 1):
            return "cpu" if number == 1 else "auto"
    if legacy and text in ("", "auto"):
        return "auto"
    if text in ("", "auto"):
        return "auto"
    if text == "cpu":
        return "cpu"
    if text.isdigit():
        return f"default:{int(text)}"
    if text.startswith("gpu:"):
        text = "default:" + text.split(":", 1)[1]
    for prefix in ("default:", "xpu:", "cuda:"):
        if text.startswith(prefix):
            index_text = text[len(prefix):].strip()
            if not index_text.isdigit():
                raise ValueError(f"GPU番号が不正です: {value}")
            return prefix + str(int(index_text))
    raise ValueError(
        f"デバイス指定が不正です: {value} "
        "(例: 0, 0,1, cpu, xpu:0, cuda:1)"
    )


def read_device_config(config_data):
    """config からデバイス指定の一覧を返す。

    既存形式:
        ``gpu: "0"`` -> ``["auto"]``
        ``gpu: "1"`` -> ``["cpu"]``

    新形式:
        ``gpus: [0, 1]`` / ``gpus: "0,1"`` -> ``["default:0", "default:1"]``
        ``gpu: "0,1"`` も同じ意味。``xpu:0`` / ``cuda:1`` / ``cpu`` も指定可。
        新形式では ``gpus: "1"`` は ``default:1`` (GPU番号1) で、旧 ``gpu: "1"`` の CPU とは異なります。

    複数台を指定する場合、自動選択（``auto``）は同じGPUを複数ワーカーへ割り当てる
    可能性があるため許可しません。明示的な番号を指定してください。
    """
    if not isinstance(config_data, dict):
        config_data = {}

    raw_gpus = config_data.get("gpus")
    # 空白だけの要素や入れ子の空コンテナも「指定なし」として扱い、
    # 旧 gpu 設定へフォールバックする。
    values = _device_values(raw_gpus) if raw_gpus is not None else []
    if values:
        legacy = False
    else:
        raw_gpu = config_data.get("gpu", "0")
        values = _device_values(raw_gpu)
        # リストやカンマ区切りは新形式。単一の "0" / "1" だけ旧形式を維持。
        legacy = not isinstance(raw_gpu, (list, tuple)) and "," not in str(raw_gpu)

    if not values:
        raise ValueError("少なくとも1つのデバイスを指定してください")
    specs = [_normalize_device(value, legacy=legacy) for value in values]
    if len(specs) > 1:
        if "auto" in specs:
            raise ValueError("複数GPU指定には auto を使わず、GPU番号を明示してください")
        if len(set(specs)) != len(specs):
            raise ValueError("同じデバイスが重複して指定されています")
    return specs
