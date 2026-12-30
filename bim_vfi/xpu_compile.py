# -*- coding: utf-8 -*-
"""「一度だけコンパイルして、ファイルにする」ための支援モジュール。

torch.compile は起動のたびに計算グラフを作り直します。Inductor のキャッシュ
(FX graph cache / Triton カード) を使っても、グラフ構築・最適化・キャッシュ
引き当て自体は毎回走ります。しかも既定のキャッシュ場所 /tmp は多くの Linux で
tmpfs (=RAM) なので、再起動で消え、メモリも圧迫します。

このモジュールは 2 種類の「プリコンパイル」を提供します。

  cache : Inductor のキャッシュをアプリフォルダ (./cache/torchinductor) に
          永続化するだけ。挙動は今までと同じで、2回目以降の起動が速くなる。
  file  : AOTInductor (torch.export + aoti_compile_and_package) で
          「コンパイル済みモデル + 重み」を 1 つの .pt2 ファイルにする。
          推論側は aoti_load_package() で 1秒未満で読み込む (再コンパイル無し)。

主な公開関数
    plan_for_height(h)          : アプリと同じ「ピラミッド段数」の決め方
    setup_compile_cache()       : Inductor キャッシュをディスクへ移す
    build_meta() / find_artifact() / list_artifacts() / delete_artifacts()
    compile_to_file()           : .pt2 を作る (前もって実行 = precompile)
    load_package()              : .pt2 を読み込む (検証付き)
    AotiModel                   : 既存の model(...) 呼び出し互換の_adapter
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import torch

# ----------------------------------------------------------------------
# 定数・場所
# ----------------------------------------------------------------------
ARTIFACT_FORMAT = "bip-aoti-v1"          # .pt2 の sidecar 書式バージョン
MODE_CHOICES = ("off", "cache", "file")
DEFAULT_MODE = "file"

_BIM_VFI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _BIM_VFI_DIR.parent


def normalize_mode(value) -> str:
    text = str(value or "").strip().lower()
    if text in ("", "0", "false", "no", "off", "none"):
        # "off" が明示的に指定された時だけ off。空 = 既定。
        return "off" if text in ("off", "0", "false", "no") else DEFAULT_MODE
    if text in ("1", "true", "yes", "on", "y"):
        return DEFAULT_MODE
    aliases = {"aoti": "file", "pt2": "file", "precompiled": "file",
               "diskcache": "cache", "inductor_cache": "cache"}
    text = aliases.get(text, text)
    return text if text in MODE_CHOICES else DEFAULT_MODE


def default_cache_dir() -> Path:
    return PROJECT_ROOT / "cache" / "torchinductor"


def default_artifact_dir() -> Path:
    return PROJECT_ROOT / "cache" / "precompiled"


def resolve_dir(value, fallback: Path) -> Path:
    """config のパス指定 (空欄=既定) を絶対パスに直す。"""
    text = str(value or "").strip()
    if not text:
        return Path(fallback)
    p = Path(text).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


# ----------------------------------------------------------------------
# Inductor のキャッシュ置き場をディスクへ移す
# ----------------------------------------------------------------------
def setup_compile_cache(cache_dir=None, log=None) -> str | None:
    """TORCHINDUCTOR_CACHE_DIR を (まだ設定が無ければ) ディスク向きに設定。

    既定の /tmp/torchinductor_<user> は Linux では tmpfs (=RAM) であることが
    多く、再起動で消えるうえ一時画像用のメモリと取り合いになります。
    ./cache/torchinductor に移すと、キャッシュはディスクに残ります。

    ※ この環境変数は「コンパイル開始時」に読まれるので、import 後でも間に合います。
    """
    if os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        return os.environ["TORCHINDUCTOR_CACHE_DIR"]
    target = Path(cache_dir) if cache_dir else default_cache_dir()
    if str(target).strip().lower() in ("system", "default", "tmp", "/tmp"):
        return None
    try:
        target.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # pragma: no cover
        if log:
            log(f"[compile] キャッシュフォルダを作れず、既定の場所を使います: {exc}")
        return None
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(target)
    # Inductor は Triton のカーネルキャッシュもこの下の triton/ に置く
    os.environ.setdefault("TRITON_CACHE_DIR", str(target / "triton"))
    if log:
        log(f"[compile] Inductorキャッシュをディスクに保存: {target}")
    return str(target)


def cache_usage(cache_dir=None):
    """キャッシュ使用量 (bytes, file数)。取れなければ (None, None)。"""
    target = Path(cache_dir) if cache_dir else default_cache_dir()
    if not target.exists():
        return None, None
    total, count = 0, 0
    try:
        for p in target.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                    count += 1
                except OSError:
                    pass
    except OSError:
        return None, None
    return total, count


# ----------------------------------------------------------------------
# アプリと同じ「内部処理の段数」の決め方 (vip_bimvfi と必ず同じにする)
# ----------------------------------------------------------------------
def plan_for_height(height: int):
    """(scale_factor, pyr_level) — 既存コードと同じ基準。"""
    h = int(height)
    if h >= 2160:
        return 0.25, 7
    if h >= 1080:
        return 0.5, 6
    return 1.0, 5


# ----------------------------------------------------------------------
# 整合性チェック用の指紋
# ----------------------------------------------------------------------
def code_fingerprint() -> str:
    """モデル実装 (.py) と torch バージョンの指紋。コードを変えれば別物扱い。"""
    modules_dir = _BIM_VFI_DIR / "modules"
    files = sorted(p for p in modules_dir.rglob("*.py") if "__pycache__" not in p.parts)
    h = hashlib.sha1()
    h.update(str(torch.__version__).encode())
    h.update(str(getattr(torch.version, "xpu", None)).encode())
    for p in files:
        try:
            h.update(p.name.encode())
            h.update(p.read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()[:12]


def weights_fingerprint(weight_path) -> str:
    """重みファイルの指紋 (全体は読まず、サイズ+更新時刻+前後の一部から)。"""
    p = Path(weight_path)
    try:
        st = p.stat()
    except OSError:
        return "none"
    h = hashlib.sha1()
    h.update(str(st.st_size).encode())
    h.update(str(st.st_mtime_ns).encode())
    try:
        with p.open("rb") as f:
            h.update(f.read(1 << 20))
            f.seek(max(0, st.st_size - (1 << 20)))
            h.update(f.read())
    except OSError:
        pass
    return h.hexdigest()[:12]


DTYPE_TAG = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
DTYPE_FROM_TAG = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def build_meta(*, weight_path, device, amp_dtype, weights_dtype, channels_last,
               costvol_backend, width, height, pyr_level) -> dict:
    device_name = ""
    try:
        if device.type == "xpu":
            device_name = torch.xpu.get_device_properties(device).name
        elif device.type == "cuda":
            device_name = torch.cuda.get_device_properties(device).name
    except Exception:
        pass
    return {
        "format": ARTIFACT_FORMAT,
        "torch": torch.__version__,
        "device_type": device.type,
        "device_name": device_name,
        "amp": DTYPE_TAG.get(amp_dtype, str(amp_dtype)),
        "weights": DTYPE_TAG.get(weights_dtype, "fp32"),
        "nhwc": bool(channels_last),
        "costvol": str(costvol_backend),
        "width": int(width), "height": int(height), "pyr_level": int(pyr_level),
        "weights_fp": weights_fingerprint(weight_path),
        "code_fp": code_fingerprint(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def artifact_name(meta: dict) -> str:
    safe = "".join(c if c.isalnum() else "_" for c in str(meta.get("costvol", "arc")))
    return ("bimvfi_{w}x{h}_pyr{p}_{amp}_{wq}_{cl}_{cv}_{fp}.pt2").format(
        w=meta["width"], h=meta["height"], p=meta["pyr_level"],
        amp=meta["amp"], wq=meta["weights"],
        cl="nhwc" if meta["nhwc"] else "nchw", cv=safe, fp=meta["weights_fp"])


CRITICAL_KEYS = ("format", "torch", "device_type", "device_name", "amp", "weights",
                 "nhwc", "costvol", "width", "height", "pyr_level", "weights_fp",
                 "code_fp")


def meta_matches(stored: dict, want: dict):
    """sidecar と現在の要求を突き合わせ、違う理由を (bool, 説明) で返す。"""
    for key in CRITICAL_KEYS:
        if stored.get(key) != want.get(key):
            return False, f"{key}: ファイル={stored.get(key)!r} / 現在={want.get(key)!r}"
    return True, ""


# ----------------------------------------------------------------------
# 一覧・検索・削除
# ----------------------------------------------------------------------
def sidecar(path) -> Path:
    return Path(str(path) + ".json")


def read_meta(path) -> dict | None:
    try:
        with sidecar(path).open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_meta(path, meta) -> None:
    with sidecar(path).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)


def list_artifacts(artifact_dir=None) -> list[dict]:
    target = Path(artifact_dir) if artifact_dir else default_artifact_dir()
    out = []
    if not target.exists():
        return out
    for p in sorted(target.glob("*.pt2")):
        meta = read_meta(p) or {}
        try:
            st = p.stat()
        except OSError:
            continue
        out.append({"path": str(p), "size": st.st_size, "meta": meta})
    return out


def find_artifact(artifact_dir, want: dict):
    """要求と一致する .pt2 のパス (無ければ None)。"""
    target = Path(artifact_dir) if artifact_dir else default_artifact_dir()
    name = artifact_name(want)
    path = target / name
    if path.exists():
        ok, _ = meta_matches(read_meta(path) or {}, want)
        if ok:
            return path
    # 名前は違うが中身が一致している場合 (手元でリネームされた等)
    for item in list_artifacts(target):
        ok, _ = meta_matches(item["meta"], want)
        if ok:
            return Path(item["path"])
    return None


def delete_artifacts(artifact_dir=None, log=None) -> int:
    target = Path(artifact_dir) if artifact_dir else default_artifact_dir()
    n = 0
    if not target.exists():
        return 0
    for p in list(target.glob("*")):
        if p.suffix == ".pt2" or p.suffix == ".json":
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    if log:
        log(f"[compile] プリコンパイル済みファイルを削除しました ({n} 個)")
    return n


# ----------------------------------------------------------------------
# 書き出すモデル (AOTInductor 向け)
# ----------------------------------------------------------------------
class ExportWrapper(torch.nn.Module):
    """推論に必要な入力だけに絞り、精度 (autocast) と段数をグラフに焼き込む。

    BiMVFI.forward は dis0/dis1/scale_factor 等を受け取りますが実際には使わない
    ため、ファイル化するのは (画像, 画像, 時刻) だけで十分です。
    """

    def __init__(self, model, pyr_level: int, device_type: str, amp_dtype=None):
        super().__init__()
        self.model = model
        self.pyr_level = int(pyr_level)
        self.device_type = device_type
        self.amp_dtype = amp_dtype

    def forward(self, img0, img1, time_step):
        if self.amp_dtype is not None and self.device_type in ("xpu", "cuda"):
            with torch.autocast(device_type=self.device_type, dtype=self.amp_dtype):
                out = self.model(img0=img0, img1=img1, time_step=time_step,
                                 pyr_level=self.pyr_level, scale_factor=1.0,
                                 ratio=1.0, nr_lvl_skipped=0)
        else:
            out = self.model(img0=img0, img1=img1, time_step=time_step,
                             pyr_level=self.pyr_level, scale_factor=1.0,
                             ratio=1.0, nr_lvl_skipped=0)
        return out["imgt_pred"]


def ensure_custom_ops_registered(costvol_backend: str = "arc", log=None) -> None:
    """AOTI が bip::costvol_triton を呼べるように op 登録だけ行う。

    .pt2 だけの読み込み (モデルを自作しない起動) でも、Triton の custom op は
    「スキーマ登録」が必要です。登録しないと
        RuntimeError: Could not find schema for bip::costvol_triton
    になります。
    """
    try:
        from modules.components.bim_vfi import costvol  # noqa: F401
        from modules.components.bim_vfi import costvol_triton  # noqa: F401
        try:
            costvol.set_backend(costvol_backend)
        except Exception:
            pass
    except Exception as exc:  # pragma: no cover
        if log:
            log(f"[compile] custom op の登録に失敗: {exc}")


@contextmanager
def artifact_lock(artifact_dir, artifact_name):
    """複数プロセス間の .pt2 生成を排他する。

    ロック取得後に呼び出し側で成果物を再確認し、2つめ以降のワーカーは
    新しくコンパイルせず生成済みのファイルを再利用する。
    """
    target_dir = Path(artifact_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / ("." + Path(artifact_name).name + ".lock")
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            # LK_LOCK は数秒で失敗するため、長時間の AOTI 生成でも
            # 待機し続けられるよう非ブロッキング版を再試行する。
            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def compile_heartbeat(log=None, interval=15.0,
                      message_prefix="[compile] コンパイル中・・・。"):
    """長時間のコンパイル中に、定期的に進捗ログを出す。

    ``torch.export`` や ``aoti_compile_and_package``、初回 ``torch.compile``
    は数分ブロックすることがあり、その間は呼び出し側が何も表示できず
    GUI がフリーズしたように見える。15 秒おきに経過時間付きで
    「コンパイル中・・・。」を出すことで、処理が進んでいることを
    ユーザーに伝える。``log`` が無い場合は何もせず yield する。
    """
    if not log:
        yield
        return
    stop = threading.Event()
    started = time.perf_counter()

    def _beat():
        while not stop.wait(interval):
            try:
                log(f"{message_prefix} (経過 {time.perf_counter() - started:.0f} 秒)")
            except Exception:
                pass  # ハートビート自体の失敗でコンパイルを止めない

    thread = threading.Thread(target=_beat, name="bimvfi-compile-heartbeat",
                              daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


# ----------------------------------------------------------------------
# .pt2 を作る
# ----------------------------------------------------------------------
def compile_to_file(model, device, *, weight_path, amp_dtype, weights_dtype,
                    channels_last, costvol_backend, width, height, pyr_level,
                    artifact_dir=None, example_inputs=None, log=None):
    """コンパイル済みモデルを .pt2 に保存する。

    戻り値: (path 又は None, 説明, 経過秒)
    """
    t0 = time.perf_counter()
    artifact_dir = Path(artifact_dir) if artifact_dir else default_artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    meta = build_meta(weight_path=weight_path, device=device, amp_dtype=amp_dtype,
                      weights_dtype=weights_dtype, channels_last=channels_last,
                      costvol_backend=costvol_backend, width=width, height=height,
                      pyr_level=pyr_level)
    path = artifact_dir / artifact_name(meta)

    log = log or (lambda m: None)
    log(f"[compile] プリコンパイル生成を開始: {width}x{height} pyr={pyr_level} "
        f"({meta['amp']} / weights {meta['weights']} / {'NHWC' if meta['nhwc'] else 'NCHW'})")
    log("[compile] コンパイル中・・・。(初回のみ、数分かかる場合があります)")

    if example_inputs is None:
        img0 = torch.zeros(1, 3, height, width, device=device, dtype=torch.float32)
        img1 = torch.zeros(1, 3, height, width, device=device, dtype=torch.float32)
    else:
        img0, img1 = (t.detach().clone().contiguous() for t in example_inputs[:2])
    time_step = torch.full((1, 1, 1, 1), 0.5, device=device, dtype=torch.float32)

    wrapped = ExportWrapper(model, pyr_level=pyr_level, device_type=device.type,
                           amp_dtype=amp_dtype).to(device).eval()

    # export / aoti_compile_and_package は数分ブロックするので、
    # その間は定期的に「コンパイル中・・・。」を出す。
    with compile_heartbeat(log):
        try:
            with torch.no_grad():
                exported = torch.export.export(
                    wrapped, (),
                    {"img0": img0, "img1": img1, "time_step": time_step},
                    strict=False)
        except Exception as exc:
            return None, f"torch.export に失敗: {type(exc).__name__}: {exc}", time.perf_counter() - t0

        try:
            configs = {"shape_padding": True, "aggressive_fusion": True}
            if os.environ.get("BIP_AOTI_FREEZE", "1") == "1":
                configs["freezing"] = True
            torch._inductor.aoti_compile_and_package(
                exported, package_path=str(path), inductor_configs=configs)
        except Exception as exc:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
            return None, f"aoti_compile_and_package に失敗: {type(exc).__name__}: {exc}", \
                time.perf_counter() - t0

    write_meta(path, meta)
    try:
        size_mb = path.stat().st_size / (1024 * 1024)
    except OSError:
        size_mb = 0.0
    dt = time.perf_counter() - t0
    log(f"[compile] プリコンパイル完了 {dt:.1f}s -> {path.name} ({size_mb:.1f} MB)")
    return path, "", dt


# ----------------------------------------------------------------------
# .pt2 を読む
# ----------------------------------------------------------------------
class AotiModel:
    """ファイルから読んだ推論グラフを、既存の model(...) と同じ呼び方で使えるようにする。

    精度 (autocast) とピラミッド段数はグラフに焼き込まれているため、
    dis0/dis1/scale_factor などの引数は受け取って無視します。
    """

    def __init__(self, runner, meta: dict, device):
        self.runner = runner
        self.meta = meta
        self.device = device
        self.pyr_level = int(meta.get("pyr_level", 0))

    def __call__(self, img0=None, img1=None, time_step=None, **ignored):
        out = self.runner(img0=img0.contiguous(), img1=img1.contiguous(),
                          time_step=time_step.contiguous())
        if isinstance(out, (list, tuple)):
            out = out[0]
        return {"imgt_pred": out}

    # 念のため (他コードが .to() を呼んでも何もしない)
    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self


def load_package(path, want: dict, costvol_backend="arc", log=None):
    """sidecar を検証してから .pt2 を読む。失敗理由は (runner|None, meta|None, 理由)。"""
    t0 = time.perf_counter()
    path = Path(path)
    meta = read_meta(path)
    if meta is None:
        return None, None, "sidecar (.pt2.json) が無い為、検証できません"
    ok, why = meta_matches(meta, want)
    if not ok:
        return None, meta, f"設定が現在の環境と違います ({why})"

    ensure_custom_ops_registered(costvol_backend, log=log)
    try:
        runner = torch._inductor.aoti_load_package(str(path))
    except Exception as exc:
        return None, meta, f"aoti_load_package に失敗: {type(exc).__name__}: {exc}"
    dt = time.perf_counter() - t0
    if log:
        log(f"[compile] プリコンパイル済みモデルを読み込み {dt:.2f}s "
            f"({path.name}, {path.stat().st_size / (1024 * 1024):.1f} MB)")
    return runner, meta, ""


def describe_artifact_dir(artifact_dir=None, lang="ja") -> str:
    items = list_artifacts(artifact_dir)
    ja = (lang == "ja")
    if not items:
        if ja:
            return "[compile] プリコンパイル済みファイルはまだありません"
        return "[compile] no precompiled files yet"

    header = (
        f"プリコンパイル済みファイル {len(items)} 件:" if ja
        else f"Precompiled files ({len(items)}):"
    )
    lines = [header]
    for item in items:
        m = item["meta"]
        cv = m.get("costvol", "?")
        dev = m.get("device_name", "")
        dev_part = f" device={dev}" if dev else ""
        size_mb = item["size"] / (1024 * 1024)
        created_label = "作成" if ja else "created"
        lines.append(
            f"  {os.path.basename(item['path'])}  "
            f"{m.get('width', '?')}x{m.get('height', '?')} pyr={m.get('pyr_level', '?')} "
            f"amp={m.get('amp', '?')} weights={m.get('weights', '?')} "
            f"{'NHWC' if m.get('nhwc') else 'NCHW'} costvol={cv}{dev_part} "
            f"{size_mb:.1f}MB {created_label}:{m.get('created', '?')}"
        )
    return "\n".join(lines)
