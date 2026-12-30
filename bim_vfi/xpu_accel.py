# -*- coding: utf-8 -*-
"""Intel Arc (XPU) 向けの高速化ユーティリティ。

docs/ に集めた資料 (torch.xpu / torch.compile / inductor / triton) を元に、
BiM-VFI を Intel Arc で動かす際に効く設定だけをまとめてある。

主な内容
    setup_environment()      : Level Zero / oneAPI 系の環境変数を早期に設定
    pick_xpu_device()        : 内蔵GPUではなく Arc (ディスクリート) を選ぶ
    describe_devices()       : 認識された GPU 一覧 (ログ用)
    pick_autocast_dtype()    : bf16 が使えるかの判定
    configure_inductor()     : torch._inductor.config の XPU 向け調整
    prepare_model()          : 重みdtype / channels_last / torch.compile 適用
    smoke_test()             : 実画像の前に小さな前向き伝播で動作確認
    sync() / empty_cache()   : デバイス種別を吸収する同期・キャッシュ解放
"""

from __future__ import annotations

import os
import sys

import torch


# ----------------------------------------------------------------------
# 環境変数 (torch が XPU コンテキストを作る前に設定する必要がある)
# ----------------------------------------------------------------------
def setup_environment(log=None):
    """Intel GPU 周りの環境変数を「まだ設定されていなければ」設定する。

    SYCL_CACHE_PERSISTENT : カーネルコンパイル結果をディスクに cache。
                            2回目以降の起動が大幅に速くなる。
    ZES_ENABLE_SYSMAN     : Level Zero Sysman を有効化。
                            torch.xpu のメモリ統計・デバイス選定に必要。
    """
    changed = []
    for key, val in (("SYCL_CACHE_PERSISTENT", "1"),
                     ("ZES_ENABLE_SYSMAN", "1")):
        if key not in os.environ:
            os.environ[key] = val
            changed.append(f"{key}={val}")
    if changed and log:
        log("環境変数を設定: " + ", ".join(changed))
    return changed


def xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


# ----------------------------------------------------------------------
# デバイス選択
# ----------------------------------------------------------------------
def pick_xpu_device(prefer_discrete: bool = True, log=None):
    """Arc A770 のようなディスクリートGPUを優先して torch.device を返す。

    iGPU (Core Ultra 内蔵 Xe) と dGPU (Arc) が両方見える環境で、
    torch.xpu は 0 番に iGPU を置くことがあるため、
    プロパティを見て明示的に選び直す。
    """
    n = torch.xpu.device_count()
    if n == 0:
        return None

    best_idx, best_score = 0, -1
    for i in range(n):
        try:
            p = torch.xpu.get_device_properties(i)
        except Exception:
            continue
        integrated = bool(getattr(p, "is_integrated_gpu", False))
        mem = int(getattr(p, "total_memory", 0))
        eu = int(getattr(p, "gpu_eu_count", 0) or getattr(p, "max_compute_units", 0))
        score = (0 if (prefer_discrete and integrated) else 1000) + mem + eu
        if score > best_score:
            best_score, best_idx = score, i

    try:
        torch.xpu.set_device(best_idx)
    except Exception as exc:  # pragma: no cover
        if log:
            log(f"set_device({best_idx}) に失敗: {exc}")

    if log:
        try:
            p = torch.xpu.get_device_properties(best_idx)
            log(f"XPUデバイスを選択: [{best_idx}] {p.name} "
                f"(EU={getattr(p, 'gpu_eu_count', '?')}, "
                f"VRAM={int(getattr(p, 'total_memory', 0)) // (1024 * 1024)}MB, "
                f"内蔵={bool(getattr(p, 'is_integrated_gpu', False))})")
        except Exception:
            log(f"XPUデバイスを選択: [{best_idx}]")
    return torch.device("xpu", best_idx)


def select_xpu_device(index, log=None):
    """指定したXPU番号を現在のスレッドのデバイスにする。

    ``pick_xpu_device`` は自動で最適な1台を選ぶための関数です。マルチGPU
    ワーカーでは番号を固定してからモデルを初期化するために使います。
    """
    if not xpu_available():
        raise RuntimeError("PyTorch XPU が利用できません")
    index = int(index)
    count = torch.xpu.device_count()
    if index < 0 or index >= count:
        raise ValueError(f"XPU番号 {index} は範囲外です (利用可能: 0..{count - 1})")
    torch.xpu.set_device(index)
    if log:
        try:
            props = torch.xpu.get_device_properties(index)
            log(f"XPUデバイスを選択: [{index}] {props.name}")
        except Exception:
            log(f"XPUデバイスを選択: [{index}]")
    return torch.device("xpu", index)


def select_cuda_device(index, log=None):
    """指定したCUDA番号を現在のスレッドのデバイスにする。"""
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA が利用できません")
    index = int(index)
    count = torch.cuda.device_count()
    if index < 0 or index >= count:
        raise ValueError(f"CUDA番号 {index} は範囲外です (利用可能: 0..{count - 1})")
    torch.cuda.set_device(index)
    if log:
        log(f"CUDAデバイスを選択: [{index}] {torch.cuda.get_device_name(index)}")
    return torch.device("cuda", index)


def describe_devices(log):
    try:
        for i in range(torch.xpu.device_count()):
            p = torch.xpu.get_device_properties(i)
            log(f"  XPU[{i}] {p.name}")
    except Exception:
        pass


# ----------------------------------------------------------------------
# 精度 / Inductor 設定
# ----------------------------------------------------------------------
def bf16_supported(device) -> bool:
    """そのデバイスで bfloat16 の演算が使えるかを実地で確認する。"""
    try:
        a = torch.ones(4, 4, device=device, dtype=torch.bfloat16)
        b = torch.mm(a, a)
        torch.nn.functional.conv2d(
            torch.ones(1, 1, 8, 8, device=device, dtype=torch.bfloat16),
            torch.ones(1, 1, 3, 3, device=device, dtype=torch.bfloat16))
        torch.cuda.synchronize(device) if device.type == "cuda" else _sync(device)
        return bool(torch.isfinite(b).all())
    except Exception:
        return False


def pick_autocast_dtype(device, log=None):
    if device.type in ("xpu", "cuda"):
        if device.type == "xpu" or _cuda_bf16_ok(device):
            if log:
                log("自動混合精度(AMP): bfloat16 "
                    "(Intel Arc は bf16 がネイティブサポート)")
            return torch.bfloat16
    if log:
        log("自動混合精度(AMP): float32")
    return torch.float32


def _cuda_bf16_ok(device):
    try:
        return torch.cuda.is_bf16_supported()
    except Exception:
        return False


def configure_inductor(compile_mode: str = "default", log=None):
    """torch._inductor.config を XPU 推論向けに調整する。

    docs/docs_inductor_config.txt にある通り inductor には `xpu` サブconfigが
    あり、さらに以下の汎用オプションが効く:
        aggressive_fusion : 融合を積極化 (elementwise 連鎖の削減)
        freezing          : 推論専用なので重みを定数畳み込み (env で切替)
        triton.cudagraphs : XPU graph による起動オーバーヘッド低減 (env)
    失敗しても処理は止めない。
    """
    try:
        import torch._inductor.config as ic
    except Exception as exc:  # pragma: no cover
        if log:
            log(f"inductor config をスキップ: {exc}")
        return

    applied = []
    try:
        ic.aggressive_fusion = True
        applied.append("aggressive_fusion=True")
    except Exception:
        pass
    try:
        # 推論専用モデルなので weight fold が有効。既定は安全側で OFF。
        if os.environ.get("BIP_INDUCTOR_FREEZE", "0") == "1":
            ic.freezing = True
            applied.append("freezing=True")
    except Exception:
        pass
    try:
        if os.environ.get("BIP_INDUCTOR_CUDAGRAPHS", "0") == "1":
            ic.triton.cudagraphs = True
            applied.append("triton.cudagraphs=True")
    except Exception:
        pass
    try:
        # 形状が pyramid で複数現れるので、変数形状で再コンパイルを避ける
        ic.shape_padding = True
        applied.append("shape_padding=True")
    except Exception:
        pass

    if log and applied:
        log("inductor設定: " + ", ".join(applied))


def prepare_model(model, device, weights_dtype=None, channels_last=False,
                  compile_mode=None, log=None):
    """モデルに Arc 向け最適化を適用して (model, info) を返す。

    weights_dtype   : None=fp32のまま(autocastのみ) / torch.bfloat16 等
    channels_last   : NHWC メモリ形式 (Arc の conv で効くことが多い)
    compile_mode    : None=無効 / "default" / "reduce-overhead" 等
    """
    info = {"weights_dtype": None, "channels_last": False, "compiled": False}

    if weights_dtype is not None:
        try:
            model.to(weights_dtype)
            info["weights_dtype"] = weights_dtype
            if log:
                log(f"モデル重みを {weights_dtype} に変換 "
                    "(conv ごとに fp32->bf16 変換を繰り返すのを回避)")
        except Exception as exc:
            if log:
                log(f"重み変換に失敗: {exc}")

    if channels_last:
        try:
            model.to(memory_format=torch.channels_last)
            info["channels_last"] = True
            if log:
                log("メモリ形式を channels_last (NHWC) に変更")
        except Exception as exc:
            if log:
                log(f"channels_last 変換に失敗: {exc}")

    if compile_mode:
        configure_inductor(compile_mode, log=log)
        try:
            try:
                model = torch.compile(model, mode=compile_mode, dynamic=False)
            except TypeError:  # 古い torch
                model = torch.compile(model)
            info["compiled"] = True
            if log:
                log(f"torch.compile(mode={compile_mode}) を適用 "
                    "(初回実行時にコンパイルで数十秒かかることがあります)")
        except Exception as exc:
            if log:
                log(f"torch.compile に失敗: {exc}")

    return model, info


# ----------------------------------------------------------------------
# 動作確認 (実際の画像列を出す前にスタック全体を試す)
# ----------------------------------------------------------------------
def smoke_test(model, device, log=None, size=96, pyr_level=3,
               dtype=torch.float32):
    """小さな入力 for 1 回前向き伝播。例外を返さず (ok, msg) で返す。

    実際の推論と同じく fp32 入力 + autocast(dtype) で走らせる。
    """
    # torch.compile 済みモデルでは初回 forward がコンパイルで数十秒
    # ブロックするので、その間も「ただいまコンパイル中・・・。」を出す。
    # (xpu_compile はこちらを import しないため循環 import にはならない)
    try:
        import xpu_compile as _xpu_compile
        _heartbeat = _xpu_compile.compile_heartbeat(log)
    except Exception:
        from contextlib import nullcontext
        _heartbeat = nullcontext()
    with _heartbeat:
        try:
            return _smoke_test_forward(model, device, log, size, pyr_level, dtype)
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"


def _smoke_test_forward(model, device, log=None, size=96, pyr_level=3,
                        dtype=torch.float32):
    """smoke_test の forward 本体 (ハートビート外し用に分離)。"""
    try:
        h = w = size
        img0 = torch.rand(1, 3, h, w, device=device, dtype=torch.float32)
        img1 = torch.rand(1, 3, h, w, device=device, dtype=torch.float32)
        ts = torch.full((1, 1, 1, 1), 0.5, device=device, dtype=torch.float32)
        dis0 = torch.full((1, 1, h, w), 0.5, device=device, dtype=torch.float32)
        dis1 = 1 - dis0
        with torch.no_grad():
            if dtype != torch.float32 and device.type in ("xpu", "cuda"):
                with torch.autocast(device_type=device.type, dtype=dtype):
                    out = model(img0=img0, img1=img1, time_step=ts, dis0=dis0,
                                dis1=dis1, scale_factor=1.0, ratio=1.0,
                                pyr_level=pyr_level, nr_lvl_skipped=0)
            else:
                out = model(img0=img0, img1=img1, time_step=ts, dis0=dis0,
                            dis1=dis1, scale_factor=1.0, ratio=1.0,
                            pyr_level=pyr_level, nr_lvl_skipped=0)
        pred = out["imgt_pred"]
        _sync(device)
        ok = bool(torch.isfinite(pred).all())
        return ok, ("ok" if ok else "output contains NaN/Inf")
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


# ----------------------------------------------------------------------
# 同期 / メモリ管理
# ----------------------------------------------------------------------
def _sync(device):
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def sync(device):
    _sync(device)


def empty_cache(device):
    try:
        if device.type == "xpu":
            torch.xpu.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass


def memory_used(device):
    """VRAM 使用量 (bytes)。取れない環境なら None。"""
    try:
        if device.type == "xpu":
            try:
                return int(torch.xpu.device_memory_used(device))
            except Exception:
                return int(torch.xpu.memory_reserved(device))
        if device.type == "cuda":
            return int(torch.cuda.memory_reserved(device))
    except Exception:
        return None
    return None


def maybe_empty_cache(device, limit_bytes=None, log=None, tag=""):
    """VRAM が膨らみすぎたときだけキャッシュを捨てる。"""
    if limit_bytes is None:
        return False
    used = memory_used(device)
    if used is None or used < limit_bytes:
        return False
    empty_cache(device)
    if log:
        log(f"[mem] {tag} 使用量 {used // (1024*1024)}MB -> empty_cache()")
    return True
