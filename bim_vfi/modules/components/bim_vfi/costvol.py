# -*- coding: utf-8 -*-
"""cost volume (相関体積) のバックエンド切替付き実装。

定義:
    out[b, dy*K+dx, y, x] = sum_c f0[b,c,y,x] * f1[b,c,y+dy-P, x+dx-P]   (P=K//2)

BiMFN の中で K=9 -> 81チャネル、チャネル数 C=feat_channels*4(=128)、
ピラミッドレベルごとに2回 (volume0 / volume1) 呼ばれる。
ここは「1画素あたり C*K*K 回の積和」だけの単純演算なのに、標準PyTorch実装は
81回のカーネル起動 + 中間テンソルのメモリ往復 + cat を行うため、
Intel Arc では処理時間の大きな割合を占める。

バックエンド:
    pytorch        : 標準PyTorch (元の実装そのまま・比較用ベースライン)
    pytorch_vec    : 標準PyTorchのままベクトル化 (as_strided で9シフト一括)
    arc            : Intel Arc 専用 (Triton fused kernel -> inductor -> vec)
    arc_triton     : Intel Arc 専用 Triton kernel を強制
    arc_inductor   : torch.compile(Inductor/Triton) で生成された XPU kernel
    auto           : デバイスを見て最適な物を選ぶ (XPUなら arc)

GUI の「処理バックエンド」設定 (config の "backend") から
`costvol_func.set_backend(...)` を呼んで切り替える。
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# 実装群
# ----------------------------------------------------------------------


def _costvol_pytorch(tenOne: torch.Tensor, tenTwo: torch.Tensor,
                     intKernelSize: int) -> torch.Tensor:
    """標準PyTorch実装 (元コードそのまま)。比較用の基準値。"""
    pad = intKernelSize // 2
    tenTwo_padded = F.pad(tenTwo, (pad, pad, pad, pad), mode='constant', value=0.0)

    cost_list = []
    H, W = tenOne.shape[2], tenOne.shape[3]

    for dy in range(intKernelSize):
        for dx in range(intKernelSize):
            shifted = tenTwo_padded[:, :, dy:dy + H, dx:dx + W]
            cost = (tenOne * shifted).sum(dim=1, keepdim=True)
            cost_list.append(cost)

    return torch.cat(cost_list, dim=1)


def _costvol_pytorch_vec(tenOne: torch.Tensor, tenTwo: torch.Tensor,
                         intKernelSize: int) -> torch.Tensor:
    """標準PyTorchのままベクトル化した実装。

    F.pad 済みの f1 を `as_strided` で
        [N, C, K(dx方向, stride=1), H, W]
    という「重なり合うビュー」として読み、dx 方向の 9 シフトを 1 演算にまとめる。
    さらに channel 方向をチャンク分割して一時メモリを抑える。
    カーネル起動回数は 81x2+1 回 -> 約 2*K*(チャンク数)+K 回に減る。
    """
    K = int(intKernelSize)
    pad = K // 2
    N, C, H, W = tenOne.shape

    tenOne = tenOne.contiguous()
    padded = F.pad(tenTwo.contiguous(), (pad, pad, pad, pad),
                   mode='constant', value=0.0)
    Hp, Wp = H + 2 * pad, W + 2 * pad

    # 一時テンソル [N, chunk, K, H, W] の上限 (既定 384MB)
    budget_bytes = int(os.environ.get("BIP_COSTVOL_VEC_BUDGET_MB", "384")) * 1024 * 1024
    per_c = max(1, N * K * H * W) * tenOne.element_size()
    step = max(1, min(C, budget_bytes // per_c))

    out = torch.empty((N, K * K, H, W), device=tenOne.device, dtype=tenOne.dtype)
    base_off = padded.storage_offset()

    for dy in range(K):
        # view[b, c, dx, y, x] == padded[b, c, y+dy, x+dx]
        view = padded.as_strided(
            (N, C, K, H, W),
            (C * Hp * Wp, Hp * Wp, 1, Wp, 1),
            base_off + dy * Wp,
        )
        dst = out[:, dy * K:(dy + 1) * K]
        first = True
        for c0 in range(0, C, step):
            c1 = min(C, c0 + step)
            part = (tenOne[:, c0:c1].unsqueeze(2)
                    * view[:, c0:c1]).sum(dim=1)
            if first:
                dst.copy_(part)
                first = False
            else:
                dst.add_(part)

    return out


_compiled_cache: dict = {}


def _costvol_inductor_fn(intKernelSize: int):
    """Inductor で融合させる関数 (kernel_size ごとに1回だけコンパイル)。"""
    fn = _compiled_cache.get(intKernelSize)
    if fn is None:
        def graph(tenOne, tenTwo, _k=intKernelSize):
            pad = _k // 2
            tenTwo_padded = F.pad(tenTwo, (pad, pad, pad, pad),
                                  mode='constant', value=0.0)
            H, W = tenOne.shape[2], tenOne.shape[3]
            cost_list = []
            for dy in range(_k):
                for dx in range(_k):
                    shifted = tenTwo_padded[:, :, dy:dy + H, dx:dx + W]
                    cost_list.append((tenOne * shifted).sum(dim=1, keepdim=True))
            return torch.cat(cost_list, dim=1)

        try:
            fn = torch.compile(graph, fullgraph=True, dynamic=False)
        except TypeError:      # 古い torch で dynamic= が無い場合
            fn = torch.compile(graph, fullgraph=True)
        _compiled_cache[intKernelSize] = fn
    return fn


def _costvol_arc_inductor(tenOne: torch.Tensor, tenTwo: torch.Tensor,
                          intKernelSize: int) -> torch.Tensor:
    return _costvol_inductor_fn(intKernelSize)(tenOne, tenTwo)


# ----------------------------------------------------------------------
# バックエンド管理
# ----------------------------------------------------------------------

BACKEND_CHOICES = ("auto", "pytorch", "pytorch_vec", "arc",
                   "arc_triton", "arc_inductor")

_state = {
    "requested": "auto",
    "resolved": None,       # 実際に使われたバックエンド (ログ用)
    "triton_ok": None,      # None=未試行 / False=失敗済み
    "inductor_ok": None,
    "verbose": os.environ.get("BIP_VERBOSE", "0") == "1",
}


def set_backend(name, verbose=None):
    """GUI/config から呼ぶ。不正な名前なら "auto" に落ちる。"""
    name = str(name or "auto").strip().lower()
    aliases = {
        "": "auto",
        "standard": "pytorch",
        "eager": "pytorch",
        "default": "pytorch",
        "vec": "pytorch_vec",
        "vectorized": "pytorch_vec",
        "intel": "arc",
        "arc": "arc",
        "xpu": "arc",
        "triton": "arc_triton",
        "inductor": "arc_inductor",
        "compile": "arc_inductor",
    }
    name = aliases.get(name, name)
    if name not in BACKEND_CHOICES:
        name = "auto"
    _state["requested"] = name
    _state["resolved"] = None
    if verbose is not None:
        _state["verbose"] = bool(verbose)
    return name


def get_backend() -> str:
    return _state["requested"]


def active_backend() -> str:
    return _state["resolved"] or _state["requested"]


def _log(msg: str):
    if _state["verbose"]:
        print(msg)


class costvol_func:
    """呼び出し口 (既存コードとの互換: costvol_func.apply(f0, f1, k))"""

    @staticmethod
    def apply(tenOne, tenTwo, intKernelSize):
        requested = _state["requested"]
        dev_type = tenOne.device.type

        # --- 明示指定: 標準PyTorch系 ---
        if requested == "pytorch":
            _state["resolved"] = "pytorch"
            return _costvol_pytorch(tenOne, tenTwo, intKernelSize)
        if requested == "pytorch_vec":
            _state["resolved"] = "pytorch_vec"
            return _costvol_pytorch_vec(tenOne, tenTwo, intKernelSize)

        # --- Intel Arc 専用系 ---
        if requested in ("arc", "arc_triton", "arc_inductor", "auto"):
            if dev_type == "cpu":
                # CPU では as_strided 版は遅くなることが多いので標準実装を使う
                _state["resolved"] = "pytorch"
                return _costvol_pytorch(tenOne, tenTwo, intKernelSize)

            if requested in ("arc", "auto", "arc_triton") and _state["triton_ok"] is not False:
                try:
                    from .costvol_triton import costvol_triton, TRITON_AVAILABLE
                    if TRITON_AVAILABLE:
                        out = costvol_triton(tenOne, tenTwo, intKernelSize,
                                             verbose=_state["verbose"])
                        _state["triton_ok"] = True
                        _state["resolved"] = "arc_triton"
                        return out
                    _state["triton_ok"] = False
                except Exception as exc:  # noqa: BLE001
                    _state["triton_ok"] = False
                    _log(f"[costvol] Triton経路に失敗、代替へ降ります: {exc}")

            if requested in ("arc", "auto", "arc_inductor") and _state["inductor_ok"] is not False:
                try:
                    out = _costvol_arc_inductor(tenOne, tenTwo, intKernelSize)
                    _state["inductor_ok"] = True
                    _state["resolved"] = "arc_inductor"
                    return out
                except Exception as exc:  # noqa: BLE001
                    _state["inductor_ok"] = False
                    _log(f"[costvol] torch.compile経路に失敗、代替へ降ります: {exc}")

            # どれも使えなければ標準PyTorch (最も安全) に戻る
            _state["resolved"] = "pytorch"
            return _costvol_pytorch(tenOne, tenTwo, intKernelSize)

        # 念のため
        _state["resolved"] = "pytorch"
        return _costvol_pytorch(tenOne, tenTwo, intKernelSize)
