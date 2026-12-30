# -*- coding: utf-8 -*-
"""Intel Arc (XPU) 専用の Triton fused cost-volume kernel.

cost volume (相関体積) の定義:

    out[b, dy*K+dx, y, x] = sum_c f0[b, c, y, x] * f1[b, c, y+dy-P, x+dx-P]
    (P = K // 2, 範囲外は 0 パディング)

標準PyTorch実装 (costvol.py の "pytorch" バックエンド) は
「K*K 回の (掛け算 -> channel総和) -> cat」となり、

  * K*K 回のカーネル起動
  * 中間テンソル (C*H*W) の書き出し / 読み戻し
  * F.pad による丸ごと1コピー

が発生するため、Arc ではメモリ帯域と起動オーバーヘッドが支配的になる。

このモジュールの Triton カーネルは

  * パディング用のコピーを一切作らない (境界はロードマスクで 0 埋め)
  * channel 総和をレジスタ内で完結させ、中間テンソルを一切メモリに書かない
  * 出力 (K*K 枚) を 1 本のテンソルへ直接書き込み cat を回避する
  * grid の最速次元を「シフト番号 dy*K+dx」にすることで、同じ空間タイルを
    読む 81 個のプログラムが隣接して発行され、Arc の L2 (A770 で 16MB) に
    載った f1 / f0 タイルを再利用させる

という形で、DRAM への往復をほぼ「入力2枚 + 出力1枚」分だけに抑える。
"""

from __future__ import annotations

import os

import torch

try:  # triton_xpu / triton が無い環境でも fall back できるようにする
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    _VERBOSE = os.environ.get("BIP_VERBOSE", "0") == "1"

    # ------------------------------------------------------------------
    # 1 program = 1 出力チャネル(dy*K+dx) x 1 空間タイル(BLOCK_H x BLOCK_W)
    # channel 方向だけブロックに切ってレジスタに積む。
    # ------------------------------------------------------------------
    @triton.jit
    def _costvol_fwd_kernel(
        f0_ptr,           # [N, C, H, W] (contiguous)
        f1_ptr,           # [N, C, H, W] (contiguous, パディングなし)
        out_ptr,          # [N, K*K, H, W]
        C, H, W, NUM_W,
        stride_nb,        # N 方向の stride (= C*H*W)
        stride_cb,        # C 方向の stride (= H*W)
        stride_ob,        # out の N 方向 stride (= K*K*H*W)
        stride_oc,        # out の channel 方向 stride (= H*W)
        P: tl.constexpr,
        K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        EVEN_C: tl.constexpr,
        EVEN_HW: tl.constexpr,
    ):
        # grid = (K*K, NUM_W*NUM_H, N)   ※Triton の grid は3次元まで
        # program_id(0) が最も速く変わる -> 同じ空間タイルの 81 シフトが隣り合う
        pid_s = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        pid_w = pid_t % NUM_W
        pid_h = pid_t // NUM_W

        dy = pid_s // K
        dx = pid_s % K

        oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

        # f1 を読む座標 (パディング境界はここで mask に焼き込む)
        sh = oh + (dy - P)
        sw = ow + (dx - P)
        sh_min = pid_h * BLOCK_H + (dy - P)
        sh_max = pid_h * BLOCK_H + BLOCK_H - 1 + (dy - P)
        sw_min = pid_w * BLOCK_W + (dx - P)
        sw_max = pid_w * BLOCK_W + BLOCK_W - 1 + (dx - P)

        f0_base = f0_ptr + pid_b * stride_nb
        f1_base = f1_ptr + pid_b * stride_nb
        out_base = out_ptr + pid_b * stride_ob + pid_s * stride_oc

        acc = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32)

        p0 = (f0_base
              + oh[None, :, None] * W
              + ow[None, None, :])
        p1 = (f1_base
              + sh[None, :, None] * W
              + sw[None, None, :])

        # f1 はシフトして読むため、タイルが画像の内外どちらにあっても
        # 境界チェックが必須 (EVEN_HW とは別物なので常に mask を作る)
        m_f1 = (sh >= 0)[None, :, None] & (sw >= 0)[None, None, :] \
            & (sh < H)[None, :, None] & (sw < W)[None, None, :]
        # 内部タイルなら mask を捨てて素のロードに切り替える (大半のタイル)
        interior = (sh_min >= 0) & (sw_min >= 0) & (sh_max < H) & (sw_max < W)

        if not EVEN_HW:
            m_hw = (oh < H)[:, None] & (ow < W)[None, :]

        for c0 in range(0, C, BLOCK_C):
            oc = c0 + tl.arange(0, BLOCK_C)
            q0 = p0 + oc[:, None, None] * stride_cb
            q1 = p1 + oc[:, None, None] * stride_cb

            if EVEN_C:
                if EVEN_HW:
                    t0 = tl.load(q0)
                else:
                    t0 = tl.load(q0, mask=m_hw[None, :, :], other=0.0)
                if interior:
                    t1 = tl.load(q1)
                else:
                    t1 = tl.load(q1, mask=m_f1, other=0.0)
            else:
                m_c = (oc < C)[:, None, None]
                if EVEN_HW:
                    t0 = tl.load(q0, mask=m_c, other=0.0)
                else:
                    t0 = tl.load(q0, mask=m_c & m_hw[None, :, :], other=0.0)
                if interior:
                    t1 = tl.load(q1, mask=m_c, other=0.0)
                else:
                    t1 = tl.load(q1, mask=m_c & m_f1, other=0.0)

            # fp32 で累乗算 (bf16 入力の丸め誤差を抑える)
            acc += tl.sum(t0.to(tl.float32) * t1.to(tl.float32), axis=0)

        if EVEN_HW:
            tl.store(out_base + oh[:, None] * W + ow[None, :],
                     acc.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_base + oh[:, None] * W + ow[None, :],
                     acc.to(out_ptr.dtype.element_ty), mask=m_hw)

    # ------------------------------------------------------------------
    # ブロックサイズの選択
    #   BIP_COSTVOL_CONFIG で固定できる (例: "32,2,64,8,2")
    #   未指定なら形状ごとに数候補を自動で計測して選ぶ (1回だけ)
    # ------------------------------------------------------------------
    _ENV_CONFIG = os.environ.get("BIP_COSTVOL_CONFIG", "").strip()

    def _fixed_config():
        if not _ENV_CONFIG:
            return None
        try:
            bc, bh, bw, warps, stages = [int(v) for v in _ENV_CONFIG.replace(" ", "").split(",")]
            return dict(BLOCK_C=bc, BLOCK_H=bh, BLOCK_W=bw,
                        num_warps=warps, num_stages=stages)
        except Exception:
            return None

    def _candidate_configs(C, H, W):
        fixed = _fixed_config()
        if fixed is not None:
            return [fixed]
        cands = [
            dict(BLOCK_C=32, BLOCK_H=2, BLOCK_W=64, num_warps=8, num_stages=2),
            dict(BLOCK_C=32, BLOCK_H=4, BLOCK_W=32, num_warps=8, num_stages=2),
            dict(BLOCK_C=64, BLOCK_H=1, BLOCK_W=64, num_warps=8, num_stages=2),
            dict(BLOCK_C=16, BLOCK_H=4, BLOCK_W=64, num_warps=4, num_stages=3),
            dict(BLOCK_C=128, BLOCK_H=1, BLOCK_W=32, num_warps=4, num_stages=2),
        ]
        # C より大きい channel ブロックは無意味なので落とす
        out = []
        for c in cands:
            if c["BLOCK_C"] > max(1, C):
                continue
            if c["BLOCK_W"] > 2 * max(16, W):
                continue
            out.append(c)
        return out or [dict(BLOCK_C=min(32, C), BLOCK_H=2, BLOCK_W=32,
                            num_warps=4, num_stages=2)]

    _TUNED = {}

    def _heuristic_config(C, H, W):
        """torch.compile 中等の「計測できない場面」で使う既定値。"""
        bw = 64 if W >= 64 else 32
        bh = 2 if H >= 8 else 1
        bc = 32 if C >= 32 else 16
        return dict(BLOCK_C=bc, BLOCK_H=bh, BLOCK_W=bw, num_warps=8, num_stages=2)

    def _is_compiling():
        try:
            import torch.compiler as _c
            return _c.is_compiling()
        except Exception:
            try:
                import torch._dynamo as _d
                return _d.is_compiling()
            except Exception:
                return False

    def _get_config(f0, K, verbose=False):
        C, H, W = f0.shape[1], f0.shape[2], f0.shape[3]
        key = (tuple(f0.shape), f0.dtype, K)
        cfg = _TUNED.get(key)
        if cfg is not None:
            return cfg
        if _is_compiling():
            # グラフ捕捉中は同期・計測ができないので既定値を使う
            return _heuristic_config(C, H, W)
        cfgs = _candidate_configs(C, H, W)
        if len(cfgs) == 1:
            cfg = cfgs[0]
        else:
            out = torch.empty((f0.shape[0], K * K, H, W),
                              device=f0.device, dtype=f0.dtype)
            cfg = _tune(f0, f0, out, K, cfgs, verbose=verbose)
        _TUNED[key] = cfg
        return cfg

    def _tune(f0, f1, out, K, cfg_list, verbose=False):
        """形状ごとに1度だけ、実際に走らせて最速のブロック構成を選ぶ。"""
        configs = cfg_list
        if len(configs) == 1:
            return configs[0]

        # 短めのウォームアップ+計測 (GPU を占有しすぎないよう回数は小さくする)
        reps = int(os.environ.get("BIP_COSTVOL_TUNE_REPS", "5"))
        best_time, best_cfg = None, None
        for cfg in configs:
            try:
                _launch(f0, f1, out, K, cfg)
                _sync(f0.device)
                start, end = _make_events(f0.device)
                start.record()
                for _ in range(reps):
                    _launch(f0, f1, out, K, cfg)
                end.record()
                end.synchronize()
                dt = start.elapsed_time(end) / reps
            except Exception as exc:  # OutOfResources などは単に候補から外す
                if verbose:
                    print(f"[costvol/triton] config {cfg} をスキップ: {exc}")
                continue
            if best_time is None or dt < best_time:
                best_time, best_cfg = dt, cfg
            if verbose:
                print(f"[costvol/triton] {cfg} -> {dt:.3f} ms")

        if best_cfg is None:
            raise RuntimeError("no usable triton config")
        return best_cfg

    def _sync(device):
        if device.type == "xpu":
            import torch.xpu as xpu
            xpu.synchronize(device)
        elif device.type == "cuda":
            torch.cuda.synchronize(device)

    def _make_events(device):
        if device.type == "xpu":
            import torch.xpu as xpu
            return xpu.Event(enable_timing=True), xpu.Event(enable_timing=True)
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def _launch(f0, f1, out, K, cfg):
        N, C, H, W = f0.shape
        P = K // 2
        BLOCK_C, BLOCK_H, BLOCK_W = cfg["BLOCK_C"], cfg["BLOCK_H"], cfg["BLOCK_W"]
        num_w = triton.cdiv(W, BLOCK_W)
        grid = (K * K, num_w * triton.cdiv(H, BLOCK_H), N)
        _costvol_fwd_kernel[grid](
            f0, f1, out,
            C, H, W, num_w,
            f0.stride(0), f0.stride(1),
            out.stride(0), out.stride(1),
            P=P, K=K,
            BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            EVEN_C=(C % BLOCK_C == 0),
            EVEN_HW=(H % BLOCK_H == 0 and W % BLOCK_W == 0),
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )

    def _costvol_triton_impl(feat0: torch.Tensor, feat1: torch.Tensor,
                             kernel_size: int) -> torch.Tensor:
        K = int(kernel_size)
        if K <= 1 or K % 2 == 0:
            raise ValueError(f"odd kernel size required, got {K}")

        f0 = feat0.contiguous()
        f1 = feat1.contiguous()
        if f0.shape != f1.shape:
            raise ValueError("feat0 / feat1 must have the same shape")
        if f0.dtype != f1.dtype:
            up = torch.promote_types(f0.dtype, f1.dtype)
            f0, f1 = f0.to(up), f1.to(up)

        N, C, H, W = f0.shape
        out = torch.empty((N, K * K, H, W), device=f0.device, dtype=f0.dtype)
        cfg = _get_config(f0, K, verbose=_VERBOSE)
        _launch(f0, f1, out, K, cfg)
        return out

    # ------------------------------------------------------------------
    # torch.compile 対策: Triton 起動コードをそのまま追跡させると
    #   * dynamo が再コンパイル上限に引っかかる
    #   * 出力 dtype を推論できない
    # という問題が出るため、custom op として 1 個の黒い箱にして登録する。
    # (eager でも同じ経路を通るので切替が簡単)
    # ------------------------------------------------------------------
    if hasattr(torch.library, "custom_op"):
        @torch.library.custom_op("bip::costvol_triton", mutates_args=())
        def _costvol_triton_op(f0: torch.Tensor, f1: torch.Tensor,
                               kernel_size: int) -> torch.Tensor:
            return _costvol_triton_impl(f0, f1, kernel_size)

        @_costvol_triton_op.register_fake
        def _costvol_triton_fake(f0, f1, kernel_size):
            n, _c, h, w = f0.shape
            return f0.new_empty((n, int(kernel_size) ** 2, h, w))

        def costvol_triton(feat0, feat1, kernel_size, verbose=False):
            return _costvol_triton_op(feat0, feat1, int(kernel_size))
    else:  # 古い torch 向けフォールバック
        def costvol_triton(feat0, feat1, kernel_size, verbose=False):
            return _costvol_triton_impl(feat0, feat1, int(kernel_size))

else:  # triton が無い環境

    def costvol_triton(feat0, feat1, kernel_size, verbose=False):  # type: ignore
        raise RuntimeError("triton is not available")
