# -*- coding: utf-8 -*-
"""BiM-VFI 推論ラッパー (Intel Arc 最適化付き)

GUI の設定 (config ファイル) から
    backend      : "auto" | "pytorch" | "pytorch_vec" | "arc" | "arc_inductor"
    arc_compile  : 1 -> torch.compile でモデル全体を Inductor/Triton 化
    arc_lowp     : 1 -> 重みを bfloat16 + channels_last (NHWC) に
を渡すと、Intel Arc (torch.xpu) 向けの経路が有効になる。

    pytorch標準処理 : 変更なしの PyTorch 実装 (比較用ベースライン)
    Intel Arc専用   : Triton costvol + torch.compile + bf16/NHWC
"""

import os
import cv2
import glob
import yaml
import torch
from tqdm import tqdm

# BiM-VFIのモジュール群
import modules.models as models
from modules.components.bim_vfi import costvol as costvol_module

# Intel Arc 向けアクセラレータ (bim_vfi/ 直下)
import xpu_accel
import xpu_compile


class StopRequested(Exception):
    """STOP ボタンによる中断。エラーではなく、正常な中断です。"""


def _resolve_requested_device(requested, log):
    """``device`` 引数の明示的な指定を torch.device に解決する。

    ``default:N`` は CUDA があれば CUDA、なければ XPU を使う。番号を固定する
    場合は ``xpu:N`` / ``cuda:N`` も指定できます。``auto`` は既存の自動選択へ
    委譲するため、この関数では ``None`` を返します。
    """
    if isinstance(requested, torch.device):
        if requested.type == "xpu":
            return xpu_accel.select_xpu_device(
                requested.index if requested.index is not None else 0, log)
        if requested.type == "cuda":
            return xpu_accel.select_cuda_device(
                requested.index if requested.index is not None else 0, log)
        return requested

    text = str(requested).strip().lower()
    if text in ("", "auto"):
        return None
    if text == "cpu":
        return torch.device("cpu")
    if text.isdigit():
        text = "default:" + text
    if text in ("xpu", "cuda"):
        if text == "xpu":
            return xpu_accel.pick_xpu_device(True, log) or torch.device("xpu")
        if torch.cuda.is_available():
            return xpu_accel.select_cuda_device(0, log)
        raise RuntimeError("CUDA を指定しましたが、PyTorch CUDA が利用できません")
    if text.startswith("gpu:"):
        text = "default:" + text.split(":", 1)[1]

    kind, separator, index_text = text.partition(":")
    index_text = index_text.strip()
    if not separator or kind not in ("default", "xpu", "cuda") \
            or not index_text.isdigit():
        raise ValueError(
            f"device 指定が不正です: {requested} "
            "(例: cpu, auto, 0, xpu:0, cuda:1)"
        )
    index = int(index_text)
    if kind == "default":
        if torch.cuda.is_available():
            kind = "cuda"
        elif xpu_accel.xpu_available():
            kind = "xpu"
        else:
            raise RuntimeError(
                f"{requested} を指定しましたが、CUDA/XPU が利用できません")
    if kind == "xpu":
        return xpu_accel.select_xpu_device(index, log)
    return xpu_accel.select_cuda_device(index, log)


class VIP_Interpolator:
    def __init__(self, cfg_path='bim_vfi.yaml', weight_path='pretrained/bim_vfi.pth',
                 gpu_id=0, backend='auto', arc_compile=True, arc_lowp=True,
                 precompile=None, precompile_auto=True, precompile_dir=None,
                 log=None, device=None, stop_event=None):
        # STOP ボタンの要求 (threading / multiprocessing の Event)。
        # フレーム単位で確認し、次フレーム以降を処理しない。
        self.stop_event = stop_event
        """モデルの初期化とデバイスへのロード

        gpu_id          : 1 のとき CPU 強制。0 なら GPU を自動選択（従来形式）。
        device          : 明示的なデバイス。cpu / auto / default:N / xpu:N /
                          cuda:N を指定可。指定した場合は gpu_id を優先しない
                          (auto も自動GPU指定として gpu_id=1 を引き継がない)。
        backend         : costvol の実装選択 (GUI 設定と直結)
        arc_compile     : Intel Arc のとき torch.compile を適用するか
        arc_lowp        : Intel Arc のとき bf16 重み + channels_last を適用するか
        precompile      : "off" | "cache" | "file"
                          cache = Inductorキャッシュをディスクに保存するだけ
                          file  = .pt2 (AOTInductor) を読み込む。無い場合は
                                  precompile_auto が True の時だけ生成する
        precompile_dir  : .pt2 を置く場所 (空欄なら ./cache/precompiled)
        stop_event      : セットされたら次のフレームから処理を中断する
        """
        self.log = log if log is not None else (lambda m: print(m))

        # Level Zero / oneAPI 用の環境変数は torch が GPU を触る前に置く
        xpu_accel.setup_environment(self.log)

        # ---------------- プリコンパイル設定 ----------------
        self.precompile = xpu_compile.normalize_mode(precompile)
        self.precompile_auto = bool(precompile_auto)
        self.artifact_dir = xpu_compile.resolve_dir(precompile_dir,
                                                    xpu_compile.default_artifact_dir())
        if self.precompile != "off":
            # Inductor / Triton のキャッシュを (既定のtmpfsではなく) ディスクへ
            self.compile_cache_dir = xpu_compile.setup_compile_cache(
                None, log=self.log)
        else:
            self.compile_cache_dir = None

        if device is not None and str(device).strip().lower() == "auto":
            # device="auto" は明示的な自動GPU指定。旧設定の gpu_id=1
            # (CPU) を優先してしまうのを防ぐ。
            gpu_id = 0
        if device is not None and str(device).strip().lower() not in ("", "auto"):
            self.device = _resolve_requested_device(device, self.log)
        elif int(gpu_id) == 1:
            self.device = torch.device('cpu')
        else:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif xpu_accel.xpu_available():
                # iGPU ではなく Arc (ディスクリート) を選ぶ
                self.device = xpu_accel.pick_xpu_device(True, self.log) \
                    or torch.device('xpu')
            else:
                self.device = torch.device('cpu')

        self.log(f"使用デバイス: {self.device}")
        if self.device.type == 'xpu':
            xpu_accel.describe_devices(self.log)

        # ★★★ 実行環境に最適なデータ型の自動判定 ★★★
        if self.device.type == 'cpu':
            self.autocast_dtype = torch.float32
        else:
            self.autocast_dtype = xpu_accel.pick_autocast_dtype(self.device, self.log)
        self.log(f"自動混合精度(AMP)の型: {self.autocast_dtype}")

        # ---------------- costvol バックエンド ----------------
        self.backend = costvol_module.set_backend(backend, verbose=(
            os.environ.get("BIP_VERBOSE", "0") == "1"))
        self.arc_enabled = (self.device.type == 'xpu'
                            and self.backend in ("arc", "arc_triton", "arc_inductor", "auto"))
        self.log(f"costvolバックエンド: {self.backend} "
                 f"({'Intel Arc専用経路' if self.arc_enabled else '標準PyTorch経路'})")

        # 設定の読み込み
        with open(cfg_path, 'r') as f:
            cfg = yaml.load(f, Loader=yaml.FullLoader)
        cfg['env'] = {'cudnn': False}; cfg['distributed'] = False; cfg['local_rank'] = 0

        # モデルの構築と重みのロード
        self.weight_path = weight_path
        self.base_model = models.make(cfg)
        self.base_model.device = self.device
        self.base_model.load_checkpoint(weight_path)

        self.model = self.base_model.model
        self.model.eval()
        self.model.to(self.device)
        self.model.float()

        # ---------------- Arc 専用の追加最適化 ----------------
        # .pt2 を使う設定では、その場で torch.compile しない (初回フレームで
        # .pt2 を読む or 作る方向にまわすため、二重にコンパイルしない)
        skip_inline_compile = (self.precompile == "file" and self.precompile_auto)
        self.model, self.opt_info = self._apply_acceleration(
            arc_compile, arc_lowp, allow_compile=not skip_inline_compile)
        self._plain_model = self.model      # プリコンパイル失敗時のフォールバック先
        self._aoti_model = None
        self._aoti_tried = set()

        self.cached_file = None
        self.cached_tensor = None
        self._shape_cache = {}
        self._call_count = 0
        # 複数プロセスで同じ Inductor/SYCL キャッシュを使う場合に、
        # 初回のコンパイル済みグラフ生成だけを排他するためのフック。
        # 単一プロセスでは None のため、従来の推論経路をそのまま使う。
        self.compile_lock = None
        self._compiled_inference_shapes = set()

    # ------------------------------------------------------------------
    def _accel_candidates(self, arc_compile, arc_lowp, allow_compile=True):
        """試行する最適化構成 (上から順に安全度が下がる)。"""
        if not self.arc_enabled:
            return [dict(weights_dtype=None, channels_last=False, compile_mode=None)]

        bf16 = torch.bfloat16 if self.autocast_dtype == torch.bfloat16 else None
        do_compile = bool(arc_compile and allow_compile)
        cands = []
        if do_compile or arc_lowp:
            cands.append(dict(
                weights_dtype=(bf16 if arc_lowp else None),
                channels_last=bool(arc_lowp and bf16 is not None),
                compile_mode=("default" if do_compile else None)))
        # 段階的フォールバック用
        cands.append(dict(weights_dtype=None, channels_last=False,
                          compile_mode=("default" if do_compile else None)))
        cands.append(dict(weights_dtype=None, channels_last=False, compile_mode=None))
        return cands

    def _apply_acceleration(self, arc_compile, arc_lowp, allow_compile=True):
        model = self.model
        if self.device.type == 'cpu':
            self.log("CPU実行のため Arc 向け最適化はスキップします。")
            return model, {}

        tried = []
        for cand in self._accel_candidates(arc_compile, arc_lowp,
                                           allow_compile=allow_compile):
            key = (cand["weights_dtype"], cand["channels_last"], cand["compile_mode"])
            if key in tried:
                continue
            tried.append(key)

            model, info = xpu_accel.prepare_model(
                self.model, self.device, log=self.log, **cand)
            if info.get("compiled"):
                self.log("[compile] コンパイル中・・・。"
                         "(初回のみ、数十秒かかる場合があります)")
            ok, msg = xpu_accel.smoke_test(model, self.device, self.log,
                                           dtype=self.autocast_dtype)
            if self.stop_event is not None and self.stop_event.is_set():
                raise StopRequested("初期化中に停止されました")
            if ok:
                self.log("最適化後の動作確認: OK")
                return model, info
            self.log(f"最適化 {info} の動作確認に失敗 ({msg})。安全な設定に戻します。")
            model = self.model
            model.float()
            try:
                model.to(memory_format=torch.contiguous_format)
            except Exception:
                pass
            model.to(self.device)

        self.log("標準PyTorch構成で実行します。")
        return self.model, {}

    # ------------------------------------------------------------------
    # プリコンパイル済みモデル (.pt2) の検索・生成・読み込み
    # ------------------------------------------------------------------
    def active_costvol(self) -> str:
        """設定された costvol バックエンド名 (メタ情報に記録する)。

        実際に選ばれた実装 (arc_triton 等) ではなく「指定した名前」を記録します。
        実際にどれが使われたかはコードの指紋 (code_fp) 側で担保されます。
        """
        try:
            return str(costvol_module.get_backend())
        except Exception:
            return str(self.backend)

    def _prepared_weights_dtype(self):
        """現在のモデル重みの型 (メタ情報用)。"""
        try:
            for p in self.base_model.model.parameters():
                return p.dtype
        except Exception:
            pass
        return torch.float32

    def _prepared_channels_last(self) -> bool:
        try:
            for m in self.base_model.model.modules():
                if isinstance(m, torch.nn.Conv2d):
                    return m.weight.is_contiguous(memory_format=torch.channels_last)
        except Exception:
            pass
        return False

    def _precompile_want(self, h: int, w: int, pyr_level: int) -> dict:
        return xpu_compile.build_meta(
            weight_path=self.weight_path, device=self.device,
            amp_dtype=self.autocast_dtype,
            weights_dtype=self._prepared_weights_dtype(),
            channels_last=self._prepared_channels_last(),
            costvol_backend=self.active_costvol(),
            width=w, height=h, pyr_level=pyr_level)

    def _check_stopped(self):
        if self.stop_event is not None and self.stop_event.is_set():
            raise StopRequested("処理が停止されました")

    def _use_precompiled(self, img0, img1, h, w, pyr_level):
        """その解像度に合った .pt2 があれば読み込む。無ければ作る (auto)。"""
        if self.precompile != "file" or self.device.type not in ("xpu", "cuda"):
            return
        # コンパイル開始前に確認する。生成中の aoti_compile_and_package は
        # 同期呼び出しのため途中では止められず、完了後に _check_stopped で
        # 次フレームへ進まないようにする。
        self._check_stopped()
        key = (int(h), int(w), int(pyr_level))
        if key in self._aoti_tried:
            return
        self._aoti_tried.add(key)
        if len(self._aoti_tried) > 4:      # 解像度がぐちゃぐちゃな動画の保護
            return

        want = self._precompile_want(h, w, pyr_level)

        def load_if_valid(path):
            if path is None:
                return False
            runner, meta, why = xpu_compile.load_package(
                path, want, costvol_backend=self.active_costvol(), log=self.log)
            if runner is None:
                self.log(f"[compile] {os.path.basename(str(path))} を使えません: {why}")
                return False
            self._aoti_model = xpu_compile.AotiModel(runner, meta, self.device)
            self.model = self._aoti_model
            return True

        path = xpu_compile.find_artifact(self.artifact_dir, want)
        if load_if_valid(path):
            self.log("プリコンパイル済みモデルで処理します (再コンパイルはしません)。")
            return

        if not self.precompile_auto:
            self.log("[compile] この解像度のプリコンパイル済みファイルは無いため、\n"
                     "[compile] その場でコンパイルして処理します。予め作っておくと次から速い:\n"
                     f"[compile]   python tools/precompile_model.py --size {w}x{h} "
                     f"--pyr-level {pyr_level}")
            return

        # 複数ワーカーが同時に自動生成する場合、最初だけが生成し、
        # 他はロック待機後に生成済みファイルを再利用する。解像度が違っても
        # Inductor / SYCL の共有キャッシュを使うため、全成果物で同じロックを使う。
        with xpu_compile.artifact_lock(self.artifact_dir, "bimvfi_compile"):
            path = xpu_compile.find_artifact(self.artifact_dir, want)
            if load_if_valid(path):
                self.log("別ワーカーが生成したプリコンパイルを再利用します。")
                return

            self.log("[compile] この解像度では初回なので、プリコンパイルをここで行い\n"
                     "[compile] ファイルに保存します (次回以降は数秒で読み込みます)。")
            path, why, secs = xpu_compile.compile_to_file(
                self.base_model.model, self.device,
                weight_path=self.weight_path, amp_dtype=self.autocast_dtype,
                weights_dtype=self._prepared_weights_dtype(),
                channels_last=self._prepared_channels_last(),
                costvol_backend=self.active_costvol(),
                width=w, height=h, pyr_level=pyr_level,
                artifact_dir=self.artifact_dir, example_inputs=(img0, img1),
                log=self.log)
            if path is None:
                self.log(f"[compile] プリコンパイルを作れませんでした: {why}\n"
                         "[compile] 以降はその場でコンパイルして進めます。")
                self._enable_inline_compile()
                return
            if not load_if_valid(path):
                self.log("[compile] 作ったファイルの読み込みに失敗")
                self._enable_inline_compile()
                return
            self._check_stopped()
            self.log(f"[compile] {secs:.1f}s で生成・保存し、以降のフレームは\n"
                     "[compile] そのファイルを読み込んで処理します。")

    def _enable_inline_compile(self):
        """.pt2 が使えない時の従来動作 (その場で torch.compile)。"""
        if self.opt_info.get("compiled"):
            return
        try:
            self.model, self.opt_info = xpu_accel.prepare_model(
                self.base_model.model, self.device, log=self.log,
                weights_dtype=self._prepared_weights_dtype(),
                channels_last=self._prepared_channels_last(), compile_mode="default")
            self._plain_model = self.model
            self.log("[compile] torch.compile に切り替えました。")
        except Exception as exc:
            self.log(f"[compile] torch.compile への切り替えに失敗: {exc}")

    # ------------------------------------------------------------------
    def _dis_tensors(self, h, w, value):
        """dis0/dis1 を形状+値でキャッシュ (毎回 4MB 確保するのを避ける)"""
        key = (h, w, float(value))
        got = self._shape_cache.get(key)
        if got is None:
            dis0 = torch.ones((1, 1, h, w), device=self.device) * float(value)
            dis1 = 1 - dis0
            got = (dis0, dis1)
            if len(self._shape_cache) > 16:
                self._shape_cache.clear()
            self._shape_cache[key] = got
        return got

    def _call_model(self, img0, img1, time_tensor, dis0, dis1, h, w,
                    timestep, scale_factor, pyr_level):
        """モデルを呼び出す。

        ``compile_lock`` が設定された複数プロセス環境では、compile 済みモデル
        の初回呼び出しを形状/時刻ごとに直列化する。それ以降の推論と、eager /
        AOTI 推論はロックせずに並列実行できる。
        """
        kwargs = dict(
            img0=img0, img1=img1, time_step=time_tensor,
            dis0=dis0, dis1=dis1, scale_factor=scale_factor,
            ratio=(1 / scale_factor), pyr_level=pyr_level, nr_lvl_skipped=0)
        lock = getattr(self, "compile_lock", None)
        opt_info = getattr(self, "opt_info", None) or {}
        compiled = bool(opt_info.get("compiled")) and getattr(self, "_aoti_model", None) is None
        if lock is None or not compiled:
            return self.model(**kwargs)

        # torch.compile は入力形状だけでなく時刻/スケールのガードも持つため、
        # これらを含めて初回を管理する。同一プロセス内では以降は再利用する。
        key = (int(h), int(w), int(pyr_level), float(timestep), float(scale_factor))
        compiled_shapes = getattr(self, "_compiled_inference_shapes", None)
        if compiled_shapes is None:
            compiled_shapes = set()
            self._compiled_inference_shapes = compiled_shapes
        if key in compiled_shapes:
            return self.model(**kwargs)
        self.log("[compile] コンパイル中・・・。"
                 "(この形状の初回実行)")
        with lock:
            # 他のプロセスが待っていた場合も、このプロセスのモデルを一度呼び出し、
            # 自身のキャッシュへ追加する。失敗した場合は追加せず再試行できる。
            result = self.model(**kwargs)
            compiled_shapes.add(key)
            return result

    def _infer(self, img0, img1, time_tensor, h, w, timestep,
               scale_factor, pyr_level):
        self._use_precompiled(img0, img1, h, w, pyr_level)
        dis0, dis1 = self._dis_tensors(h, w, timestep)
        try:
            with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                return self._call_model(
                    img0, img1, time_tensor, dis0, dis1, h, w,
                    timestep, scale_factor, pyr_level)
        except Exception as exc:
            if self._aoti_model is None or self.model is not self._aoti_model:
                raise
            # プリコンパイル済みグラフで失敗したら、元のモデルでやり直す
            self.log(f"[compile] プリコンパイル済みモデルの実行に失敗 "
                     f"({type(exc).__name__}: {exc})。元のモデルで進めます。")
            self.model = self._plain_model
            self._aoti_model = None
            with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                return self._call_model(
                    img0, img1, time_tensor, dis0, dis1, h, w,
                    timestep, scale_factor, pyr_level)

    def _post_process(self, results):
        imgt_pred = torch.clip(results['imgt_pred'], 0, 1)
        # GPU側の処理完了を待ってから CPU へ戻す (XPU では同期忘れが事故のもと)
        xpu_accel.sync(self.device)
        out_tensor = (imgt_pred[0] * 255).byte().cpu()
        return out_tensor.numpy().transpose(1, 2, 0)[:, :, ::-1].copy()

    # ------------------------------------------------------------------
    def process_folder(self, input_dir, output_dir, ratio=2):
        """指定したフォルダの画像を読み込み、任意の倍率(ratio)で補間する"""
        os.makedirs(output_dir, exist_ok=True)

        img_paths = sorted(glob.glob(os.path.join(input_dir, '*.[pj][pn]*[g]')))
        if len(img_paths) < 2:
            print("エラー: 補間には最低2枚の画像が必要です。")
            return

        img0 = None
        out_idx = 1
        h = w = 0
        scale_factor, pyr_level = 1, 5

        time_range = torch.arange(1, ratio).view(ratio - 1, 1, 1, 1).to(self.device) / ratio

        with torch.no_grad():
            for i in tqdm(range(len(img_paths)), desc="フレーム処理"):
                self._check_stopped()
                img_np = cv2.imread(img_paths[i])[:, :, ::-1]  # BGR -> RGB
                img_tensor = (torch.tensor(img_np.transpose(2, 0, 1).copy()).float()
                              / 255.0).unsqueeze(0).to(self.device)

                if img0 is None:
                    img0 = img_tensor
                    cv2.imwrite(os.path.join(output_dir, f"{out_idx:08d}.jpg"),
                                img_np[:, :, ::-1])
                    out_idx += 1

                    _, _, h, w = img0.shape
                    scale_factor, pyr_level = xpu_compile.plan_for_height(h)
                    continue

                for r in range(ratio - 1):
                    results = self._infer(img0, img_tensor, time_range[r], h, w,
                                          r / ratio, scale_factor, pyr_level)
                    out_img = self._post_process(results)
                    cv2.imwrite(os.path.join(output_dir, f"{out_idx:08d}.jpg"), out_img)
                    out_idx += 1

                cv2.imwrite(os.path.join(output_dir, f"{out_idx:08d}.jpg"),
                            img_np[:, :, ::-1])
                out_idx += 1
                img0 = img_tensor

    def interpolate_frame_pair(self, file1, file2, timesteps, output_paths,
                               final_output_path=None):
        """1組のフレームペアから複数の補間画像を連続して生成する。

        ワーカー間でタスクを分ける場合も、同じワーカー内で連続したペアを処理
        できるよう ``cached_file`` / ``cached_tensor`` を保持する。``timesteps``
        と ``output_paths`` は同じ長さにします。``final_output_path`` を指定した
        場合は、補間画像の後に従来の ``process_folder`` と同じ手順で file2 を
        保存します（2段階目の最終補間で使用）。
        """
        timesteps = list(timesteps)
        output_paths = list(output_paths)
        if len(timesteps) != len(output_paths):
            raise ValueError("timesteps と output_paths の長さが一致しません")

        if self.cached_file == file1:
            img0 = self.cached_tensor
        else:
            img1_np = cv2.imread(file1)
            if img1_np is None:
                raise ValueError(f"画像を読み込めません: {file1}")
            img1_np = img1_np[:, :, ::-1]
            img0 = (torch.tensor(img1_np.transpose(2, 0, 1).copy()).float()
                    / 255.0).unsqueeze(0).to(self.device)

        img2_np = cv2.imread(file2)
        if img2_np is None:
            raise ValueError(f"画像を読み込めません: {file2}")
        img2_np = img2_np[:, :, ::-1]
        img1 = (torch.tensor(img2_np.transpose(2, 0, 1).copy()).float()
                / 255.0).unsqueeze(0).to(self.device)

        self.cached_file = file2
        self.cached_tensor = img1

        _, _, h, w = img0.shape
        scale_factor, pyr_level = xpu_compile.plan_for_height(h)

        with torch.no_grad():
            for timestep, output_path in zip(timesteps, output_paths):
                self._check_stopped()
                time_tensor = torch.tensor([timestep]).view(1, 1, 1, 1).to(self.device)
                results = self._infer(img0, img1, time_tensor, h, w, timestep,
                                      scale_factor, pyr_level)
                out_img = self._post_process(results)
                cv2.imwrite(output_path, out_img)

                # 補間回数に応じて VRAM キャッシュを整える
                self._call_count += 1
                if self._call_count % 64 == 0:
                    xpu_accel.maybe_empty_cache(
                        self.device,
                        limit_bytes=int(0.85 * (
                            torch.xpu.get_device_properties(self.device).total_memory
                            if self.device.type == 'xpu' else (1 << 62))),
                        log=self.log, tag=f"frame {self._call_count}")

        if final_output_path is not None:
            # process_folder() と同じ BGR -> RGB -> BGR の経路で保存する。
            cv2.imwrite(final_output_path, img2_np[:, :, ::-1])

    def interpolate_single_frame(self, file1, file2, output_path, timestep=0.5):
        """VIP専用: 2枚の画像から指定した時間の補間画像を生成"""
        self.interpolate_frame_pair(
            file1, file2, [timestep], [output_path]
        )


if __name__ == '__main__':
    interp = VIP_Interpolator()
    interp.process_folder(
        input_dir="assets/demo/video1",
        output_dir="vip_test_output",
        ratio=2
    )
