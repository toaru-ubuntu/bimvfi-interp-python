"""学習済み重みファイル (``bim_vfi/pretrained/bim_vfi.pth``) の存在確認。

重みファイルは容量が大きいためリポジトリには含まれず、ユーザーが公式
BiM-VFI リポジトリから手動で配置する必要があります。未配置のまま処理を
始めると、ワーカープロセス内で ``FileNotFoundError`` のトレースバックが
出てから気づくことになります。

このモジュールは、モデルを初期化する前に存在を確認し、未配置なら
トレースバックではなく「どうすれば直るか」を示す分かりやすい
``MissingWeightError`` を送出します。
"""

from __future__ import annotations

import os

OFFICIAL_REPO_URL = "https://github.com/KAIST-VICLab/BiM-VFI"
WEIGHT_RELATIVE_PATH = os.path.join("bim_vfi", "pretrained", "bim_vfi.pth")


class MissingWeightError(FileNotFoundError):
    """学習済み重みファイルが未配置の場合の専用例外。

    ``FileNotFoundError`` のサブクラスなので、既存の ``FileNotFoundError``
    に対する扱いとも互換です。
    """


def default_weight_path(project_root=None):
    """プロジェクト直下の標準的な重みファイルパスを返す。"""
    if project_root is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(project_root, WEIGHT_RELATIVE_PATH)


def missing_weight_message(weight_path, lang="en"):
    """未配置時に表示する、対処方法付きのメッセージを返す。"""
    path = os.path.abspath(str(weight_path))
    if lang == "ja":
        return (
            f"[ERROR] 学習済み重みファイルが見つかりません: {path}\n"
            "処理を中止しました。\n"
            f"BiM-VFI 公式リポジトリ ({OFFICIAL_REPO_URL}) から "
            "bim_vfi.pth をダウンロードし、プロジェクト直下の "
            "bim_vfi/pretrained/bim_vfi.pth に配置してから、"
            "もう一度実行してください。"
        )
    return (
        f"[ERROR] Trained weight file not found: {path}\n"
        "Processing was stopped.\n"
        f"Download bim_vfi.pth from the official BiM-VFI repository "
        f"({OFFICIAL_REPO_URL}) and place it at "
        "bim_vfi/pretrained/bim_vfi.pth under the project root, "
        "then run again."
    )


def require_weight_file(weight_path, lang="en"):
    """重みファイルが存在しない場合は ``MissingWeightError`` を送出する。

    存在する場合は絶対パスを返します。ファイルが存在するかを調べる
    だけなので、モデル初期化や GPU 初期化より前に呼べます。
    """
    if not os.path.isfile(weight_path):
        raise MissingWeightError(missing_weight_message(weight_path, lang=lang))
    return os.path.abspath(str(weight_path))
