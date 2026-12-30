"""STOP ボタンによる即時停止の共通仕組み。

``threading.Event`` (または ``multiprocessing.Event``) を各ステージへ
受け渡し、ループや子プロセスの待機で定期的に確認します。停止要求が
あったら ``StopRequested`` を送出し、メイン側でトレースバックを出さずに
「処理を停止しました」を表示して一時フォルダを掃除します。

``bim_vfi/`` 側 (``vip_bimvfi``) は ``python_script`` に依存しないため、
そちらは同名の例外をローカルに定義しています。どちらもメイン側では
``stop_event.is_set()`` を見て停止として扱います。
"""

from __future__ import annotations


class StopRequested(Exception):
    """ユーザーによる STOP。エラーではなく、正常な中断です。"""


def is_stopped(stop_event) -> bool:
    return stop_event is not None and stop_event.is_set()


def raise_if_stopped(stop_event, message="処理が停止されました"):
    if is_stopped(stop_event):
        raise StopRequested(message)
