import os


def info(msg, queue=None):
    """キューがあればqueue.put、なければprintする共通メッセージ関数"""
    if queue is not None:
        queue.put(msg + "\n")
    else:
        print(msg)


def all_definition(config_path, material_folder, queue=None, lang="en"):
    """処理開始前のチェック。

    ※ tempフォルダ (中間JPEGの作業場所) の作成・掃除は
       python_script/temp_storage.py の prepare_workspace() が行います。
       メモリディスクで処理する設定の場合、フォルダの場所が毎回変わるため、
       ここで ./temp を直接触ることはしません。
    """

    # configファイルの有無を確認
    if not os.path.exists(config_path):
        if lang == "ja":
            info("[ERROR] configファイルが見つかりません。", queue)
            info("設定変更ウィンドウから、一度「設定の保存」をして下さい。", queue)
        elif lang == "en":
            info("[ERROR] Config file not found.", queue)
            info("Please save your settings once from the settings window.", queue)
        return None

    # materialフォルダの有無を確認
    if not os.path.exists(material_folder):
        if lang == "ja":
            info("[ERROR] material フォルダが見つかりません。", queue)
            info("materialフォルダを作成します。", queue)
        elif lang == "en":
            info("[ERROR] Material folder not found.", queue)
            info("Creating material folder.", queue)
        os.makedirs(material_folder, exist_ok=True)
        return None

    file_list = [entry.name for entry in os.scandir(material_folder) if entry.is_file()]
    if not file_list:
        if lang == "ja":
            info("[ERROR] material フォルダに動画ファイルが見つかりません。", queue)
            info("[ERROR] material フォルダに動画ファイルを置いて下さい。", queue)
        elif lang == "en":
            info("[ERROR] No video files found in the material folder.", queue)
            info("[ERROR] Please put a video file in the material folder.", queue)
        return "no_file"
