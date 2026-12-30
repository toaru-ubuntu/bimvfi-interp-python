"""一時作業フォルダ (temp) の「置き場所」を決めるモジュール。

従来はアプリフォルダ内の ./temp (＝SSD/HDD) に何千枚もの中間JPEGを書いて
いましたが、それではSSDの書換寿命を削ってしまいます。
このモジュールは、可能であればメモリディスク (tmpfs / RAMディスク) 上に
作業フォルダを作り、そこに中間ファイルを置きます。

config ファイル (JSON) のキー:
    temp_storage  : "ram" | "disk"      既定 "ram"
                    ram  = メモリディスク (tmpfs / RAMディスク) を使う。
                           見つからない・空きが足りない場合は自動で disk に降格。
                    disk = 従来どおりアプリフォルダ内の ./temp を使う。
    ram_temp_path : 任意。RAMディスク / tmpfs のパスを手動指定
                    (例: /mnt/ramdisk , R:/ ) 。空なら自動検出。
"""

import ctypes
import os
import re
import shutil
import string
import subprocess
import sys

RAM_MODE = "ram"
DISK_MODE = "disk"
DEFAULT_MODE = RAM_MODE

# メモリディスク上に作る作業フォルダ名
WORKSPACE_NAME = "bimvfi_temp"
# 従来形式でディスク側に残ってしまうフォルダ / ファイル
LEGACY_TEMP_DIRS = ("temp",)
LEGACY_TEMP_FILES = ("temp_output.mkv", "temp_audio.wav")

# JPEG (ffmpeg -q:v 5) 1枚あたりの目安 = 画素数の約0.22バイト
BYTES_PER_PIXEL = 0.22

STORAGE_CHOICES = [
    (RAM_MODE, "メインメモリ (RAM) ※SSDをいたわる", "Main memory (RAM) - SSD friendly"),
    (DISK_MODE, "SSD / HDD (ディスク)", "SSD / HDD (disk)"),
]


# ---------------------------------------------------------------- GUI用のラベル
def labels(lang="ja"):
    idx = 1 if lang == "ja" else 2
    return [c[idx] for c in STORAGE_CHOICES]


def key_for_label(label, lang="ja"):
    for c in STORAGE_CHOICES:
        if label in (c[1], c[2]):
            return c[0]
    text = str(label).strip().lower()
    if text in (RAM_MODE, DISK_MODE):
        return text
    return DEFAULT_MODE


def label_for_key(key, lang="ja"):
    idx = 1 if lang == "ja" else 2
    for c in STORAGE_CHOICES:
        if c[0] == str(key).strip().lower():
            return c[idx]
    return STORAGE_CHOICES[0][idx]


def read_storage_config(config_data):
    """config辞書から一時フォルダ設定を取り出す (無いキーは既定値)。"""
    mode = DEFAULT_MODE
    ram_path = ""
    if isinstance(config_data, dict):
        mode = str(config_data.get("temp_storage", DEFAULT_MODE)).strip().lower()
        ram_path = str(config_data.get("ram_temp_path", "") or "").strip()
    if mode not in (RAM_MODE, DISK_MODE):
        mode = DEFAULT_MODE
    return {"mode": mode, "ram_path": ram_path}


def info(msg, queue=None):
    if queue is not None:
        queue.put(msg + "\n")
    else:
        print(msg)


def _gb(num_bytes):
    """人の目に優しい容量表記 (MB / GB)。"""
    if num_bytes is None:
        return "?"
    mb = num_bytes / (1024 ** 2)
    if mb < 1024:
        return f"{mb:.0f}MB"
    return f"{mb / 1024:.1f}GB"


# ---------------------------------------------------------------- 空き容量の計測
def free_bytes(path):
    """path を含むファイルシステムの空き容量 (バイト)。"""
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except Exception:
        return 0


def available_ram_bytes():
    """システム全体で確保可能なメモリ (バイト)。分からなければ None。"""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        elif sys.platform.startswith("darwin"):
            page = os.sysconf("SC_PAGE_SIZE")
            stat = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10)
            free = 0
            for line in stat.stdout.splitlines():
                m = re.search(r"Pages (free|inactive|speculative|purgeable):\s+(\d+)", line)
                if m:
                    free += int(m.group(2))
            return free * page
        elif os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys)
    except Exception:
        return None
    return None


# ---------------------------------------------------------------- メモリディスク検出
def _linux_memory_mounts():
    found = []
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mount = parts[1].encode("utf-8").decode("unicode_escape")
                fstype = parts[2]
                if fstype not in ("tmpfs", "ramfs"):
                    continue
                if not os.path.isdir(mount) or not os.access(mount, os.W_OK):
                    continue
                found.append((mount, fstype))
    except Exception:
        pass
    return found


def _windows_memory_mounts():
    """ImDisk などのRAMディスク (GetDriveType == DRIVE_RAMDISK) を拾う。"""
    found = []
    try:
        kernel32 = ctypes.windll.kernel32
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            try:
                if kernel32.GetDriveTypeW(root) == 6:  # DRIVE_RAMDISK
                    found.append((root, "ramdisk"))
            except Exception:
                continue
    except Exception:
        pass
    return found


def _mount_command_memory_mounts():
    """macOS など: mount コマンドの出力から tmpfs/ramfs を拾う。"""
    found = []
    try:
        out = subprocess.run(["mount"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return found
    for line in out.splitlines():
        m = re.match(r"^\S+\s+on\s+(\S+)\s+\((.*)\)$", line.strip())
        if not m:
            continue
        mount, opts = m.group(1), m.group(2)
        fstype = opts.split(",")[0].strip()
        if fstype in ("tmpfs", "ramfs", "memfs", "ram") and os.path.isdir(mount) \
                and os.access(mount, os.W_OK):
            found.append((mount, fstype))
    return found


def memory_mounts():
    """このPCで見つかったメモリディスク [(パス, ファイルシステム種別), ...]"""
    if sys.platform.startswith("linux"):
        found = _linux_memory_mounts()
    elif os.name == "nt":
        found = _windows_memory_mounts()
    else:
        found = _mount_command_memory_mounts()
    # 空きが大きい順に並べる (/dev/shm が最大になることが多い)
    found = [(m, t, free_bytes(m)) for m, t in found if free_bytes(m) > 0]
    found.sort(key=lambda item: item[2], reverse=True)
    return [(m, t) for m, t, _free in found]


def _is_same_or_inside(child, parent):
    """child が parent と同じ、またはその内側か (Windowsのドライブ違いでも安全)。"""
    try:
        child = os.path.abspath(child)
        parent = os.path.abspath(parent)
        if child == parent:
            return True
        rel = os.path.relpath(child, parent)
        return not rel.startswith("..") and not os.path.isabs(rel)
    except Exception:
        return False


def pick_ram_location(ram_path=""):
    """メモリディスク上の作業置き場を返す。見つからなければ None。

    戻り値: (置き場パス, 種別, 自動検出したかTrue/手動指定False)
    """
    if ram_path:
        path = ram_path
        if path in ("~", "~/"):
            path = os.path.expanduser("~")
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(path):
            return None, "", False
        known = {m for m, _t in memory_mounts()}
        is_ram = any(_is_same_or_inside(path, m) for m in known)
        return path, ("tmpfs" if is_ram else "user-specified"), is_ram

    mounts = memory_mounts()
    if not mounts:
        return None, "", True
    mount, fstype = mounts[0]
    return mount, fstype, True


# ---------------------------------------------------------------- 必要容量の見積り
def probe_video(video_path, ffprobe_path=None):
    """動画の (幅, 高さ, フレーム数) を ffprobe で調べる。失敗時 None。"""
    probe = ffprobe_path or ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    cmd = [
        probe, "-v", "quiet", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,duration",
        "-of", "default=noprint_wrappers=1:nokey=0", video_path,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             encoding="utf-8", timeout=120).stdout
    except Exception:
        return None

    from fractions import Fraction
    info_map = {}
    for line in out.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            info_map[key.strip()] = value.strip()

    try:
        width = int(info_map["width"])
        height = int(info_map["height"])
    except Exception:
        return None

    frames = 0
    try:
        frames = int(info_map.get("nb_frames") or 0)
    except Exception:
        frames = 0
    if not frames:
        try:
            rate = Fraction(info_map.get("avg_frame_rate") or "0/1")
            duration = float(info_map.get("duration") or 0.0)
            frames = int(round(float(rate) * duration))
        except Exception:
            frames = 0
    if frames <= 0:
        return None
    return width, height, frames


def estimate_need_bytes(video_path, scale, ffprobe_path=None):
    """中間JPEGのピーク使用量 (バイト) の目安。不明なら None。

    工程上のピークは「間引き後フレーム (N枚) + 最終補間後フレーム (scale×N枚)
    が同時に存在する時点」で、およそ (1+scale)×N 枚です。
    ここでは安全を見て 2×scale×N 枚 (約1.15〜2倍の余裕) で見積もります。
    """
    probed = probe_video(video_path, ffprobe_path)
    if not probed:
        return None
    width, height, frames = probed
    per_frame = max(1024, int(width * height * BYTES_PER_PIXEL))
    peak_files = max(2, 2 * max(1, int(scale)))
    return frames * per_frame * peak_files


# ---------------------------------------------------------------- 作業フォルダ本体
class TempWorkspace:
    """中間ファイルを置くフォルダ。mode が ram なら中身はメモリ上。"""

    def __init__(self, root, mode, fstype=""):
        self.root = os.path.abspath(root)
        self.mode = mode
        self.fstype = fstype
        os.makedirs(self.root, exist_ok=True)

    # --- パス helper -------------------------------------------------
    def path(self, *parts):
        return os.path.join(self.root, *parts)

    @property
    def is_ram(self):
        return self.mode == RAM_MODE

    def describe(self, lang="ja"):
        if lang == "ja":
            if self.is_ram:
                return f"一時フォルダ: メモリディスク ({self.root}, {self.fstype})"
            return f"一時フォルダ: ディスク ({self.root})"
        if self.is_ram:
            return f"Temp folder: memory disk ({self.root}, {self.fstype})"
        return f"Temp folder: disk ({self.root})"

    # --- 掃除 --------------------------------------------------------
    def remove_contents(self):
        """フォルダ自体は残して中身を削除 (メモリを即座に返す)。"""
        for name in os.listdir(self.root):
            target = os.path.join(self.root, name)
            try:
                if os.path.isdir(target) and not os.path.islink(target):
                    shutil.rmtree(target)
                else:
                    os.remove(target)
            except Exception:
                pass

    def remove(self):
        try:
            shutil.rmtree(self.root)
            return True
        except Exception:
            self.remove_contents()
            return False


def remove_legacy(app_dir, queue=None, lang="ja"):
    """旧形式でディスク側に残った temp / temp_output.mkv などを消す。"""
    for name in LEGACY_TEMP_DIRS:
        target = os.path.join(app_dir, name)
        if os.path.isdir(target):
            try:
                shutil.rmtree(target)
                info(("古い temp フォルダを削除しました: " if lang == "ja"
                      else "Removed old temp folder: ") + target, queue)
            except Exception as exc:
                info(("[ERROR] 古い temp フォルダ削除中にエラー: " if lang == "ja"
                      else "[ERROR] Error removing old temp folder: ") + str(exc), queue)
    for name in LEGACY_TEMP_FILES:
        target = os.path.join(app_dir, name)
        if os.path.isfile(target):
            try:
                os.remove(target)
                info((f"{name} を削除しました。" if lang == "ja"
                      else f"{name} was deleted."), queue)
            except Exception as exc:
                info((f"[ERROR] {name} 削除中にエラー: " if lang == "ja"
                      else f"[ERROR] Error occurred while deleting {name}: ") + str(exc), queue)


def find_material_video(material_folder):
    try:
        for entry in os.scandir(material_folder):
            if entry.is_file():
                return entry.path
    except Exception:
        pass
    return None


def prepare_workspace(config_data, app_dir, material_folder="material",
                      ffprobe_path=None, queue=None, lang="ja"):
    """設定を見て作業フォルダを作る (または既存のを空にする)。

    戻り値: TempWorkspace
    """
    cfg = read_storage_config(config_data)
    mode = cfg["mode"]
    scale = 2
    try:
        scale = int(config_data.get("scale", 2))
    except Exception:
        pass

    # 前回の残骸 (ディスク側) は常に掃除する
    remove_legacy(app_dir, queue, lang)

    if mode == RAM_MODE:
        place, fstype, auto = pick_ram_location(cfg["ram_path"])
        if not place:
            if lang == "ja":
                info("[WARN] メモリディスク (tmpfs / RAMディスク) が見つかりません。"
                     "ディスク上の ./temp を使います。", queue)
                info("       Linuxなら /dev/shm、WindowsならImDisk等のRAMディスクを"
                     "用意するとRAM上で処理できます (configの ram_temp_path でも指定可)。", queue)
            else:
                info("[WARN] No memory disk (tmpfs / RAM disk) found. "
                     "Falling back to ./temp on disk.", queue)
                info("       On Linux /dev/shm is used automatically; on Windows install "
                     "a RAM disk (e.g. ImDisk) or set ram_temp_path in config.", queue)
            return TempWorkspace(os.path.join(app_dir, "temp"), DISK_MODE)

        # 安全策: materialフォルダやアプリフォルダ自体を作業場所にしない
        place_abs = os.path.abspath(place)
        if _is_same_or_inside(place_abs, app_dir) or _is_same_or_inside(place_abs, material_folder):
            if lang == "ja":
                info(f"[WARN] ram_temp_path に指定した {place} は使えません。"
                     "ディスク上の ./temp を使います。", queue)
            else:
                info(f"[WARN] ram_temp_path {place} is not usable. Using ./temp on disk.", queue)
            return TempWorkspace(os.path.join(app_dir, "temp"), DISK_MODE)

        workspace_root = os.path.join(place_abs, WORKSPACE_NAME)
        free = free_bytes(place)
        ram_free = available_ram_bytes()
        usable = min(free, ram_free) if ram_free else free

        video = find_material_video(material_folder)
        need = estimate_need_bytes(video, scale, ffprobe_path) if video else None

        if need is not None and need > usable:
            if lang == "ja":
                info(f"[WARN] 必要そうな容量 約{_gb(need)} / メモリディスク空き 約{_gb(usable)}。"
                     "メモリに収まらないため、ディスク上の ./temp を使います。", queue)
                info("       設定で「SSD / HDD」を選ぶか、メモリを増やす / 間引き・倍率を"
                     "調整してください。", queue)
            else:
                info(f"[WARN] Estimated need ~{_gb(need)} but only {_gb(usable)} free in the "
                     "memory disk. Falling back to ./temp on disk.", queue)
            return TempWorkspace(os.path.join(app_dir, "temp"), DISK_MODE)

        ws = TempWorkspace(workspace_root, RAM_MODE, fstype)
        ws.remove_contents()
        info(ws.describe(lang), queue)
        if need is not None:
            info((f"中間ファイルの目安 約{_gb(need)} / 空き 約{_gb(usable)}" if lang == "ja"
                  else f"Estimated intermediate size ~{_gb(need)} / free {_gb(usable)}"), queue)
        return ws

    # ディスクモード
    ws = TempWorkspace(os.path.join(app_dir, "temp"), DISK_MODE)
    ws.remove_contents()
    info(ws.describe(lang), queue)
    return ws


def cleanup_workspace(workspace, keep_temp, queue=None, lang="ja"):
    """encode 終了後の後始末。keep_temp が真なら残す。"""
    keep = str(keep_temp).strip().lower() in ("1", "true", "yes", "on")
    if keep:
        info(("tempフォルダを残します。" if lang == "ja"
              else "Leaving temp folder as is."), queue)
        if workspace.is_ram:
            info(("注意: メモリ上に残しています。確保したメモリはアプリを終了すると解放されます。"
                  if lang == "ja"
                  else "Note: kept in memory. The RAM it holds is released when the app exits."), queue)
        return
    workspace.remove_contents()
    if not workspace.is_ram:
        # ディスクモードはフォルダごと消す (従来動作)
        workspace.remove()
    info(("一時フォルダを削除しました。" if lang == "ja"
          else "Temp folder removed."), queue)
    if workspace.is_ram:
        info(("メモリは解放されました。" if lang == "ja"
              else "Memory has been released."), queue)
