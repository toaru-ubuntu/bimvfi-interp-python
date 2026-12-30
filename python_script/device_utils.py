"""GPU device detection isolated from the GUI parent process.

The parent GUI must not import torch just to populate its settings window.
``detect_devices`` therefore starts a short-lived Python subprocess and returns
JSON data.  Visibility variables are deliberately left untouched so the
subprocess sees the same devices as the application.
"""

import json
import os
import subprocess
import sys


# The marker makes it possible to ignore warnings printed by torch/SYCL.
_DETECTION_SCRIPT = r'''
import json
import torch

devices = []


def _integer(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _add_device(devices, spec, backend, index, name, properties,
                integrated=None, compute_units=None):
    try:
        memory = getattr(properties, "total_memory", None)
        if memory is None:
            memory = getattr(properties, "totalMemory", 0)
    except Exception:
        memory = 0
    try:
        name = str(name or getattr(properties, "name", None) or spec)
    except Exception:
        name = spec
    if integrated is None:
        try:
            integrated = getattr(properties, "is_integrated_gpu", None)
        except Exception:
            integrated = None
    if compute_units is None:
        for attribute in ("compute_units", "max_compute_units", "multi_processor_count"):
            try:
                compute_units = getattr(properties, attribute, None)
                if compute_units is not None:
                    break
            except Exception:
                pass
    try:
        integrated = None if integrated is None else bool(integrated)
    except Exception:
        integrated = None
    devices.append({
        "id": spec,
        "spec": spec,
        "backend": backend,
        "index": int(index),
        "name": name,
        "raw_name": name,
        "display_name": name,
        "total_memory_bytes": _integer(memory),
        "is_integrated_gpu": integrated,
        "is_integrated": integrated,
        "compute_units": None if compute_units is None else _integer(compute_units, -1),
    })


try:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        for index in range(torch.xpu.device_count()):
            spec = "xpu:%d" % index
            properties = None
            name = spec
            try:
                properties = torch.xpu.get_device_properties(index)
                name = torch.xpu.get_device_name(index)
            except Exception:
                # Keep the device visible even when one property is unavailable.
                try:
                    properties = torch.xpu.get_device_properties(index)
                except Exception:
                    properties = None
            if properties is None:
                class _EmptyProperties:
                    pass
                properties = _EmptyProperties()
            _add_device(devices, spec, "xpu", index, name, properties)
except Exception:
    pass

try:
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            spec = "cuda:%d" % index
            properties = None
            name = spec
            try:
                properties = torch.cuda.get_device_properties(index)
                name = torch.cuda.get_device_name(index)
            except Exception:
                try:
                    properties = torch.cuda.get_device_properties(index)
                except Exception:
                    properties = None
            if properties is None:
                class _EmptyProperties:
                    pass
                properties = _EmptyProperties()
            _add_device(devices, spec, "cuda", index, name, properties)
except Exception:
    pass

print("JSON:" + json.dumps(devices, ensure_ascii=False))
'''


def detect_devices(timeout=14):
    """Return ``(devices, error)`` without importing torch in this process.

    Each device contains ``id``/``spec``, ``backend``, ``index``, ``name``,
    ``raw_name``, ``total_memory_bytes``, ``vram_gib``, ``is_integrated_gpu``
    and (when available) ``compute_units``.  Detection errors are returned as
    the second value rather than raised into the GUI thread.
    """
    env = os.environ.copy()
    # Some Intel runtimes need this to expose device properties.  setdefault is
    # important: an explicitly configured value must remain authoritative.
    env.setdefault("ZES_ENABLE_SYSMAN", "1")
    try:
        result = subprocess.run(
            [sys.executable, "-c", _DETECTION_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return [], "device detection timed out after %ss" % timeout
    except Exception as exc:  # GUI must remain usable if a subprocess cannot start.
        return [], "device detection failed to start: %s" % exc

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[-500:]
        return [], "device detection exited %s: %s" % (result.returncode, detail)

    for line in reversed((result.stdout or "").splitlines()):
        if not line.startswith("JSON:"):
            continue
        try:
            payload = json.loads(line[5:])
            # Accept a dict as well as the list emitted by _DETECTION_SCRIPT;
            # this also makes replacing the detector in tests straightforward.
            devices = payload.get("devices", []) if isinstance(payload, dict) else payload
            if not isinstance(devices, list):
                raise ValueError("device list is not a list")
            normalized = []
            for device in devices:
                if not isinstance(device, dict) or not device.get("id"):
                    continue
                item = dict(device)
                spec = str(item["id"])
                item["id"] = spec
                item["spec"] = spec
                item.setdefault("backend", spec.split(":", 1)[0])
                item.setdefault("index", int(spec.rsplit(":", 1)[1]))
                item.setdefault("name", item.get("raw_name", spec))
                item.setdefault("raw_name", item["name"])
                item.setdefault("display_name", item["name"])
                item["total_memory_bytes"] = int(item.get("total_memory_bytes") or 0)
                item["vram_gib"] = item["total_memory_bytes"] / (1024 ** 3)
                integrated = item.get("is_integrated_gpu", item.get("is_integrated"))
                item["is_integrated_gpu"] = integrated
                item["is_integrated"] = integrated
                normalized.append(item)
            return normalized, None
        except Exception as exc:  # malformed JSON must not crash the GUI
            return [], "device detection returned invalid JSON: %s" % exc
    return [], "device detection produced no JSON result"
