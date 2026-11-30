"""Vulkan GPU discovery from ``vulkaninfo`` (AMD and Intel GPUs on Windows and Linux).

Noelle's PyTorch runtime cannot use Vulkan, but llama.cpp can: its Vulkan build offloads GGUF
layers to any Vulkan 1.2+ GPU. On machines without CUDA or Metal this module finds those GPUs
so the hardware profile can show them and hint the llama.cpp backend.

Detection runs ``vulkaninfo --summary`` only when the tool is installed (GPU drivers ship it on
Windows; ``vulkan-tools`` on Linux), with a short timeout, and keeps whatever it printed before
the timeout. The summary has no memory sizes, so for a discrete GPU the full ``vulkaninfo``
output is read for its device-local memory heap (VRAM); otherwise ``memory_bytes`` is None.
CPU implementations (llvmpipe, SwiftShader) are not GPUs and are left out. Pure Python: no Qt,
no torch, safe in the desktop shell and in the worker.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable

log = logging.getLogger("noelle.hardware")

DEFAULT_TIMEOUT_S = 2.0
TOOL = "vulkaninfo"
DEVICE_TYPES = {"DISCRETE_GPU": "discrete", "INTEGRATED_GPU": "integrated", "VIRTUAL_GPU": "virtual",
                "CPU": "cpu", "OTHER": "other"}
GPU_TYPES = ("discrete", "integrated", "virtual")
VENDORS = {0x1002: "AMD", 0x1022: "AMD", 0x10DE: "NVIDIA", 0x8086: "Intel", 0x13B5: "ARM", 0x5143: "Qualcomm",
           0x106B: "Apple", 0x1010: "Imagination", 0x14E4: "Broadcom", 0x1AE0: "Google", 0x10005: "Mesa",
           0x1414: "Microsoft"}

_GPU_HEADER = re.compile(r"^\s*GPU\s*(\d+)\s*:\s*$")
_KEY_VALUE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
_HEAP_HEADER = re.compile(r"^\s*memoryHeaps\s*\[\s*(\d+)\s*\]\s*:?\s*$")
_HEAP_SIZE = re.compile(r"^\s*size\s*=\s*(\d+)")
_STRUCT_HEADER = re.compile(r"^\s*(?:Vk\w+|memoryTypes\b).*$")
_ZERO_UUID = re.compile(r"^[0-]+$")

Runner = Callable[[list[str], float], str]


@dataclass(frozen=True)
class VulkanDevice:
    index: int  # GPU<index> in vulkaninfo's listing
    name: str
    device_type: str  # discrete | integrated | virtual | cpu | other
    vendor: str | None = None
    vendor_id: int | None = None
    device_id: int | None = None
    driver: str | None = None
    api_version: str | None = None
    memory_bytes: int | None = None  # largest device-local heap (VRAM on discrete GPUs), when known
    uuid: str | None = None

    @property
    def is_gpu(self) -> bool:
        return self.device_type in GPU_TYPES

    def describe(self) -> str:
        """``AMD Radeon RX 7900 XTX (discrete, 24.0 GB)``."""
        details = [self.device_type]
        if self.memory_bytes:
            details.append(f"{self.memory_bytes / 1024 ** 3:.1f} GB")
        return f"{self.name} ({', '.join(details)})"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_vulkaninfo(text: str) -> list[VulkanDevice]:
    """Every device in ``vulkaninfo --summary`` (or full ``vulkaninfo``) output, in listing order.

    Tolerant of CRLF line endings, tabs or spaces, version suffixes (``1.3.274 (4206866)``) and
    output cut short by a timeout; memory heaps are read when the text has them (full output).
    """
    fields: dict[int, dict[str, str]] = {}
    heaps: dict[int, dict[int, dict[str, Any]]] = {}
    current: int | None = None
    heap: int | None = None
    for line in (text or "").splitlines():
        header = _GPU_HEADER.match(line)
        if header:
            current, heap = int(header.group(1)), None
            fields.setdefault(current, {})
            continue
        if current is None:
            continue
        heap_header = _HEAP_HEADER.match(line)
        if heap_header:
            heap = int(heap_header.group(1))
            heaps.setdefault(current, {})[heap] = {"size": None, "local": False}
            continue
        if heap is not None:
            size = _HEAP_SIZE.match(line)
            if size:
                heaps[current][heap]["size"] = int(size.group(1))
                continue
            if "MEMORY_HEAP_DEVICE_LOCAL_BIT" in line:
                heaps[current][heap]["local"] = True
                continue
            if _STRUCT_HEADER.match(line):
                heap = None
        pair = _KEY_VALUE.match(line)
        if pair and heap is None:
            fields[current].setdefault(pair.group(1), pair.group(2))  # the first value (device properties) wins
    devices = []
    for index in sorted(fields):
        values = fields[index]
        name = values.get("deviceName", "").strip()
        if not name:
            continue
        local = [h["size"] for h in heaps.get(index, {}).values() if h["local"] and h["size"]]
        vendor_id = _hex(values.get("vendorID"))
        uuid = (values.get("deviceUUID") or "").strip() or None
        devices.append(VulkanDevice(
            index=index, name=name, device_type=_device_type(values.get("deviceType")),
            vendor=VENDORS.get(vendor_id) if vendor_id is not None else None, vendor_id=vendor_id,
            device_id=_hex(values.get("deviceID")),
            driver=(values.get("driverName") or values.get("driverInfo") or "").strip() or None,
            api_version=(values.get("apiVersion") or "").split(" ")[0] or None,
            memory_bytes=max(local) if local else None,
            uuid=None if uuid is None or _ZERO_UUID.match(uuid) else uuid))
    return devices


def gpus(devices: list[VulkanDevice]) -> list[VulkanDevice]:
    """Real GPUs only (no CPU implementations), one entry per physical GPU, best first."""
    seen: set[Any] = set()
    unique = []
    for device in devices:
        if not device.is_gpu:
            continue
        key = device.uuid or (device.vendor_id, device.device_id, device.name)
        if key in seen:  # the same GPU exposed by two drivers (e.g. RADV and AMDVLK)
            continue
        seen.add(key)
        unique.append(device)
    rank = {kind: position for position, kind in enumerate(GPU_TYPES)}
    return sorted(unique, key=lambda d: (rank[d.device_type], -(d.memory_bytes or 0), d.index))


def detect(timeout: float = DEFAULT_TIMEOUT_S, *, memory: bool = True, runner: Runner | None = None,
           which: Callable[[str], str | None] | None = None) -> list[VulkanDevice]:
    """Vulkan GPUs on this machine, best first; [] when ``vulkaninfo`` is missing or finds none.

    ``memory`` reads the device-local heap size of discrete GPUs from the full output (one more
    short ``vulkaninfo`` run); integrated GPUs share system memory and are not looked up.
    """
    binary = (which or shutil.which)(TOOL)
    if not binary:
        return []
    run = runner or run_tool
    found = gpus(parse_vulkaninfo(run([binary, "--summary"], timeout)))
    if memory and any(d.device_type == "discrete" and d.memory_bytes is None for d in found):
        detailed = {d.index: d for d in parse_vulkaninfo(run([binary], timeout))}
        found = gpus([_with_memory(d, detailed.get(d.index)) for d in found])
    if found:
        log.info("Vulkan GPUs: %s", "; ".join(d.describe() for d in found))
    return found


def best(devices: list[VulkanDevice]) -> VulkanDevice | None:
    ranked = gpus(devices)
    return ranked[0] if ranked else None


def run_tool(args: list[str], timeout: float) -> str:
    """stdout of a short-lived tool; on a timeout, whatever it printed before (never raises)."""
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                              errors="replace", **kwargs).stdout or ""
    except subprocess.TimeoutExpired as exc:  # e.g. a driver that hangs after listing the devices
        partial = exc.stdout if exc.stdout is not None else exc.output
        if isinstance(partial, bytes):
            return partial.decode("utf-8", errors="replace")
        return partial or ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def _with_memory(device: VulkanDevice, detailed: VulkanDevice | None) -> VulkanDevice:
    if detailed is None or detailed.memory_bytes is None or detailed.name != device.name:
        return device
    return replace(device, memory_bytes=detailed.memory_bytes)


def _device_type(value: str | None) -> str:
    text = (value or "").upper()
    for marker, kind in DEVICE_TYPES.items():
        if marker in text:
            return kind
    return "other"


def _hex(value: str | None) -> int | None:
    text = (value or "").strip().split(" ")[0]
    if not text:
        return None
    try:
        return int(text, 16) if text.lower().startswith("0x") else int(text)
    except ValueError:
        return None
