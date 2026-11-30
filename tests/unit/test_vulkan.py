"""Vulkan GPU detection from vulkaninfo output (fixtures modelled on real `vulkaninfo --summary` runs);
CUDA and Metal detection stay as they were."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from noelle.app.services import hardware_manager as hm
from noelle.runtime import devices, vulkan

# Ubuntu 24.04, Mesa RADV on an RX 6700 XT, plus the llvmpipe software rasterizer.
LINUX_RADV_SUMMARY = """\
==========
VULKANINFO
==========

Vulkan Instance Version: 1.3.275


Instance Extensions: count = 24
-------------------------------
VK_EXT_acquire_drm_display             : extension revision 1
VK_EXT_debug_report                    : extension revision 10
VK_EXT_debug_utils                     : extension revision 2
VK_KHR_get_physical_device_properties2 : extension revision 2
VK_KHR_surface                         : extension revision 25
VK_KHR_wayland_surface                 : extension revision 6
VK_KHR_xcb_surface                     : extension revision 6

Instance Layers: count = 3
--------------------------
VK_LAYER_INTEL_nullhw       INTEL NULL HW                1.1.73   version 1
VK_LAYER_MESA_device_select Linux device selection layer 1.3.211  version 1
VK_LAYER_MESA_overlay       Mesa Overlay layer           1.3.211  version 1

Devices:
========
GPU0:
\tapiVersion         = 1.3.274
\tdriverVersion      = 24.0.5
\tvendorID           = 0x1002
\tdeviceID           = 0x73df
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = AMD Radeon RX 6700 XT (RADV NAVI22)
\tdriverID           = DRIVER_ID_MESA_RADV
\tdriverName         = radv
\tdriverInfo         = Mesa 24.0.5-1ubuntu1
\tconformanceVersion = 1.3.0.0
\tdeviceUUID         = 00000000-0300-0000-0000-000000000000
\tdriverUUID         = 414d442d-4d45-5341-2d44-525600000000
GPU1:
\tapiVersion         = 1.3.274
\tdriverVersion      = 0.0.1
\tvendorID           = 0x10005
\tdeviceID           = 0x0000
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 17.0.6, 256 bits)
\tdriverID           = DRIVER_ID_MESA_LLVMPIPE
\tdriverName         = llvmpipe
\tdriverInfo         = Mesa 24.0.5-1ubuntu1 (LLVM 17.0.6)
\tconformanceVersion = 1.3.1.1
\tdeviceUUID         = 6d657361-3234-2e30-2e35-2d3175627500
\tdriverUUID         = 6c6c766d-7069-7065-5555-494400000000
"""

# The same machine, full `vulkaninfo` output, trimmed to the parts the parser reads around them.
LINUX_RADV_FULL = """\
==========
VULKANINFO
==========

Vulkan Instance Version: 1.3.275

Presentable Surfaces:
=====================
GPU id : 0 (AMD Radeon RX 6700 XT (RADV NAVI22)) [VK_KHR_xcb_surface]:
\tSurface type = VK_KHR_xcb_surface

Device Properties and Extensions:
=================================
GPU0:
VkPhysicalDeviceProperties:
---------------------------
\tapiVersion        = 1.3.274 (4206866)
\tdriverVersion     = 24.0.5 (100663301)
\tvendorID          = 0x1002
\tdeviceID          = 0x73df
\tdeviceType        = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName        = AMD Radeon RX 6700 XT (RADV NAVI22)
\tpipelineCacheUUID = 4d455341-2d44-4552-4545-202000000000

VkPhysicalDeviceLimits:
-----------------------
\t\tmaxImageDimension1D = 16384
\t\tmaxMemoryAllocationCount = 4294967295

VkPhysicalDeviceMemoryProperties:
=================================
memoryHeaps: count = 2
\tmemoryHeaps[0]:
\t\tsize   = 12868124672 (0x2ff000000) (11.98 GiB)
\t\tbudget = 12305035264 (0x2dd700000) (11.46 GiB)
\t\tusage  = 0 (0x00000000) (0.00 B)
\t\tflags: count = 1
\t\t\tMEMORY_HEAP_DEVICE_LOCAL_BIT
\tmemoryHeaps[1]:
\t\tsize   = 16621223936 (0x3debfc000) (15.48 GiB)
\t\tbudget = 16496246784 (0x3d73ea000) (15.36 GiB)
\t\tusage  = 0 (0x00000000) (0.00 B)
\t\tflags:
\t\t\tNone
memoryTypes: count = 11
\tmemoryTypes[0]:
\t\theapIndex     = 0
\t\tpropertyFlags = 0x0001: count = 1
\t\t\tMEMORY_PROPERTY_DEVICE_LOCAL_BIT
\t\tsize = 999

VkPhysicalDeviceDriverProperties:
---------------------------------
\tdriverID           = DRIVER_ID_MESA_RADV
\tdriverName         = radv

GPU1:
VkPhysicalDeviceProperties:
---------------------------
\tapiVersion        = 1.3.274 (4206866)
\tvendorID          = 0x10005
\tdeviceType        = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName        = llvmpipe (LLVM 17.0.6, 256 bits)

VkPhysicalDeviceMemoryProperties:
=================================
memoryHeaps: count = 1
\tmemoryHeaps[0]:
\t\tsize   = 33242447872 (0x7bd7f8000) (30.96 GiB)
\t\tflags: count = 1
\t\t\tMEMORY_HEAP_DEVICE_LOCAL_BIT
"""

# Windows 11, AMD Adrenalin driver's vulkaninfo: RX 7900 XTX plus the CPU's Intel UHD 770 (CRLF).
WINDOWS_AMD_INTEL_SUMMARY = """\
==========
VULKANINFO
==========

Vulkan Instance Version: 1.3.280


Instance Extensions: count = 13
-------------------------------
VK_EXT_debug_report                    : extension revision 10
VK_KHR_win32_surface                   : extension revision 6

Instance Layers: count = 2
--------------------------
VK_LAYER_AMD_switchable_graphics_64 AMD switchable graphics layer 1.3.280  version 1
VK_LAYER_OBS_HOOK                   Open Broadcaster Software hook 1.3.216  version 1

Devices:
========
GPU0:
\tapiVersion         = 1.3.280
\tdriverVersion      = 2.0.302
\tvendorID           = 0x1002
\tdeviceID           = 0x744c
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = AMD Radeon RX 7900 XTX
\tdriverID           = DRIVER_ID_AMD_PROPRIETARY
\tdriverName         = AMD proprietary driver
\tdriverInfo         = 24.5.1 (AMD proprietary shader compiler)
\tconformanceVersion = 1.3.5.0
\tdeviceUUID         = 00000000-0300-0000-0000-000000000000
\tdriverUUID         = 414d442d-5749-4e2d-4452-560000000000
GPU1:
\tapiVersion         = 1.3.280
\tdriverVersion      = 101.5522
\tvendorID           = 0x8086
\tdeviceID           = 0x4680
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Intel(R) UHD Graphics 770
\tdriverID           = DRIVER_ID_INTEL_PROPRIETARY_WINDOWS
\tdriverName         = Intel Corporation
\tdriverInfo         = 101.5522
\tconformanceVersion = 1.3.6.0
\tdeviceUUID         = 86800046-0c00-0000-0002-000000000000
\tdriverUUID         = 32302e31-392e-3135-2e35-353232000000
""".replace("\n", "\r\n")

# Fedora laptop: Intel Arc A770 listed twice (Mesa ANV and a second ICD) and a Tiger Lake iGPU.
LINUX_ARC_DUPLICATE_SUMMARY = """\
Devices:
========
GPU0:
    apiVersion         = 1.3.289
    vendorID           = 0x8086
    deviceID           = 0x56a0
    deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    deviceName         = Intel(R) Arc(tm) A770 Graphics (DG2)
    driverName         = Intel open-source Mesa driver
    deviceUUID         = 8680a056-0800-0000-0300-000000000000
GPU1:
    apiVersion         = 1.3.289
    vendorID           = 0x8086
    deviceID           = 0x9a49
    deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    deviceName         = Intel(R) Xe Graphics (TGL GT2)
    driverName         = Intel open-source Mesa driver
    deviceUUID         = 8680499a-0100-0000-0002-000000000000
GPU2:
    apiVersion         = 1.3.250
    vendorID           = 0x8086
    deviceID           = 0x56a0
    deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    deviceName         = Intel(R) Arc(tm) A770 Graphics (DG2)
    driverName         = Intel Corporation
    deviceUUID         = 8680a056-0800-0000-0300-000000000000
"""

VM_SOFTWARE_ONLY = """\
Devices:
========
GPU0:
\tapiVersion         = 1.3.274
\tvendorID           = 0x10005
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 17.0.6, 256 bits)
"""

NO_DRIVER = """\
ERROR: [Loader Message] Code 0 : vkCreateInstance: Found no drivers!
Cannot create Vulkan instance.
This problem is often caused by a faulty installation of the Vulkan driver or attempting to use a GPU that does not
support Vulkan.
ERROR at /build/vulkan-tools/vulkaninfo/vulkaninfo.h:573:vkCreateInstance failed with ERROR_INCOMPATIBLE_DRIVER
"""

GB = 1024 ** 3


class Runner:
    """Stands in for running vulkaninfo: the summary and the full output are canned."""

    def __init__(self, summary: str, full: str = "") -> None:
        self.outputs = {"--summary": summary, "": full}
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], timeout: float) -> str:
        self.calls.append(list(args))
        assert timeout <= 5.0
        return self.outputs["--summary" if "--summary" in args else ""]


def which_vulkaninfo(name: str) -> str | None:
    return "/usr/bin/vulkaninfo" if name == "vulkaninfo" else None


# =============================================================================== parser
def test_parses_linux_summary() -> None:
    gpu, cpu = vulkan.parse_vulkaninfo(LINUX_RADV_SUMMARY)
    assert gpu == vulkan.VulkanDevice(index=0, name="AMD Radeon RX 6700 XT (RADV NAVI22)", device_type="discrete",
                                      vendor="AMD", vendor_id=0x1002, device_id=0x73DF, driver="radv",
                                      api_version="1.3.274", memory_bytes=None,
                                      uuid="00000000-0300-0000-0000-000000000000")
    assert cpu.device_type == "cpu" and not cpu.is_gpu and cpu.vendor == "Mesa"
    assert vulkan.gpus([gpu, cpu]) == [gpu]


def test_parses_windows_summary_with_crlf_and_two_gpus() -> None:
    devices_found = vulkan.parse_vulkaninfo(WINDOWS_AMD_INTEL_SUMMARY)
    assert [(d.name, d.device_type, d.vendor, d.driver) for d in devices_found] == [
        ("AMD Radeon RX 7900 XTX", "discrete", "AMD", "AMD proprietary driver"),
        ("Intel(R) UHD Graphics 770", "integrated", "Intel", "Intel Corporation")]
    assert devices_found[1].device_id == 0x4680 and devices_found[1].api_version == "1.3.280"


def test_full_output_gives_the_device_local_heap() -> None:
    gpu, cpu = vulkan.parse_vulkaninfo(LINUX_RADV_FULL)
    assert gpu.memory_bytes == 12868124672 and gpu.api_version == "1.3.274" and gpu.driver == "radv"
    assert cpu.memory_bytes == 33242447872  # parsed, but a CPU device is never reported as a GPU
    assert gpu.describe() == "AMD Radeon RX 6700 XT (RADV NAVI22) (discrete, 12.0 GB)"


def test_the_same_gpu_from_two_drivers_is_listed_once_and_discrete_comes_first() -> None:
    found = vulkan.gpus(vulkan.parse_vulkaninfo(LINUX_ARC_DUPLICATE_SUMMARY))
    assert [(d.index, d.name) for d in found] == [(0, "Intel(R) Arc(tm) A770 Graphics (DG2)"),
                                                 (1, "Intel(R) Xe Graphics (TGL GT2)")]
    integrated_first = vulkan.parse_vulkaninfo(WINDOWS_AMD_INTEL_SUMMARY)[::-1]
    assert vulkan.best(integrated_first).name == "AMD Radeon RX 7900 XTX"  # type: ignore[union-attr]


@pytest.mark.parametrize("text", [VM_SOFTWARE_ONLY, NO_DRIVER, "", "garbage\n= = =\nGPU:\n", "GPU0:\n\tdeviceName ="])
def test_no_gpu_outputs(text: str) -> None:
    assert vulkan.gpus(vulkan.parse_vulkaninfo(text)) == []


def test_output_cut_short_keeps_complete_devices() -> None:
    cut = WINDOWS_AMD_INTEL_SUMMARY[:WINDOWS_AMD_INTEL_SUMMARY.index("GPU1:")]
    assert [d.name for d in vulkan.parse_vulkaninfo(cut)] == ["AMD Radeon RX 7900 XTX"]


# ============================================================================== detection
def test_detect_reads_vram_of_discrete_gpus_from_the_full_output() -> None:
    runner = Runner(LINUX_RADV_SUMMARY, LINUX_RADV_FULL)
    (gpu,) = vulkan.detect(runner=runner, which=which_vulkaninfo)
    assert gpu.name.startswith("AMD Radeon RX 6700 XT") and gpu.memory_bytes == 12868124672
    assert runner.calls == [["/usr/bin/vulkaninfo", "--summary"], ["/usr/bin/vulkaninfo"]]
    quick = Runner(LINUX_RADV_SUMMARY, LINUX_RADV_FULL)
    assert vulkan.detect(runner=quick, which=which_vulkaninfo, memory=False)[0].memory_bytes is None
    assert len(quick.calls) == 1


def test_detect_skips_the_full_run_for_integrated_only_machines() -> None:
    summary = WINDOWS_AMD_INTEL_SUMMARY.split("GPU0:")[0] + "GPU1:" + WINDOWS_AMD_INTEL_SUMMARY.split("GPU1:")[1]
    runner = Runner(summary)
    (gpu,) = vulkan.detect(runner=runner, which=which_vulkaninfo)
    assert gpu.device_type == "integrated" and len(runner.calls) == 1


def test_detect_without_vulkaninfo_runs_nothing() -> None:
    runner = Runner(LINUX_RADV_SUMMARY)
    assert vulkan.detect(runner=runner, which=lambda _name: None) == [] and runner.calls == []


def test_run_tool_keeps_partial_output_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def hanging(args: list[str], **kwargs: Any) -> Any:
        calls.append(kwargs)
        raise subprocess.TimeoutExpired(args, kwargs["timeout"], output=LINUX_RADV_SUMMARY.encode())

    monkeypatch.setattr(vulkan.subprocess, "run", hanging)
    assert vulkan.run_tool(["vulkaninfo", "--summary"], 2.0) == LINUX_RADV_SUMMARY
    assert calls[0]["stdin"] == subprocess.DEVNULL and calls[0]["timeout"] == 2.0

    def missing(args: list[str], **kwargs: Any) -> Any:
        raise FileNotFoundError(args[0])

    monkeypatch.setattr(vulkan.subprocess, "run", missing)
    assert vulkan.run_tool(["vulkaninfo"], 2.0) == ""


def test_run_tool_hides_the_console_window_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(vulkan.sys, "platform", "win32")
    monkeypatch.setattr(vulkan.subprocess, "run", lambda args, **kw: seen.append(kw) or subprocess.CompletedProcess(
        args, 0, stdout="ok"))
    assert vulkan.run_tool(["vulkaninfo", "--summary"], 2.0) == "ok"
    assert seen[0]["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


# ======================================================================= hardware profile
def test_linux_amd_machine_reports_the_vulkan_gpu_next_to_the_cpu_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner(LINUX_RADV_SUMMARY, LINUX_RADV_FULL)
    monkeypatch.setattr(hm.shutil, "which", which_vulkaninfo)
    monkeypatch.setattr(hm.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hm.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hm.platform, "processor", lambda: "x86_64")
    monkeypatch.setattr(hm, "_run_tool", runner)
    gpu = hm.detect_gpu()
    assert gpu.kind == "cpu" and gpu.name == "x86_64" and gpu.total_memory is None  # PyTorch still runs on the CPU
    assert [d.name for d in gpu.vulkan] == ["AMD Radeon RX 6700 XT (RADV NAVI22)"]
    assert gpu.llama_backend == "vulkan"
    assert gpu.describe() == "x86_64 · Vulkan GPU: AMD Radeon RX 6700 XT (RADV NAVI22) (discrete, 12.0 GB)"

    monkeypatch.setattr(hm, "detect_gpu", lambda: gpu)
    profile = hm.probe_profile(backends=None)
    assert profile.device == "cpu" and profile.budget.device == "cpu"  # the memory budget is unchanged
    assert profile.backends["vulkan"] is True and profile.bandwidth_gbps is None
    assert "vulkan" not in hm.probe_profile(backends={"transformers": True}).backends


def test_windows_machine_without_vulkaninfo_is_a_plain_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner(WINDOWS_AMD_INTEL_SUMMARY)
    monkeypatch.setattr(hm.shutil, "which", lambda _name: None)
    monkeypatch.setattr(hm.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hm, "_run_tool", runner)
    gpu = hm.detect_gpu()
    assert gpu.kind == "cpu" and gpu.vulkan == [] and gpu.llama_backend == "cpu" and runner.calls == []
    assert gpu.describe() == gpu.name


def test_cuda_and_metal_detection_never_query_vulkan(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner(WINDOWS_AMD_INTEL_SUMMARY)
    monkeypatch.setattr(hm, "_run_tool", runner)
    monkeypatch.setattr(hm.shutil, "which", lambda name: f"/usr/bin/{name}")  # nvidia-smi and vulkaninfo exist
    monkeypatch.setattr(hm, "_run", lambda args, timeout=2.0: "NVIDIA GeForce RTX 3090, 24576\n")
    cuda = hm.detect_gpu()
    assert (cuda.kind, cuda.name, cuda.total_memory) == ("cuda", "NVIDIA GeForce RTX 3090", 24576 * 1024 * 1024)
    assert cuda.vulkan == [] and cuda.llama_backend == "cuda"

    monkeypatch.setattr(hm.shutil, "which", lambda name: "/usr/bin/vulkaninfo" if name == "vulkaninfo" else None)
    monkeypatch.setattr(hm.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hm.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hm, "_run", lambda args, timeout=2.0: '"model" = "Apple M9"\n"gpu-core-count" = 40')
    metal = hm.detect_gpu()
    assert (metal.kind, metal.name, metal.cores) == ("mps", "Apple M9 GPU", 40)
    assert metal.vulkan == [] and metal.llama_backend == "metal"

    monkeypatch.setattr(hm.platform, "machine", lambda: "x86_64")  # Intel Mac: MoltenVK is not probed
    assert hm.detect_gpu().vulkan == []
    assert runner.calls == []


def test_a_broken_vulkan_stack_never_breaks_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_args: list[str], _timeout: float) -> str:
        raise RuntimeError("driver crashed")

    monkeypatch.setattr(hm.shutil, "which", which_vulkaninfo)
    monkeypatch.setattr(hm.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hm, "_run_tool", boom)
    gpu = hm.detect_gpu()
    assert gpu.kind == "cpu" and gpu.vulkan == []


# ============================================================================ worker side
def test_worker_llama_backend_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    devices.vulkan_devices.cache_clear()
    monkeypatch.setattr(devices.platform, "system", lambda: "Linux")
    monkeypatch.setattr(devices.shutil, "which", which_vulkaninfo)
    monkeypatch.setattr(vulkan, "run_tool", Runner(WINDOWS_AMD_INTEL_SUMMARY))
    try:
        found = devices.vulkan_devices()
        assert [d["name"] for d in found] == ["AMD Radeon RX 7900 XTX", "Intel(R) UHD Graphics 770"]
        assert devices.llama_cpp_backend("cpu") == "vulkan"
        assert devices.llama_cpp_backend("cuda") == "cuda" and devices.llama_cpp_backend("mps") == "metal"
        assert devices.resolve_device("cpu") == "cpu"  # the PyTorch device is never Vulkan

        class FakeTorch:
            __version__ = "2.9.0"
            cuda = type("cuda", (), {"is_available": staticmethod(lambda: False)})
            backends = type("backends", (), {"mps": type("mps", (), {"is_available": staticmethod(lambda: False)})})

        monkeypatch.setattr(devices, "_torch", lambda: FakeTorch)
        info = devices.runtime_info()
        assert info["llama_backend"] == "vulkan" and info["vulkan"][0]["device_type"] == "discrete"
    finally:
        devices.vulkan_devices.cache_clear()
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    try:
        assert devices.vulkan_devices() == () and devices.llama_cpp_backend("cpu") == "cpu"
    finally:
        devices.vulkan_devices.cache_clear()
