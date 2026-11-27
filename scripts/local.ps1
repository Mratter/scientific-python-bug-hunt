# Dot-source from the repository root before installing or running campaign code.
$campaignRoot = (Resolve-Path "$PSScriptRoot/..").Path
$env:UV_CACHE_DIR = "E:/Flagships/_cache/uv"  # shared cache (AGENTS.md, Bandwidth)
$env:UV_TOOL_DIR = "$campaignRoot/.cache/tools"
$env:UV_PYTHON_DOWNLOADS = "never"
$env:UV_LINK_MODE = "hardlink"
$env:UV_CONCURRENT_INSTALLS = "4"
$env:UV_CONCURRENT_DOWNLOADS = "4"
$env:UV_CONCURRENT_BUILDS = "1"
$env:CMAKE_BUILD_PARALLEL_LEVEL = "4"
$env:MAX_JOBS = "4"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:TEMP = "$campaignRoot/.cache/tmp"
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = "$campaignRoot/.cache/matplotlib"
$env:XDG_CACHE_HOME = "$campaignRoot/.cache"
$env:TORCH_HOME = "$campaignRoot/.cache/torch"
$env:CUDA_CACHE_PATH = "$campaignRoot/.cache/cuda"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
