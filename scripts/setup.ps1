param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$Python = 'python',
    [string]$LlamaServer = 'build/llama-b10159-cuda13/llama-server.exe',
    [switch]$InstallDependencies,
    [switch]$Launch,
    [int]$Port = 8765
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $root
try {
    if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) {
        throw "Model file not found: $Model"
    }
    $modelPath = (Resolve-Path -LiteralPath $Model).Path
    foreach ($command in @('nvidia-smi', 'nvcc', $Python)) {
        if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
            throw "Required command '$command' was not found on PATH."
        }
    }
    & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    if ($LASTEXITCODE -ne 0) { throw 'NVIDIA driver query failed.' }
    & nvcc --version
    if ($LASTEXITCODE -ne 0) { throw 'CUDA toolkit check failed.' }
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue) -and
        -not (Get-Command g++ -ErrorAction SilentlyContinue)) {
        throw 'Install CMake with a C++ compiler, or add MinGW g++ to PATH.'
    }
    & powershell -NoProfile -File scripts/check_cuda.ps1
    if ($LASTEXITCODE -ne 0) { throw 'CUDA device allocation probe failed.' }
    if ($InstallDependencies) {
        & $Python -m pip install -r api/requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
    }
    & $Python -c "import fastapi, uvicorn"
    if ($LASTEXITCODE -ne 0) {
        throw "FastAPI or Uvicorn is missing. Re-run with -InstallDependencies or install api/requirements.txt."
    }
    if (Test-Path -LiteralPath $LlamaServer -PathType Leaf) {
        & $LlamaServer --list-devices
        if ($LASTEXITCODE -ne 0) {
            Write-Warning 'llama.cpp could not enumerate devices. Its benchmark will be unavailable until its CUDA runtime is configured.'
        }
    } else {
        Write-Warning 'Optional llama.cpp server not found. Native inference remains available.'
    }
    & powershell -NoProfile -File scripts/build_cpu.ps1
    if ($LASTEXITCODE -ne 0) { throw 'SPARK build failed.' }
    $spark = if (Test-Path 'build/cpu/spark.exe') {
        'build/cpu/spark.exe'
    } elseif (Test-Path 'build/release/spark.exe') {
        'build/release/spark.exe'
    } elseif (Test-Path 'build/release/Release/spark.exe') {
        'build/release/Release/spark.exe'
    } else {
        throw 'Build finished but spark.exe was not found.'
    }
    & $spark inspect --model $modelPath
    if ($LASTEXITCODE -ne 0) { throw 'SPARK could not inspect the model.' }
    Write-Host "Setup checks passed. SPARK executable: $spark"
    if ($Launch) {
        & powershell -NoProfile -File scripts/run_dashboard.ps1 -Model $modelPath -Spark $spark -Python $Python -Port $Port
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
