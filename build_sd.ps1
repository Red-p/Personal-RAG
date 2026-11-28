# Compila stable-diffusion-cpp-python per Ryzen 5 3600 (AVX2, no AVX512) + GTX 1660 (sm_75).
$ErrorActionPreference = "Stop"

$cuda = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $cuda) { throw "CUDA Toolkit non trovato" }
$env:CUDA_PATH = $cuda.FullName
$env:PATH = "$($cuda.FullName)\bin;$env:PATH"
Write-Host "CUDA: $($cuda.FullName)"

# Ambiente compilatore MSVC x64
$vs = & "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}

$env:CMAKE_ARGS = "-DSD_CUDA=ON -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=75"
# Compilazione parallela: Ninja invece di MSBuild (che compila i .cu uno alla volta).
# Parallelismo massimo = thread logici della CPU (12 sul Ryzen 5 3600).
# Ogni nvcc può usare 1-2 GB di RAM: se va in out-of-memory abbassa con $env:BUILD_JOBS.
$env:CMAKE_GENERATOR = "Ninja"
$jobs = if ($env:BUILD_JOBS) { $env:BUILD_JOBS } else { [Environment]::ProcessorCount }
$env:CMAKE_BUILD_PARALLEL_LEVEL = "$jobs"
Write-Host "Compilazione con $jobs processi paralleli"
$env:FORCE_CMAKE = "1"
& "$PSScriptRoot\.venv\Scripts\python.exe" -m pip install stable-diffusion-cpp-python --no-binary stable-diffusion-cpp-python --force-reinstall --no-cache-dir -v
