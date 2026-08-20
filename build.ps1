$ErrorActionPreference = "Stop"

if (-not (Get-Command clang -ErrorAction SilentlyContinue)) {
    Write-Host "clang was not found in PATH."
    Write-Host "Install LLVM/Clang or compile cpu_llm.c with another C compiler."
    exit 1
}

clang -O2 -std=c17 -D_CRT_SECURE_NO_WARNINGS=1 cpu_llm.c -o cpu-llm.exe

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Built cpu-llm.exe"
Write-Host ""
Write-Host "Example:"
Write-Host '.\cpu-llm.exe model.gguf --prompt "Hello" --threads 8'
