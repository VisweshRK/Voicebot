param([switch]$IncludeComparisonModels)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw 'Create the .venv and install requirements-local.txt first.' }
New-Item -ItemType Directory -Force '.models' | Out-Null
$env:HF_HUB_OFFLINE = '0'
& $Python stt/download_models.py --backend whisper --whisper-size small
if ($LASTEXITCODE -ne 0) { throw 'Whisper download failed.' }
& $Python -c "from huggingface_hub import hf_hub_download; hf_hub_download('ggml-org/Qwen3-1.7B-GGUF', 'Qwen3-1.7B-Q4_K_M.gguf', local_dir='.models')"
if ($LASTEXITCODE -ne 0) { throw 'Qwen 1.7B download failed.' }
if (-not (Test-Path '.models/llama-cpu/llama-server.exe')) {
    $release = Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13559'
    $asset = $release.assets | Where-Object { $_.name -eq 'llama-b13559-bin-win-cpu-x64.zip' }
    if (-not $asset) { throw 'Windows CPU release asset missing.' }
    Invoke-WebRequest -UseBasicParsing $asset.browser_download_url -OutFile '.models/llama-cpu.zip'
    if ($asset.digest -and $asset.digest.StartsWith('sha256:')) {
        if ((Get-FileHash '.models/llama-cpu.zip' -Algorithm SHA256).Hash.ToLower() -ne $asset.digest.Substring(7).ToLower()) {
            throw 'Runtime archive digest mismatch.'
        }
    }
    Expand-Archive -Path '.models/llama-cpu.zip' -DestinationPath '.models/llama-cpu'
}
if ($IncludeComparisonModels) {
    & $Python -c "from huggingface_hub import hf_hub_download, snapshot_download; hf_hub_download('ggml-org/Qwen3-4B-GGUF', 'Qwen3-4B-Q4_K_M.gguf', local_dir='.models'); snapshot_download('Xenova/multilingual-e5-small', local_dir='.models/e5', allow_patterns=['tokenizer.json', 'onnx/model_quantized.onnx'])"
    if ($LASTEXITCODE -ne 0) { throw 'Comparison model download failed.' }
}
Write-Host 'Local model files are ready.'
