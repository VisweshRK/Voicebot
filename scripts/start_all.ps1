$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$RunDir = Join-Path $Root '.run'
New-Item -ItemType Directory -Force $RunDir | Out-Null
$StateFile = Join-Path $RunDir 'processes.json'
if (Test-Path $StateFile) { throw 'A run state exists. Run scripts/stop_all.ps1 first.' }

if (Test-Path '.env') {
    foreach ($line in Get-Content '.env') {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            $key = $Matches[1]; $value = $Matches[2].Trim('"').Trim("'")
            if (-not [Environment]::GetEnvironmentVariable($key, 'Process')) {
                [Environment]::SetEnvironmentVariable($key, $value, 'Process')
            }
        }
    }
}
$defaults = @{
    BACKEND_HOST='127.0.0.1'; BACKEND_PORT='8001'; RETRIEVER='local'
    STT_API_URL='http://127.0.0.1:8002/transcribe'; STT_TEXT_FIELD='normalized_text'
    TTS_API_URL='http://127.0.0.1:8003/tts'; TTS_BACKEND='sapi-only'
    LLM_API_URL='http://127.0.0.1:11434/v1/chat/completions'; LLM_API_MODE='openai'
    LLM_MODEL='qwen3:1.7b'; STT_BACKEND='whisper'; WHISPER_SIZE='small'
    VITE_API_BASE_URL='http://127.0.0.1:8001'; PYTHONUTF8='1'
}
foreach ($key in $defaults.Keys) {
    if (-not [Environment]::GetEnvironmentVariable($key, 'Process')) {
        [Environment]::SetEnvironmentVariable($key, $defaults[$key], 'Process')
    }
}
$BackendPython = if ($env:BACKEND_PYTHON) { $env:BACKEND_PYTHON } else { Join-Path $Root '.venv\Scripts\python.exe' }
$SttPython = if ($env:STT_PYTHON) { $env:STT_PYTHON } else { Join-Path $Root 'stt\.venv\Scripts\python.exe' }
foreach ($exe in @($BackendPython, $SttPython)) { if (-not (Test-Path $exe)) { throw "Missing Python: $exe. See README setup." } }
$npm = (Get-Command npm.cmd -ErrorAction Stop).Source
$processes = @()
function Start-DemoProcess($Name, $Exe, $Arguments, $Directory) {
    $p = Start-Process -FilePath $Exe -ArgumentList $Arguments -WorkingDirectory $Directory -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $RunDir "$Name.out.log") -RedirectStandardError (Join-Path $RunDir "$Name.err.log")
    $script:processes += @{ name=$Name; id=$p.Id; started=$p.StartTime.ToUniversalTime().Ticks.ToString() }
    $script:processes | ConvertTo-Json | Set-Content $StateFile
}
function Wait-DemoHttp($Url, $Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    do {
        try { Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 3 | Out-Null; return } catch { Start-Sleep -Seconds 1 }
    } while ((Get-Date) -lt $deadline)
    throw "Timed out waiting for $Url. See .run logs."
}
try {
    try { Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3 | Out-Null }
    catch {
        $ollama = (Get-Command ollama -ErrorAction Stop).Source
        Start-DemoProcess 'ollama' $ollama @('serve') $Root
        Wait-DemoHttp 'http://127.0.0.1:11434/api/tags' 45
    }
    Start-DemoProcess 'stt' $SttPython @('-m','uvicorn','stt.service:app','--host','127.0.0.1','--port','8002') $Root
    Wait-DemoHttp 'http://127.0.0.1:8002/health' 180
    Start-DemoProcess 'voice' $BackendPython @('-m','llm_tts.service','--port','8003') (Join-Path $Root 'llm and voice response')
    Wait-DemoHttp 'http://127.0.0.1:8003/health' 45
    Start-DemoProcess 'backend' $BackendPython @('-m','uvicorn','app.main:app','--app-dir','backend','--host','127.0.0.1','--port','8001') $Root
    Wait-DemoHttp 'http://127.0.0.1:8001/health' 45
    Start-DemoProcess 'frontend' $npm @('run','dev','--','--host','127.0.0.1','--port','5173','--strictPort') (Join-Path $Root 'frontend')
    Wait-DemoHttp 'http://127.0.0.1:5173' 45
    Write-Host 'Frontend http://127.0.0.1:5173 | Backend http://127.0.0.1:8001/docs'
    Write-Host 'Run python scripts/check_all.py to verify model inference.'
} catch {
    if (Test-Path $StateFile) { & (Join-Path $PSScriptRoot 'stop_all.ps1') }
    throw
}
