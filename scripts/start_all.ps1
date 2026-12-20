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
    STT_PORT='8002'; TTS_PORT='8003'; LLM_PORT='8081'; FRONTEND_PORT='5173'
    STT_TEXT_FIELD='normalized_text'; TTS_BACKEND='sapi-only'
    LLM_RUNTIME='llama'; LLM_API_MODE='openai'
    LLM_MODEL='furniture-local'; STT_BACKEND='whisper'; WHISPER_SIZE='small'
    PYTHONUTF8='1'
}
foreach ($key in $defaults.Keys) {
    if (-not [Environment]::GetEnvironmentVariable($key, 'Process')) {
        [Environment]::SetEnvironmentVariable($key, $defaults[$key], 'Process')
    }
}
foreach ($entry in @{
    STT_API_URL="http://127.0.0.1:$($env:STT_PORT)/transcribe"
    TTS_API_URL="http://127.0.0.1:$($env:TTS_PORT)/tts"
    LLM_API_URL="http://127.0.0.1:$($env:LLM_PORT)/v1/chat/completions"
    VITE_API_BASE_URL="http://127.0.0.1:$($env:BACKEND_PORT)"
}.GetEnumerator()) {
    if (-not [Environment]::GetEnvironmentVariable($entry.Key, 'Process')) {
        [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
    }
}
$BackendPython = if ($env:BACKEND_PYTHON) { $env:BACKEND_PYTHON } else { Join-Path $Root '.venv\Scripts\python.exe' }
$SttPython = if ($env:STT_PYTHON) { $env:STT_PYTHON } else { $BackendPython }
foreach ($exe in @($BackendPython, $SttPython)) { if (-not (Test-Path $exe)) { throw "Missing Python: $exe. See README setup." } }
$node = (Get-Command node.exe -ErrorAction Stop).Source
$vite = Join-Path $Root 'frontend\node_modules\vite\bin\vite.js'
if (-not (Test-Path $vite)) { throw 'Install frontend dependencies with npm.cmd ci first.' }
$ports = @($env:BACKEND_PORT, $env:STT_PORT, $env:TTS_PORT, $env:FRONTEND_PORT)
if ($env:LLM_RUNTIME -eq 'llama') { $ports += $env:LLM_PORT }
foreach ($port in $ports) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $port)
    try { $listener.Start() } catch { throw "Local port $port is already in use. Stop the existing service before starting the demo." }
    finally { $listener.Stop() }
}
$processes = @()
function Start-DemoProcess($Name, $Exe, $Arguments, $Directory) {
    $p = Start-Process -FilePath $Exe -ArgumentList $Arguments -WorkingDirectory $Directory -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $RunDir "$Name.out.log") -RedirectStandardError (Join-Path $RunDir "$Name.err.log")
    $script:processes += @{ name=$Name; id=$p.Id; process_name=$p.ProcessName; started=$p.StartTime.ToUniversalTime().Ticks.ToString() }
    ConvertTo-Json -InputObject @($script:processes) | Set-Content $StateFile
}
function Wait-DemoHttp($Url, $Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    do {
        try { Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 3 | Out-Null; return } catch { Start-Sleep -Seconds 1 }
    } while ((Get-Date) -lt $deadline)
    throw "Timed out waiting for $Url. See .run logs."
}
try {
    if ($env:LLM_RUNTIME -eq 'llama') {
        $llama = Join-Path $Root '.models\llama-cpu\llama-server.exe'
        $model = if ($env:LLM_MODEL_PATH) { $env:LLM_MODEL_PATH } else { Join-Path $Root '.models\Qwen3-1.7B-Q4_K_M.gguf' }
        if (-not (Test-Path $llama) -or -not (Test-Path $model)) { throw 'Local llama.cpp runtime or model missing. See README.' }
        Start-DemoProcess 'llm' $llama @('-m',"`"$model`"",'--alias','furniture-local','--host','127.0.0.1','--port',$env:LLM_PORT,'-c','2048','-ngl','0','--reasoning','off') $Root
        Wait-DemoHttp "http://127.0.0.1:$($env:LLM_PORT)/health" 180
    } elseif ($env:LLM_RUNTIME -eq 'ollama') {
        try { Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3 | Out-Null }
        catch {
            $ollama = (Get-Command ollama -ErrorAction Stop).Source
            Start-DemoProcess 'ollama' $ollama @('serve') $Root
            Wait-DemoHttp 'http://127.0.0.1:11434/api/tags' 45
        }
    } else {
        throw 'LLM_RUNTIME must be llama or ollama.'
    }
    Start-DemoProcess 'stt' $SttPython @('-m','uvicorn','stt.service:app','--host','127.0.0.1','--port',$env:STT_PORT) $Root
    Wait-DemoHttp "http://127.0.0.1:$($env:STT_PORT)/health" 180
    Start-DemoProcess 'voice' $BackendPython @('-m','llm_tts.service','--port',$env:TTS_PORT) (Join-Path $Root 'llm and voice response')
    Wait-DemoHttp "http://127.0.0.1:$($env:TTS_PORT)/health" 45
    Start-DemoProcess 'backend' $BackendPython @('-m','uvicorn','app.main:app','--app-dir','backend','--host','127.0.0.1','--port',$env:BACKEND_PORT) $Root
    Wait-DemoHttp "http://127.0.0.1:$($env:BACKEND_PORT)/health" 45
    Start-DemoProcess 'frontend' $node @("`"$vite`"",'--host','127.0.0.1','--port',$env:FRONTEND_PORT,'--strictPort') (Join-Path $Root 'frontend')
    Wait-DemoHttp "http://127.0.0.1:$($env:FRONTEND_PORT)" 45
    Write-Host "Frontend http://127.0.0.1:$($env:FRONTEND_PORT) | Backend http://127.0.0.1:$($env:BACKEND_PORT)/docs"
    Write-Host 'Run python scripts/check_all.py to verify model inference.'
} catch {
    if (Test-Path $StateFile) { & (Join-Path $PSScriptRoot 'stop_all.ps1') }
    throw
}
