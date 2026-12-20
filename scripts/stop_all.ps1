$ErrorActionPreference = 'Stop'
$StateFile = Join-Path (Split-Path -Parent $PSScriptRoot) '.run\processes.json'
if (-not (Test-Path $StateFile)) { Write-Host 'No recorded demo processes.'; return }
$entries = @(Get-Content $StateFile -Raw | ConvertFrom-Json)
[array]::Reverse($entries)
foreach ($entry in $entries) {
    $p = Get-Process -Id $entry.id -ErrorAction SilentlyContinue
    if ($p -and $p.StartTime.ToUniversalTime().Ticks.ToString() -eq $entry.started) {
        & taskkill.exe /PID $entry.id /T /F | Out-Null
        Write-Host "Stopped $($entry.name)"
    }
}
Remove-Item -LiteralPath $StateFile
