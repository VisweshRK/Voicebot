$ErrorActionPreference = 'Stop'
$StateFile = Join-Path (Split-Path -Parent $PSScriptRoot) '.run\processes.json'
if (-not (Test-Path $StateFile)) { Write-Host 'No recorded demo processes.'; return }
$entries = @(Get-Content $StateFile -Raw | ConvertFrom-Json)
[array]::Reverse($entries)
$remaining = @()
foreach ($entry in $entries) {
    $p = Get-Process -Id $entry.id -ErrorAction SilentlyContinue
    if (-not $p) { continue }
    $difference = [Math]::Abs([long]$p.StartTime.ToUniversalTime().Ticks - [long]$entry.started)
    if ($p.ProcessName -eq $entry.process_name -and $difference -lt [TimeSpan]::TicksPerSecond) {
        & taskkill.exe /PID $entry.id /T /F | Out-Null
        if ($LASTEXITCODE -eq 0) { Write-Host "Stopped $($entry.name)" } else { $remaining += $entry }
    } else {
        Write-Warning "Process identity changed for $($entry.name); leaving it running."
        $remaining += $entry
    }
}
if ($remaining.Count) {
    ConvertTo-Json -InputObject @($remaining) | Set-Content $StateFile
} else {
    Remove-Item -LiteralPath $StateFile
}
