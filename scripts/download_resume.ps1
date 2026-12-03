# Download a large file with resume, retrying until complete, then verify SHA256.
# Usage: pwsh -File scripts\download_resume.ps1 -Url <url> -Out <file> -Sha256 <hex> [-Log <file>]
param(
    [Parameter(Mandatory)] [string] $Url,
    [Parameter(Mandatory)] [string] $Out,
    [string] $Sha256 = "",
    [string] $Log = "$Out.log",
    [int] $MaxAttempts = 200
)
$ErrorActionPreference = "Continue"
function Write-Log($msg) { "$(Get-Date -Format 'HH:mm:ss') $msg" | Add-Content -Path $Log -Encoding utf8 }

Write-Log "start $Url"
for ($i = 1; $i -le $MaxAttempts; $i++) {
    # --speed-limit/--speed-time: abort a stalled connection so the loop can reconnect.
    & curl.exe -L -sS -C - --connect-timeout 30 --speed-limit 2048 --speed-time 60 -o $Out $Url 2>&1 |
        ForEach-Object { Write-Log "curl: $_" }
    $code = $LASTEXITCODE
    $mb = [math]::Round((Get-Item $Out -ErrorAction SilentlyContinue).Length / 1MB, 1)
    if ($code -eq 0) { Write-Log "complete: $mb MB after $i attempt(s)"; break }
    Write-Log "attempt $i ended (curl exit $code) at $mb MB; resuming in 5s"
    Start-Sleep -Seconds 5
}
if ($code -ne 0) { Write-Log "FAILED after $MaxAttempts attempts"; exit 1 }
if ($Sha256) {
    $got = (Get-FileHash -Algorithm SHA256 $Out).Hash.ToLower()
    if ($got -ne $Sha256.ToLower()) { Write-Log "SHA256 MISMATCH: got $got"; exit 2 }
    Write-Log "SHA256 OK"
}
exit 0
