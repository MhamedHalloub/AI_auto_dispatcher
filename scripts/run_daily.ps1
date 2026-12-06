# Daily day-ahead plan, run by Windows Task Scheduler (task "Ireland Power Dispatcher - daily plan").
# Plans tomorrow and appends the output to reports\live\logs\<date>.log
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$logDir = Join-Path $root "reports\live\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ("{0:yyyy-MM-dd}.log" -f (Get-Date))
$env:PYTHONIOENCODING = "utf-8"
"=== run at {0:yyyy-MM-dd HH:mm:ss} ===" -f (Get-Date) | Out-File -Append -Encoding utf8 $log
& "$root\.venv\Scripts\python.exe" "$root\scripts\plan_tomorrow.py" *>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
"exit code: $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
exit $LASTEXITCODE
