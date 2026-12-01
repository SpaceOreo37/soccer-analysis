# Runs ONE background job on gladiator (the Windows GPU worker). Started by scripts/remote_job.py
# through WMI (Win32_Process.Create), so the job is NOT part of the SSH session and keeps running
# if the Mac disconnects or sleeps.
#
# Reads <JobDir>\job.json (written by remote_job.py): repo, python, args.
# Writes <JobDir>\stdout.log, stderr.log and status.json (state, pid, start/end time, exit code).

param([Parameter(Mandatory = $true)][string]$JobDir)
$ErrorActionPreference = "Stop"

$job = Get-Content (Join-Path $JobDir "job.json") -Raw | ConvertFrom-Json
$statusPath = Join-Path $JobDir "status.json"

function Write-Status([hashtable]$fields) {
    $fields | ConvertTo-Json | Set-Content -Path $statusPath -Encoding UTF8
}

$env:PYTHONWARNINGS = "ignore"
$env:PYTHONUNBUFFERED = "1"   # flush prints to the log immediately
$started = (Get-Date).ToString("s")
try {
    $p = Start-Process -FilePath $job.python -ArgumentList $job.args -WorkingDirectory $job.repo `
        -RedirectStandardOutput (Join-Path $JobDir "stdout.log") `
        -RedirectStandardError (Join-Path $JobDir "stderr.log") -NoNewWindow -PassThru
    $null = $p.Handle   # keep a handle open so ExitCode is readable after the process exits
    Write-Status @{ state = "running"; pid = $p.Id; started = $started }
    $p.WaitForExit()
    $state = if ($p.ExitCode -eq 0) { "finished" } else { "failed" }
    Write-Status @{ state = $state; pid = $p.Id; started = $started; ended = (Get-Date).ToString("s"); exit_code = $p.ExitCode }
}
catch {
    Write-Status @{ state = "failed"; started = $started; ended = (Get-Date).ToString("s"); error = "$_" }
}
