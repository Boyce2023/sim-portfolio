#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Tencent Cloud Windows QMT One-Click NTP Sync & Weekday 09:10 Auto-Sync Setup (A9)
.DESCRIPTION
    1. Configures Windows Time Service (W32Time) -> time1.tencentyun.com, time2.tencentyun.com, ntp.aliyun.com
    2. Sets SpecialPollInterval = 3600s and executes immediate w32tm /resync /force
    3. Measures and prints real clock offset via w32tm /stripchart
    4. Registers Mon-Fri 09:10 SYSTEM scheduled task: QMT_Weekday_NTP_Sync_0910
#>

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$StateDir = "C:\qmt_state"
$LogFile  = Join-Path $StateDir "ntp_sync.log"
$Runner   = Join-Path $StateDir "run_ntp_sync_0910.cmd"
$TaskName = "QMT_Weekday_NTP_Sync_0910"
$Peers    = "time1.tencentyun.com,0x9 time2.tencentyun.com,0x9 ntp.aliyun.com,0x9"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  QMT Windows NTP One-Click Sync (Tencent Cloud + Aliyun)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Check Admin
$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "[ERROR] Administrator privileges required. Please run via setup_win_ntp_sync.bat." -ForegroundColor Red
    exit 1
}

# 1. Prepare C:\qmt_state
if (-not (Test-Path $StateDir)) {
    New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
}

# 2. Configure & start W32Time
Write-Host "`n[1/5] Configuring W32Time service (auto start + Tencent/Aliyun NTP peers)..." -ForegroundColor Yellow
sc.exe config w32time start= auto | Out-Host
$svc = Get-Service -Name w32time -ErrorAction SilentlyContinue
if ($null -eq $svc -or $svc.Status -ne "Running") {
    net start w32time | Out-Host
}

# Set SpecialPollInterval = 3600s (1 hour)
$ntpReg = "HKLM:\SYSTEM\CurrentControlSet\Services\W32Time\TimeProviders\NtpClient"
if (Test-Path $ntpReg) {
    Set-ItemProperty -Path $ntpReg -Name "SpecialPollInterval" -Value 3600 -Type DWord -ErrorAction SilentlyContinue
}

w32tm /config /manualpeerlist:$Peers /syncfromflags:manual /reliable:YES /update | Out-Host
Restart-Service w32time -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

# 3. Immediate forced resync
Write-Host "`n[2/5] Executing immediate w32tm /resync /force ..." -ForegroundColor Yellow
w32tm /resync /force | Out-Host

# 4. Measure real offset via stripchart
Write-Host "`n[3/5] Measuring real clock offset (w32tm /stripchart)..." -ForegroundColor Yellow
Write-Host "--- Probe A: time1.tencentyun.com (Tencent Cloud primary) ---" -ForegroundColor Green
w32tm /stripchart /computer:time1.tencentyun.com /samples:3 /dataonly | Out-Host
Write-Host "--- Probe B: ntp.aliyun.com (Aliyun cross-check) ---" -ForegroundColor Green
w32tm /stripchart /computer:ntp.aliyun.com /samples:3 /dataonly | Out-Host

Write-Host "`n[4/5] Current W32Time source & status:" -ForegroundColor Yellow
w32tm /query /source | Out-Host
w32tm /query /status | Out-Host

# 5. Write clean weekday 09:10 runner & register Scheduled Task
Write-Host "`n[5/5] Registering weekday 09:10 Scheduled Task ($TaskName)..." -ForegroundColor Yellow
$runnerContent = @(
    "@echo off",
    "if not exist C:\qmt_state mkdir C:\qmt_state",
    "echo [%date% %time%] === 09:10 NTP sync start === >> C:\qmt_state\ntp_sync.log",
    "net start w32time >nul 2>&1",
    "w32tm /resync /force >> C:\qmt_state\ntp_sync.log 2>&1",
    "w32tm /stripchart /computer:time1.tencentyun.com /samples:1 /dataonly >> C:\qmt_state\ntp_sync.log 2>&1",
    "w32tm /stripchart /computer:ntp.aliyun.com /samples:1 /dataonly >> C:\qmt_state\ntp_sync.log 2>&1"
) -join "`r`n"
[System.IO.File]::WriteAllText($Runner, $runnerContent + "`r`n", (New-Object System.Text.ASCIIEncoding))

schtasks.exe /Create /TN $TaskName /TR $Runner /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 09:10 /RU SYSTEM /RL HIGHEST /F | Out-Host
schtasks.exe /Query /TN $TaskName /FO LIST | Out-Host

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $LogFile -Value "[$ts] setup_win_ntp_sync.ps1 completed (peers=$Peers, task=$TaskName)"

Write-Host "`n[DONE] NTP sync & weekday 09:10 task setup complete. Expected offset < 0.5s." -ForegroundColor Cyan
