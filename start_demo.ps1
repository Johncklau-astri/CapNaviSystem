param(
    [switch]$GuiConfirmed,
    [string]$GuiHost = "127.0.0.1",
    [int]$GuiPort = 0,
    [string]$GuiToken = ""
)

$root = $PSScriptRoot
$guiScript = Join-Path $root "start_demo_gui.py"
if (-not $GuiConfirmed) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        throw "Python was not found on PATH."
    }

    $pythonwCommand = Get-Command pythonw -ErrorAction SilentlyContinue
    if ($null -ne $pythonwCommand) {
        $pythonwPath = $pythonwCommand.Source
    } else {
        $pythonwPath = Join-Path (Split-Path -Parent $pythonCommand.Source) "pythonw.exe"
        if (-not (Test-Path -LiteralPath $pythonwPath -PathType Leaf)) {
            $pythonwPath = $null
        }
    }

    $guiArguments = '"' + $guiScript + '"'
    if ($pythonwPath) {
        Start-Process `
            -FilePath $pythonwPath `
            -ArgumentList $guiArguments `
            -WorkingDirectory $root
    } else {
        Start-Process `
            -FilePath $pythonCommand.Source `
            -ArgumentList $guiArguments `
            -WorkingDirectory $root `
            -WindowStyle Hidden
    }
    exit
}

$positionScript = Join-Path $root "magFieldOptimize_PosEst.py"
$script = Join-Path $root "capsule_orientation.py"
$motorScript = Join-Path $root "motorControl.py"
$telemetryRoot = "R:\Release_Internal_V1A"
$sourceTelemetryRoot = "C:\Users\johncklau\Desktop\Release_Internal_V1A"
$outputDirectory = Join-Path $telemetryRoot "output"
$exportDirectory = Join-Path $telemetryRoot "export"
$capsuleLog = Join-Path $root "capsule_orientation_startup.log"
$capsuleCalibrationTrigger = Join-Path $root ".capsule_calibration_request"
$inspectionCompleteRequest = Join-Path $root ".inspection_complete_request"
$childProcessIds = [System.Collections.Generic.List[int]]::new()

function Show-StartupError {
    param(
        [string]$Message
    )

    Write-Host ""
    Write-Host "Launcher error: $Message" -ForegroundColor Red
    if ($GuiPort -gt 0 -and $GuiToken) {
        Send-OperatorStatus $Message
    } else {
        Read-Host "Press Enter to close"
    }
    exit 1
}

function Send-OperatorRequest {
    param(
        [hashtable]$Request
    )

    if ($GuiPort -le 0 -or -not $GuiToken) {
        throw "The operator GUI connection is not configured."
    }

    $Request.token = $GuiToken
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $client.Connect($GuiHost, $GuiPort)
        $stream = $client.GetStream()
        $encoding = [System.Text.UTF8Encoding]::new($false)
        $writer = New-Object System.IO.StreamWriter($stream, $encoding)
        $reader = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8)
        $writer.NewLine = "`n"
        $writer.AutoFlush = $true
        $writer.WriteLine(($Request | ConvertTo-Json -Compress))
        $responseLine = $reader.ReadLine()
        if (-not $responseLine) {
            throw "The operator GUI closed the connection without a response."
        }

        $response = $responseLine | ConvertFrom-Json
        if (-not $response.ok) {
            throw "The operator GUI rejected the request: $($response.error)"
        }
        return $response
    } finally {
        $client.Close()
    }
}

function Send-OperatorStatus {
    param(
        [string]$Message
    )

    Send-OperatorRequest @{
        kind = "status"
        message = $Message
    } | Out-Null
}

function Send-OperatorProgress {
    param(
        [string]$Label,
        [int]$Deleted,
        [int]$Total,
        [bool]$Complete = $false
    )

    Send-OperatorRequest @{
        kind = "progress"
        label = $Label
        deleted = $Deleted
        total = $Total
        complete = $Complete
    } | Out-Null
}

function Clear-DemoDirectoryWithProgress {
    param(
        [string]$Path,
        [string]$Label
    )

    [string[]]$files = @()
    [string[]]$directories = @()
    if (Test-Path -LiteralPath $Path -PathType Container) {
        $files = [System.IO.Directory]::GetFiles(
            $Path,
            "*",
            [System.IO.SearchOption]::AllDirectories
        )
        $directories = @(
            [System.IO.Directory]::GetDirectories(
                $Path,
                "*",
                [System.IO.SearchOption]::AllDirectories
            ) | Sort-Object { $_.Length } -Descending
        )
    }

    $total = $files.Length
    $deleted = 0
    $lastReportedPercent = -1
    $lastReportedAt = [System.Diagnostics.Stopwatch]::StartNew()
    Send-OperatorProgress -Label $Label -Deleted 0 -Total $total

    foreach ($file in $files) {
        try {
            [System.IO.File]::Delete($file)
        } catch [System.UnauthorizedAccessException] {
            $attributes = [System.IO.File]::GetAttributes($file)
            if (($attributes -band [System.IO.FileAttributes]::ReadOnly) -eq 0) {
                throw
            }
            [System.IO.File]::SetAttributes(
                $file,
                $attributes -band (-bnot [System.IO.FileAttributes]::ReadOnly)
            )
            [System.IO.File]::Delete($file)
        }
        $deleted += 1
        $percent = if ($total -eq 0) {
            100
        } else {
            [int][Math]::Floor($deleted * 100.0 / $total)
        }

        if (
            $percent -gt $lastReportedPercent -and
            (
                $percent -eq 100 -or
                $lastReportedAt.ElapsedMilliseconds -ge 100
            )
        ) {
            Send-OperatorProgress -Label $Label -Deleted $deleted -Total $total
            $lastReportedPercent = $percent
            $lastReportedAt.Restart()
        }
    }

    foreach ($directory in $directories) {
        [System.IO.Directory]::Delete($directory, $false)
    }

    Send-OperatorProgress `
        -Label $Label `
        -Deleted $total `
        -Total $total `
        -Complete $true
}

function Confirm-Step {
    param(
        [string]$Title,
        [string]$Prompt,
        [string]$ErrorMessage,
        [string]$ImageId = ""
    )

    if (-not $GuiConfirmed) {
        throw "Demo checkpoints must be confirmed through the operator GUI."
    }

    $response = Send-OperatorRequest @{
        kind = "confirmation"
        title = $Title
        prompt = $Prompt
        image_id = $ImageId
    }
    if ($response.confirmed) {
        return
    }
    throw $ErrorMessage
}

function Stop-VisiblePowerShellWindows {
    $currentProcessId = $PID
    $processes = @(Get-Process -Name "powershell", "pwsh" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Id -ne $currentProcessId -and
            $_.MainWindowHandle -ne 0
        })

    foreach ($process in $processes) {
        Write-Host "Closing previous PowerShell window (PID $($process.Id))..."
        if (-not $process.CloseMainWindow()) {
            Stop-Process -Id $process.Id -Force -ErrorAction Stop
            continue
        }

        if (-not $process.WaitForExit(3000)) {
            Stop-Process -Id $process.Id -Force -ErrorAction Stop
        }
    }
}

function Stop-PreviousFx3Processes {
    $processes = @(Get-Process -Name "FX3Display" -ErrorAction SilentlyContinue)
    foreach ($process in $processes) {
        Write-Host "Closing previous FX3 window (PID $($process.Id))..."
        if (-not $process.CloseMainWindow()) {
            Stop-Process -Id $process.Id -Force -ErrorAction Stop
            continue
        }

        if (-not $process.WaitForExit(3000)) {
            Stop-Process -Id $process.Id -Force -ErrorAction Stop
        }
    }
}

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $elevatedArguments = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $PSCommandPath)
    if ($GuiConfirmed) {
        $elevatedArguments += @(
            "-GuiConfirmed",
            "-GuiHost", $GuiHost,
            "-GuiPort", $GuiPort.ToString(),
            "-GuiToken", $GuiToken
        )
    }
    Start-Process `
        -FilePath "powershell.exe" `
        -Verb RunAs `
        -ArgumentList $elevatedArguments
    exit
}

Write-Host "CapNavi startup launcher is running."
Write-Host "Operator confirmations will appear in the CapNavi Demo Operator window."

if (-not (Test-Path -LiteralPath "R:\" -PathType Container)) {
    Show-StartupError "R: drive is not available. Need to set up R disk first."
}
if (-not (Test-Path -LiteralPath $telemetryRoot -PathType Container)) {
    if (-not (Test-Path -LiteralPath $sourceTelemetryRoot -PathType Container)) {
        Show-StartupError "Required folder not found: $telemetryRoot, and copy source not found: $sourceTelemetryRoot."
    }

    try {
        Write-Host "$telemetryRoot not found. Copying Release_Internal_V1A to the R disk..."
        Copy-Item `
            -LiteralPath $sourceTelemetryRoot `
            -Destination "R:\" `
            -Recurse `
            -Force `
            -ErrorAction Stop
    } catch {
        Show-StartupError "Failed to copy Release_Internal_V1A to the R disk: $($_.Exception.Message)"
    }

    if (-not (Test-Path -LiteralPath $telemetryRoot -PathType Container)) {
        Show-StartupError "Copy completed but required folder is still missing: $telemetryRoot"
    }
}

Stop-VisiblePowerShellWindows

function Stop-LauncherProcesses {
    param(
        [int[]]$RootProcessIds
    )

    $processes = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $processIds = [System.Collections.Generic.HashSet[int]]::new()
    foreach ($rootProcessId in $RootProcessIds) {
        if ($rootProcessId -gt 0) {
            [void]$processIds.Add($rootProcessId)
        }
    }

    $addedProcess = $true
    while ($addedProcess) {
        $addedProcess = $false
        foreach ($process in $processes) {
            if ($processIds.Contains([int]$process.ParentProcessId) -and
                $processIds.Add([int]$process.ProcessId)) {
                $addedProcess = $true
            }
        }
    }

    foreach ($processId in @($processIds)) {
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
    }
}

trap {
    Write-Host "`nLauncher error: $($_.Exception.Message)"
    if ($GuiPort -gt 0 -and $GuiToken) {
        try {
            Send-OperatorStatus "Launcher error: $($_.Exception.Message)"
        } catch {
            Write-Host "Could not report the launcher error to the operator GUI: $($_.Exception.Message)"
        }
    }
    Stop-LauncherProcesses -RootProcessIds @($childProcessIds)
    if (-not $GuiConfirmed) {
        Read-Host "Press Enter to close this window"
    }
    exit 1
}

$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($null -eq $pythonCommand) {
    throw "Python was not found on PATH."
}
$python = $pythonCommand.Source

if (-not (Test-Path -LiteralPath $positionScript -PathType Leaf)) {
    throw "Position estimation script not found: $positionScript"
}

if (-not (Test-Path -LiteralPath $script -PathType Leaf)) {
    throw "Capsule orientation script not found: $script"
}

if (-not (Test-Path -LiteralPath $motorScript -PathType Leaf)) {
    throw "Motor control script not found: $motorScript"
}

if (-not (Test-Path -LiteralPath $telemetryRoot -PathType Container)) {
    throw "Telemetry directory not found: $telemetryRoot"
}

Write-Host "deleting data from previous run...."
Clear-DemoDirectoryWithProgress -Path $outputDirectory -Label "output"
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null

Write-Host "deleting export data from previous run...."
Clear-DemoDirectoryWithProgress -Path $exportDirectory -Label "export"
New-Item -ItemType Directory -Path $exportDirectory -Force | Out-Null

Write-Host "Checking linux connection set up"
& icacls.exe $exportDirectory /grant "*S-1-1-0:(OI)(CI)(RX)" /T /C | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Failed to apply Everyone read permission to $exportDirectory."
}

$exportShare = Get-SmbShare -Name "CapNaviExport" -ErrorAction SilentlyContinue
if ($null -eq $exportShare) {
    New-SmbShare -Name "CapNaviExport" -Path $exportDirectory -ReadAccess "Everyone" -ErrorAction Stop | Out-Null
    $exportShare = Get-SmbShare -Name "CapNaviExport" -ErrorAction Stop
}
if ($null -eq $exportShare -or $exportShare.Path -ne $exportDirectory) {
    throw "SMB share CapNaviExport is missing or points to the wrong path. Expected: $exportDirectory"
}

$shareReadAccess = Get-SmbShareAccess -Name "CapNaviExport" -ErrorAction Stop |
    Where-Object {
        $_.AccountName -eq "Everyone" -and
        $_.AccessControlType -eq "Allow" -and
        $_.AccessRight -match "Read"
    }
if ($null -eq $shareReadAccess) {
    throw "SMB share CapNaviExport does not grant Everyone read access."
}

$exportAcl = Get-Acl -LiteralPath $exportDirectory -ErrorAction Stop
$ntfsReadAccess = $exportAcl.Access |
    Where-Object {
        $_.IdentityReference -match "Everyone|S-1-1-0" -and
        $_.AccessControlType -eq "Allow" -and
        $_.FileSystemRights -match "Read"
    }
if ($null -eq $ntfsReadAccess) {
    throw "Export folder does not grant Everyone NTFS read access."
}

if (-not (Test-Connection -ComputerName "192.168.50.2" -Count 1 -Quiet)) {
    throw "Linux machine 192.168.50.2 did not respond to ping."
}
Write-Host "Linux connection and export sharing checks passed."

Write-Host "FX3 has been opened."
Write-Host "Please complete:"
Write-Host "1: Set Resolution to 1080x720"
Write-Host "2: Enable Image Information Frame"
Write-Host "3: Disable Show Image"
Write-Host '4: Click "Start"'
Stop-PreviousFx3Processes
$fx3Executable = Join-Path $telemetryRoot "FX3Display.exe"
if (-not (Test-Path -LiteralPath $fx3Executable -PathType Leaf)) {
    throw "FX3 executable not found: $fx3Executable"
}
$fx3Process = Start-Process `
    -FilePath $fx3Executable `
    -WorkingDirectory $telemetryRoot `
    -PassThru
$childProcessIds.Add($fx3Process.Id)
Confirm-Step `
    -Title "FX3 setup" `
    -ImageId "fx3_setup" `
    -Prompt "Please complete:`n1: Set Resolution to 1080x720`n2: Enable Image Information Frame`n3: Disable Show Image`n4: Click `"Start`"" `
    -ErrorMessage "Launcher startup cancelled because FX3 setup was not confirmed."
Confirm-Step `
    -Title "Start algorithm on Linux machine" `
    -ImageId "linux_algorithm" `
    -Prompt 'Start the reconstruction algorithm by clicking "CapNavi Live Reconstruction on Desktop of on Linux Machine" and confirm it is waiting for first completed capture' `
    -ErrorMessage "Launcher startup cancelled because the Linux algorithm was not started."

$positionCommand = "& '$python' '$positionScript' --no-ml"

$positionProcess = Start-Process `
    -FilePath "powershell.exe" `
    -ArgumentList @("-NoExit", "-NoProfile", "-Command", $positionCommand) `
    -WorkingDirectory $root `
    -PassThru
$childProcessIds.Add($positionProcess.Id)

Start-Sleep -Seconds 2

if (Test-Path -LiteralPath $capsuleLog -PathType Leaf) {
    Remove-Item -LiteralPath $capsuleLog -Force
}
if (Test-Path -LiteralPath $capsuleCalibrationTrigger -PathType Leaf) {
    Remove-Item -LiteralPath $capsuleCalibrationTrigger -Force
}
if (Test-Path -LiteralPath $inspectionCompleteRequest -PathType Leaf) {
    Remove-Item -LiteralPath $inspectionCompleteRequest -Force
}

$capsuleCommand = "& '$python' -u '$script' --calibration-trials 19 --calibration-warmup-trials 0 --operator-gui-host '$GuiHost' --operator-gui-port $GuiPort --operator-gui-token '$GuiToken' 2>&1 | Tee-Object -FilePath '$capsuleLog'"

$capsuleProcess = Start-Process `
    -FilePath "powershell.exe" `
    -ArgumentList @("-NoExit", "-NoProfile", "-Command", $capsuleCommand) `
    -WorkingDirectory $root `
    -PassThru
$childProcessIds.Add($capsuleProcess.Id)

$readyMessage = "TCP server listening on localhost:12347"
$startupTimeoutSeconds = 600
$deadline = (Get-Date).AddSeconds($startupTimeoutSeconds)

Write-Host "Waiting for capsule orientation server: $readyMessage"
while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $capsuleLog -PathType Leaf) {
        $capsuleOutput = Get-Content -LiteralPath $capsuleLog -Raw -ErrorAction SilentlyContinue
        if ($capsuleOutput -and $capsuleOutput.Contains("CAPSULE_CALIBRATION_FAILED")) {
            throw "Capsule calibration failed. Turn off capsule power and restart the demo. See $capsuleLog"
        }
        if ($capsuleOutput -and $capsuleOutput.Contains($readyMessage)) {
            break
        }
    }

    if ($capsuleProcess.HasExited) {
        throw "capsule_orientation.py exited before becoming ready. See $capsuleLog"
    }

    Start-Sleep -Milliseconds 500
}

$capsuleOutput = if (Test-Path -LiteralPath $capsuleLog -PathType Leaf) {
    Get-Content -LiteralPath $capsuleLog -Raw -ErrorAction SilentlyContinue
}
if (-not $capsuleOutput -or -not $capsuleOutput.Contains($readyMessage)) {
    throw "Timed out waiting for capsule orientation server after $startupTimeoutSeconds seconds. See $capsuleLog"
}

Write-Host ""
Write-Host "================================ ROBOT SAFETY CHECK ================================"
Write-Host "Before starting motorControl.py, confirm all of the following:"
Write-Host "1: Make sure the system is unobstructed"
Write-Host "2: Make Sure E-stop button is released"
Write-Host "3: Restart the CAN bus USB connection"
Write-Host "4: Restart the motor power supply"
Write-Host "====================================================================================="
Confirm-Step `
    -Title "Robot safety" `
    -ImageId "robot_safety" `
    -Prompt "1: Make sure the system is unobstructed`n2: Make Sure E-stop button is released`n3: Restart the CAN bus USB connection`n4: Restart the motor power supply" `
    -ErrorMessage "Motor control startup cancelled because the safety confirmation was not received."

$motorCommand = "& '$python' '$motorScript' --auto-scan --auto-nmt --operator-gui-host '$GuiHost' --operator-gui-port $GuiPort --operator-gui-token '$GuiToken'"

Start-Process `
    -FilePath "powershell.exe" `
    -ArgumentList @("-NoExit", "-NoProfile", "-Command", $motorCommand) `
    -WorkingDirectory $root `
    -PassThru | ForEach-Object { $childProcessIds.Add($_.Id) }
