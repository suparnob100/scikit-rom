param(
    [Parameter(Mandatory)][string]$Workspace,
    [Parameter(Mandatory)][ValidateRange(1, 65535)][int]$Port,
    [Parameter(Mandatory)][string]$Launcher
)

$ErrorActionPreference = 'Stop'
$workspacePath = [IO.Path]::GetFullPath($Workspace).TrimEnd([char[]]'\/')
$studioCommand = '^\s*(?:"[^"]+"|\S+)\s+(?:-[uBEsIO]+\s+)*-m\s+skrom\.studio(?=\s|$)'
$workspaceArg = '(?:^|\s)--workspace(?:=|\s+)(?:"([^"]+)"|([^"\s]+))(?=\s|$)'
$launcherCommand = '\s/c\s+""' + [regex]::Escape($Launcher) + '"\s*"\s*$'
$userSid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$processes = @(Get-CimInstance Win32_Process)
$byId = @{}
$studios = @{}

foreach ($proc in $processes) {
    $byId[[int]$proc.ProcessId] = $proc
    if ($proc.Name -notin @('python.exe', 'pythonw.exe', 'py.exe') -or
        $proc.CommandLine -notmatch $studioCommand -or $proc.CommandLine -notmatch $workspaceArg) {
        continue
    }
    $path = if ($Matches[1]) { $Matches[1] } else { $Matches[2] }
    # A relative workspace is resolved by the running process, whose current directory can differ.
    if ($path -notmatch '^(?:[a-z]:[\\/]|\\\\)') { continue }
    if ([IO.Path]::GetFullPath($path).TrimEnd([char[]]'\/') -ne $workspacePath) { continue }
    if ((Invoke-CimMethod -InputObject $proc -MethodName GetOwnerSid).Sid -ne $userSid) { continue }
    $studios[[int]$proc.ProcessId] = $proc
}

function Get-StudioPortListeners {
    # listeners on the port that belong to a Studio of this workspace (the ones closed below)
    Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalPort -eq $Port -and $studios.ContainsKey([int]$_.OwningProcess) }
}

# Leave a listener alone unless it is a Studio server for this workspace: the Studio then starts on the next free port.
foreach ($listener in @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object LocalPort -eq $Port)) {
    if (!$studios.ContainsKey([int]$listener.OwningProcess)) {
        Write-Host "Port $Port is in use by another program (PID $($listener.OwningProcess)); the Studio will use the next free port."
    }
}

$roots = @{}
foreach ($server in $studios.Values) {
    $parent = $byId[[int]$server.ParentProcessId]
    if ($parent -and $parent.CreationDate -le $server.CreationDate) {
        if ($studios.ContainsKey([int]$parent.ProcessId)) {
            continue   # an in-app restart or interpreter launcher, already covered by its parent
        }
        if ($parent.Name -eq 'cmd.exe' -and $parent.CommandLine -match $launcherCommand) {
            $roots[[int]$parent.ProcessId] = $parent
            continue   # close the dedicated batch console along with the server and workers
        }
    }
    $roots[[int]$server.ProcessId] = $server
}

$taskkill = Join-Path $env:SystemRoot 'System32\taskkill.exe'
foreach ($proc in $roots.Values) {
    $processId = $proc.ProcessId
    # Recheck the identity in case a Studio exited while we were inspecting the process list.
    $live = Get-CimInstance Win32_Process -Filter "ProcessId=$processId"
    if (!$live -or $live.CreationDate -ne $proc.CreationDate) { continue }
    Write-Host "Closing the previous Studio session (PID $processId) and its running stages..."
    $stop = Start-Process -FilePath $taskkill -ArgumentList '/F', '/T', '/PID', $processId -WindowStyle Hidden -PassThru -Wait
    if ($stop.ExitCode -ne 0 -and (Get-Process -Id $processId -ErrorAction SilentlyContinue)) {
        throw "Could not close the previous Studio session (PID $processId)."
    }
}

if ($roots.Count -gt 0) {
    $deadline = (Get-Date).AddSeconds(10)
    while (@(Get-StudioPortListeners).Count -gt 0) {
        if ((Get-Date) -ge $deadline) { break }   # the Studio then starts on the next free port
        Start-Sleep -Milliseconds 200
    }
}
