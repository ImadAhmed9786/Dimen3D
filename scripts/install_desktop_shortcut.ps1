param(
    [switch]$AlsoDesktopAndStartMenu
)

$root = Split-Path -Parent $PSScriptRoot
$vbsPath = Join-Path $root "DIMEN3D.vbs"
$iconPath = Join-Path $root "assets\dimen3d.ico"
$wscriptExe = Join-Path $env:WINDIR "System32\wscript.exe"

function New-Dimen3DShortcut([string]$targetLnk) {
    $parent = Split-Path -Parent $targetLnk
    if ($parent -and -not (Test-Path $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut($targetLnk)
    $sc.TargetPath = $wscriptExe
    $sc.Arguments = "`"$vbsPath`""
    $sc.WorkingDirectory = $root
    $sc.Description = "DIMEN3D — AI-Powered 2D Drawing to 3D CAD Platform"
    if (Test-Path $iconPath) {
        $sc.IconLocation = "$iconPath,0"
    }
    $sc.Save()
    Write-Host "Created shortcut: $targetLnk" -ForegroundColor Green
}

# Always create shortcut inside project root
New-Dimen3DShortcut (Join-Path $root "DIMEN3D.lnk")

if ($AlsoDesktopAndStartMenu) {
    $desktopDir = [Environment]::GetFolderPath("Desktop")
    $startMenuDir = [Environment]::GetFolderPath("Programs")
    if ($desktopDir) {
        New-Dimen3DShortcut (Join-Path $desktopDir "DIMEN3D.lnk")
    }
    if ($startMenuDir) {
        New-Dimen3DShortcut (Join-Path $startMenuDir "DIMEN3D.lnk")
    }
}
