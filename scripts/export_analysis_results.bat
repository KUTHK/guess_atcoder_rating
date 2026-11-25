@echo off
setlocal
pushd "%~dp0.." || exit /b 1

rem Run the PowerShell section embedded below; keep this as a single .bat file.
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$source = Get-Content -LiteralPath '%~f0' -Raw; $marker = '### POWERSHELL SECTION ###'; $script = $source.Substring($source.LastIndexOf($marker) + $marker.Length); & ([scriptblock]::Create($script))"
set "result=%ERRORLEVEL%"
popd
exit /b %result%

### POWERSHELL SECTION ###
$ErrorActionPreference = 'Stop'

$root = (Get-Location).Path
$stage = Join-Path $root ('analysis_export_' + [guid]::NewGuid().ToString('N'))
$zip = Join-Path $root 'analysis_results.zip'

$targets = @(
    @{ Path = 'outputs'; Extensions = @('.csv', '.json', '.yaml', '.yml', '.png') },
    @{ Path = 'configs'; Extensions = @('.yaml', '.yml', '.txt', '.png') },
    @{ Path = 'artifacts\splits'; Extensions = @('.json') },
    @{ Path = 'artifacts\language_size_study'; Extensions = @('.json') }
)

try {
    $fileCount = 0
    foreach ($target in $targets) {
        $sourceDir = Join-Path $root $target.Path
        if (-not (Test-Path -LiteralPath $sourceDir -PathType Container)) {
            Write-Warning ('Folder not found: ' + $sourceDir)
            continue
        }

        Get-ChildItem -LiteralPath $sourceDir -Recurse -File |
            Where-Object { $target.Extensions -contains $_.Extension.ToLowerInvariant() } |
            ForEach-Object {
                $relative = $_.FullName.Substring($root.Length + 1)
                $destination = Join-Path $stage $relative
                $destinationDir = Split-Path $destination -Parent

                New-Item -ItemType Directory -Path $destinationDir -Force | Out-Null
                Copy-Item -LiteralPath $_.FullName -Destination $destination
                $fileCount++
            }
    }

    if ($fileCount -eq 0) {
        throw 'No matching files were found. ZIP was not created.'
    }

    Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip -CompressionLevel Optimal -Force
    $archive = Get-Item -LiteralPath $zip
    Write-Host ('ZIP: ' + $archive.FullName)
    Write-Host ('Files: ' + $fileCount)
    Write-Host ('SizeMB: ' + [math]::Round($archive.Length / 1MB, 2))
} catch {
    Write-Error $_
    exit 1
} finally {
    if (Test-Path -LiteralPath $stage) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}
