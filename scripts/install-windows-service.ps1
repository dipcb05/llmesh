param(
    [string]$ServiceName = "LLMesh",
    [string]$ExePath = "$PSScriptRoot\..\dist\llmesh-service.exe",
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8000
)

$resolvedExe = Resolve-Path -LiteralPath $ExePath
$binaryPath = "`"$resolvedExe`" serve --host $HostAddress --port $Port"

if (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue) {
    Stop-Service -Name $ServiceName -ErrorAction SilentlyContinue
    sc.exe delete $ServiceName | Out-Null
}

New-Service `
    -Name $ServiceName `
    -BinaryPathName $binaryPath `
    -DisplayName "LLMesh Router Service" `
    -Description "Multi-provider LLM router service" `
    -StartupType Automatic

Start-Service -Name $ServiceName
Write-Host "Installed and started $ServiceName at http://$HostAddress`:$Port"
