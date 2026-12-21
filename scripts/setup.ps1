# Run in the repository root. Uses an isolated interpreter and leaves system Python unchanged.
$ErrorActionPreference = 'Stop'
function Invoke-NeuroVisionCommand {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable failed with exit code $LASTEXITCODE" }
}
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    if (-not (Test-Path -LiteralPath '.tools\bin\uv.exe')) {
        Invoke-NeuroVisionCommand 'python' @('-m','pip','install','--target','.tools','uv')
    }
    Invoke-NeuroVisionCommand '.tools\bin\uv.exe' @('venv','--seed','--python','3.10','.venv')
}
$python = '.venv\Scripts\python.exe'
Invoke-NeuroVisionCommand $python @('-m','pip','install','--index-url','https://download.pytorch.org/whl/cpu','torch==2.8.0')
Invoke-NeuroVisionCommand $python @('-m','pip','install','-c','requirements-win-cpu.lock','numpy','setuptools','wheel','packaging')
Invoke-NeuroVisionCommand $python @('-m','pip','install','--no-build-isolation','-c','requirements-win-cpu.lock','-e','.[train,viewer,dev,radiomics,atlas]')
Invoke-NeuroVisionCommand $python @('-m','pip','check')
Invoke-NeuroVisionCommand 'npm.cmd' @('--prefix','frontend','ci')
Invoke-NeuroVisionCommand 'npm.cmd' @('--prefix','frontend','run','build')
