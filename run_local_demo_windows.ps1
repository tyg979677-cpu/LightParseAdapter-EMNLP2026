$ErrorActionPreference = "Stop"

$PackageRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $PackageRoot

$BasePython = "python"
& $BasePython (Join-Path $PackageRoot "run_local_demo.py") --auto-port @args
