$ErrorActionPreference = "Stop"
. "$PSScriptRoot/local.ps1"
& "$campaignRoot/.envs/numpy-release/Scripts/python.exe" "$PSScriptRoot/check.py"
exit $LASTEXITCODE
