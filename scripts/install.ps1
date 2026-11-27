param(
    [Parameter(Mandatory)] [string] $Target,
    [Parameter(Mandatory)] [ValidateSet("release","dev")] [string] $Track,
    [Parameter(Mandatory)] [string] $Requirement,
    [string] $Index,
    [string[]] $Extras = @()
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot/local.ps1"
if ($Target -notmatch '^[a-z0-9][a-z0-9-]*$') { throw "Invalid target name" }
$venv = "$campaignRoot/.envs/$Target-$Track"
if (!(Test-Path "$venv/Scripts/python.exe")) {
    uv --no-config venv --python 3.12 $venv
    if ($LASTEXITCODE) { throw "Could not create $venv" }
}
$install = @("--no-config", "pip", "install", "--python", "$venv/Scripts/python.exe",
             "--default-index", "https://pypi.org/simple", "--upgrade-package", $Target)
if ($Index) { $install += @("--index", $Index) }
if ($Track -eq "dev") { $install += "--prerelease=if-necessary-or-explicit" }
uv @install $Requirement @Extras
if ($LASTEXITCODE) { throw "Install failed for $Target $Track" }
uv --no-config pip check --python "$venv/Scripts/python.exe"
if ($LASTEXITCODE) { throw "Dependency check failed for $Target $Track" }
