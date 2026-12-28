param(
    [ValidateSet("cpu", "cuda", "cuda-legacy")]
    [string]$Profile = "cpu"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $ProjectRoot
try {
    if (-not (Get-Command mise -ErrorAction SilentlyContinue)) {
        throw "mise is required. Install it from https://mise.jdx.dev/."
    }
    mise run setup --profile $Profile
    if ($LASTEXITCODE -ne 0) { throw "Emperor setup failed." }

    . (Join-Path $ProjectRoot "torchenv\Scripts\Activate.ps1")
} finally {
    Pop-Location
}
