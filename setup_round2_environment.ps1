$ErrorActionPreference = "Stop"

$projectRoot = $PSScriptRoot
$venvRoot = Join-Path $projectRoot ".venv"
$venvPython = Join-Path $venvRoot "Scripts\python.exe"
$venvPip = Join-Path $venvRoot "Scripts\pip.exe"

if (-not (Test-Path $venvPython)) {
    if ($env:MCP_ROUND2_PYTHON) {
        $basePython = $env:MCP_ROUND2_PYTHON
        if (-not (Test-Path $basePython)) {
            throw "MCP_ROUND2_PYTHON does not point to an existing Python executable: $basePython"
        }
    }
    else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pythonCommand) {
            throw "Python was not found. Install Python 3.12 or set MCP_ROUND2_PYTHON, then run this script again."
        }

        if ($pythonCommand.Source -like "*\WindowsApps\python.exe") {
            throw @"
The current 'python' command is the Microsoft Store execution alias:
$($pythonCommand.Source)

Install Python 3.12 from python.org and enable 'Add python.exe to PATH',
or set MCP_ROUND2_PYTHON to a real Python executable before running this script.
Example:
`$env:MCP_ROUND2_PYTHON = 'C:\Path\To\Python312\python.exe'
"@
        }

        $basePython = $pythonCommand.Source
    }

    Write-Host "Creating the Round 2 virtual environment with $basePython..."
    & $basePython -m venv $venvRoot
}
else {
    Write-Host "Using the existing Round 2 virtual environment: $venvRoot"
}

if (-not (Test-Path $venvPip)) {
    throw "The existing .venv is incomplete because pip is missing. Delete only the generated .venv folder and run this script with Python 3.12 from python.org."
}

Write-Host "Installing MCP Python SDK and notebook dependencies..."
& $venvPython -m pip install -r (Join-Path $projectRoot "requirements.txt")

Write-Host "Registering the notebook kernel..."
& $venvPython -m ipykernel install --user --name mcp-round2-experiment --display-name "Python (MCP Round 2 Experiment)"

Write-Host "Environment ready. Select: Python (MCP Round 2 Experiment)"
