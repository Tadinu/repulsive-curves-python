param(
    [switch]$Cpu,
    [switch]$Cuda
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$EnvName = "repulsive-curves"

function Invoke-Checked {
    param(
        [Parameter(Mandatory=$true)]
        [string]$Exe,

        [Parameter(ValueFromRemainingArguments=$true)]
        [string[]]$Args
    )

    & $Exe @Args

    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $Exe $($Args -join ' ')"
    }
}

function Get-CondaCommand {
    if (Get-Command mamba -ErrorAction SilentlyContinue) {
        return "mamba"
    }
    elseif (Get-Command conda -ErrorAction SilentlyContinue) {
        return "conda"
    }
    else {
        throw "Neither mamba nor conda was found. Install Miniforge, then reopen PowerShell."
    }
}

function Test-EnvExists {
    param([string]$Name)
    $envs = conda env list
    return ($envs -match "^\s*$Name\s")
}

function Update-BaseEnv {
    param([string]$CondaCmd)

    if (Test-EnvExists $EnvName) {
        Write-Host "Environment '$EnvName' already exists. Updating base dependencies..."
        Invoke-Checked $CondaCmd env update -n $EnvName -f environment-base.yml --prune
    }
    else {
        Write-Host "Creating environment '$EnvName' with base dependencies..."
        Invoke-Checked $CondaCmd env create -f environment-base.yml
    }
}

function Install-TorchCpu {
    param([string]$CondaCmd)

    Write-Host ""
    Write-Host "Installing CPU PyTorch..."
    Invoke-Checked $CondaCmd env update -n $EnvName -f environment-cpu.yml
}

function Install-TorchCuda {
    param([string]$CondaCmd)

    Write-Host ""
    Write-Host "Installing CUDA PyTorch..."
    Invoke-Checked $CondaCmd env update -n $EnvName -f environment-cuda.yml
}

function Test-CudaAvailable {
    Write-Host ""
    Write-Host "Testing CUDA availability in PyTorch..."
    Invoke-Checked conda run -n $EnvName python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda'); raise SystemExit(0 if torch.cuda.is_available() else 1)"
}

function Test-TorchImport {
    Write-Host ""
    Write-Host "Testing PyTorch import..."
    Invoke-Checked conda run -n $EnvName python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available())"
}

function Install-Project {
    Write-Host ""
    Write-Host "Installing this project in editable mode..."
    Invoke-Checked conda run -n $EnvName python -m pip install --no-deps --editable "$ProjectRoot"
}

$CondaCmd = Get-CondaCommand

Write-Host "Project root: $ProjectRoot"
Write-Host "Environment: $EnvName"
Write-Host "Installer: $CondaCmd"
Write-Host ""

Update-BaseEnv $CondaCmd

$TryCuda = $false

if ($Cpu) {
    $TryCuda = $false
}
elseif ($Cuda) {
    $TryCuda = $true
}
else {
    $TryCuda = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
}

if ($TryCuda) {
    try {
        Write-Host "CUDA mode requested/detected."
        Install-TorchCuda $CondaCmd
        Test-CudaAvailable
        Write-Host "CUDA PyTorch is working."
    }
    catch {
        Write-Warning "CUDA PyTorch did not install or did not verify correctly."
        Write-Warning $_
        Write-Warning "Falling back to CPU PyTorch."
        Install-TorchCpu $CondaCmd
        Test-TorchImport
    }
}
else {
    Write-Host "No NVIDIA CUDA setup detected/requested. Installing CPU PyTorch."
    Install-TorchCpu $CondaCmd
    Test-TorchImport
}

Install-Project

Write-Host ""
Write-Host "Checking commands..."
Invoke-Checked conda run -n $EnvName repcurve-flow --help
Invoke-Checked conda run -n $EnvName repcurve-view --help
Invoke-Checked conda run -n $EnvName repcurve-plot-energy --help

Write-Host ""
Write-Host "Setup complete."
Write-Host ""
Write-Host "Activate with:"
Write-Host "  conda activate $EnvName"
Write-Host ""
Write-Host "Check PyTorch:"
Write-Host "  python -c `"import torch; print(torch.__version__); print(torch.cuda.is_available())`""
Write-Host ""
Write-Host "Commands:"
Write-Host "  repcurve-flow --help"
Write-Host "  repcurve-view --help"
Write-Host "  repcurve-plot-energy --help"