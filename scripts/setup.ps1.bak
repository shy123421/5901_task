param(
    [string]$Python = '',
    [switch]$Cpu,
    [string]$PipIndex = 'https://pypi.tuna.tsinghua.edu.cn/simple',
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu118'
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if($Cpu){$TorchIndex='https://download.pytorch.org/whl/cpu'}
$venvPython=Join-Path $projectRoot '.venv\Scripts\python.exe'
function Invoke-Checked([string]$Executable,[string[]]$Arguments){
    & $Executable @Arguments
    if($LASTEXITCODE -ne 0){throw ('Command failed: '+$Executable+' '+($Arguments -join ' '))}
}
if(-not (Test-Path -LiteralPath $venvPython)){
    if(-not $Python){
        $launcher=Get-Command py -ErrorAction SilentlyContinue
        if($launcher){
            foreach($version in @('-3.10','-3.11','-3.12')){
                $candidate=& $launcher.Source $version -c 'import sys; print(sys.executable)' 2>$null
                if($LASTEXITCODE -eq 0 -and $candidate){$Python=([string]$candidate).Trim();break}
            }
        }
        if(-not $Python){
            $candidate=Get-Command python -ErrorAction SilentlyContinue
            if($candidate){$Python=$candidate.Source}
        }
    }
    if(-not $Python){throw 'Install 64-bit Python 3.10/3.11 (3.12 also supported), or pass -Python C:\path\python.exe'}
    Invoke-Checked $Python @('-c','import sys,struct; assert (3,10)<=sys.version_info[:2]<(3,13) and struct.calcsize("P")==8, "Need 64-bit Python 3.10-3.12"')
    Invoke-Checked $Python @('-m','venv','.venv')
}
# Reuse a working project environment without reinstalling dependencies.
$check='import sys, torch, numpy, PIL, skimage, matplotlib; assert (3,10)<=sys.version_info[:2]<(3,13); assert (2,4)<=tuple(map(int,torch.__version__.split("+")[0].split(".")[:2]))<(2,6)'
& $venvPython -c $check 2>$null
if($LASTEXITCODE -ne 0){
    Invoke-Checked $venvPython @('-m','pip','install','--upgrade','pip','--index-url',$PipIndex)
    Invoke-Checked $venvPython @('-m','pip','install','--only-binary=:all:','torch==2.5.1','--index-url',$TorchIndex)
    Invoke-Checked $venvPython @('-m','pip','install','--only-binary=:all:','-r','requirements.txt','--index-url',$PipIndex)
} else {Write-Host 'Existing working environment found; skipping installation.'}
$device='cuda'
if($Cpu){$device='cpu'}
Invoke-Checked $venvPython @('-m','denoise_lab','--device',$device,'doctor')
& $venvPython -m pip freeze | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $projectRoot '.venv\installed_versions.txt')
Write-Host 'Setup complete. No Visual Studio or nvcc compilation is required.'
