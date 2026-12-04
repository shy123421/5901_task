param(
    [ValidateSet('all','doctor','download','prepare','smoke','select','freeze','train','evaluate','export','benchmark','report')][string]$Stage='all',
    [string]$Config='configs/project.json',
    [string]$Device='auto',
    [switch]$Download,
    [switch]$Robustness,
    [string]$SmokeOutput='smoke_output',
    [string]$ReportConfig='configs/report.json',
    [switch]$CompileReport,
    [string]$Compiler=''
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$python=Join-Path $projectRoot '.venv\Scripts\python.exe'
if(-not (Test-Path -LiteralPath $python)){throw 'Run SETUP.bat first, or use an existing Python environment from the README commands.'}
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:MPLCONFIGDIR=Join-Path $projectRoot 'results\.matplotlib'
$arguments=@('-m','denoise_lab','--config',$Config,'--device',$Device,$Stage)
if($Stage -eq 'all' -and $Download){$arguments+='--download'}
if($Stage -in @('all','evaluate') -and $Robustness){$arguments+='--robustness'}
if($Stage -eq 'smoke'){$arguments+=@('--output',$SmokeOutput)}
if($Stage -in @('all','report')){
    $arguments+=@('--report-config',$ReportConfig)
    if($CompileReport){if($Stage -eq 'report'){$arguments+='--compile'}else{$arguments+='--compile-report'}}
    if($Compiler){$arguments+=@('--compiler',$Compiler)}
}
& $python @arguments
if($LASTEXITCODE -eq 130){Write-Host 'Stopped after saving the current step. Run the same command to continue.';exit 130}
if($LASTEXITCODE -ne 0){throw 'Workflow stopped. Original checkpoints/results retained; read the error above.'}
