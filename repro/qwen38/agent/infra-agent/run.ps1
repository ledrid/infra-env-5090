param([string]$TaskFile = "$PSScriptRoot\task.example.json", [string]$Resume = '', [string]$ConfigFile = '', [switch]$CheckSsh, [switch]$ShowConfig)
$ErrorActionPreference = 'Stop'
$PythonExe = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
if (-not (Test-Path -LiteralPath $PythonExe)) { $PythonExe = 'python' }
$AgentArgs = @("$PSScriptRoot\run_agent.py", '--task', $TaskFile)
if ($Resume) { $AgentArgs += @('--resume', $Resume) }
if ($CheckSsh) { $AgentArgs += '--check-ssh' }
if ($ConfigFile) { $AgentArgs += @('--config', $ConfigFile) }
if ($ShowConfig) { $AgentArgs += '--show-config' }
& $PythonExe @AgentArgs
exit $LASTEXITCODE
