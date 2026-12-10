#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = "D:\EconTask"
$VenvPython  = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$ScriptPath  = Join-Path $ProjectRoot "benchmark.py"
$Models      = @("qwen3:8b", "gemma3:12b", "qwen2.5:14b")

if (-not (Test-Path $VenvPython)) {
    throw "Не найдено виртуальное окружение: $VenvPython"
}

# Проверка доступности временного сервера Ollama
try {
    $null = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -Method Get -TimeoutSec 5
} catch {
    throw "Сервер Ollama не отвечает на http://localhost:11434. Запустите 'ollama serve' в Окне 1."
}

try {
    Set-Location $ProjectRoot
    & $VenvPython $ScriptPath
} finally {
    # Контрольная очистка VRAM после завершения или прерывания скрипта
    foreach ($m in $Models) {
        & ollama stop $m 2>$null | Out-Null
    }
    Write-Host "Контрольная выгрузка целевых моделей из VRAM завершена." -ForegroundColor Green
}