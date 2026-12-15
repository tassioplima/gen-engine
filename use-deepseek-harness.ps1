# Aponta qualquer Harness / Agente DeepSeek ou OpenAI para o gen-engine local (1 clique)
# Uso no PowerShell:  . .\use-deepseek-harness.ps1
$env:DEEPSEEK_BASE_URL = "http://127.0.0.1:8080/v1"
$env:DEEPSEEK_API_KEY  = "local"
$env:DEEPSEEK_MODEL    = "deepseek-reasoner"

$env:OPENAI_BASE_URL   = "http://127.0.0.1:8080/v1"
$env:OPENAI_API_KEY    = "local"
$env:OPENAI_MODEL      = "deepseek-reasoner"

Write-Host "Harness DeepSeek apontado para gen-engine local!" -ForegroundColor Green
Write-Host "  DEEPSEEK_BASE_URL = $env:DEEPSEEK_BASE_URL"
Write-Host "  DEEPSEEK_MODEL    = $env:DEEPSEEK_MODEL"
Write-Host "  OPENAI_BASE_URL   = $env:OPENAI_BASE_URL"
