# qwen-engine

Engine local de inferência LLM **100% independente do Ollama**, adaptada automaticamente ao seu hardware (NVIDIA CUDA + CPU), integrada nativamente ao **Hugging Face Hub**, com **auto-tuning**, **benchmarks** e **servidor API compatível com OpenAI**.

Funciona com qualquer modelo **GGUF** — incluindo **Qwen 2.5 / Qwen 3**, **DeepSeek-R1 / DeepSeek-Coder-V2**, **Llama**, **Gemma**, **Mistral** e modelos **MoE**.

## Recursos
- **Diagnóstico automático de hardware (`hw`)**: detecta GPU NVIDIA (arquitetura SM, VRAM total/livre, TDP, PCIe), núcleos físicos vs. lógicos da CPU e RAM disponível.
- **Backend nativo `llama.cpp` CUDA (`setup`)**: baixa e configura automaticamente a última build oficial Windows x64 CUDA (incluindo CUDA 13.5 / SM 8.9 Ada Lovelace) + DLLs `cudart`, sem precisar do Ollama.
- **Conector nativo Hugging Face Hub (`recommend`, `hf-search`, `hf-files`, `pull`)**:
  - Recomenda os modelos Qwen e DeepSeek com maior retorno (*qualidade vs. velocidade*) para a sua VRAM/RAM.
  - Lista quantizações `.gguf` de qualquer repositório do Hugging Face com estimativa de encaixe (`100% VRAM` vs. `Híbrido GPU+CPU`) e `tok/s`.
  - Download direto com retomada automática (`HTTP Range`).
- **Auto-tuner & Benchmarks (`tune`)**: testa combinações de `ngl` (busca binária para modelos híbridos), Flash Attention (`-fa`), KV Cache quantizado (`f16` / `q8_0` / `q4_0`), `batch/ubatch` e threads físicas, salvando o perfil mais rápido em `profiles.json` e relatório em `benchmarks/`.
- **Gestão avançada de contexto (`serve`)**:
  - **KV Cache quantizado (`--kv-quant q8_0` / `q4_0`) + Flash Attention**: multiplica o contexto que cabe 100% na VRAM (2× a 4× menos VRAM).
  - **KV Cache na RAM (`--kv-ram`)**: permite contextos gigantes usando a RAM do sistema sem OOM.
  - **Cache de prompt em SSD (`--cache-dir`)**: persiste o KV Cache de prompts longos em disco (`--slot-save-path`) para recarregar em segundos sem refazer o prefill.
  - **Speculative Decoding (`--draft`)**: acelera geração usando um modelo menor como rascunho.

## Aplicação Desktop (Telemetria GPU/TPS + Hugging Face + Harness Ready)

Dê duplo-clique em **`Launch-QwenEngine.bat`** ou rode:
```powershell
python cli.py desktop
```
Abre uma janela Desktop nativa (`http://127.0.0.1:7860`) com:
- **Telemetria ao vivo (1s):** Decode TPS, Prefill TPS, gráfico sparkline em tempo real, VRAM usada/total, GPU Util %, Temperatura, Potência (W) e KV Cache %.
- **Playground com Streaming SSE:** tokens em tempo real com **TTFT (ms)** e **TPS ao vivo** por resposta.
- **Presets de 1 clique:** Máx Velocidade (`16k`/`q8_0`), Contexto 64k (`q4_0`), Extremo 128k RAM (`-nkvo`) e Modo Harness/Eval (`f16`).
- **Hugging Face Explorer + Downloader integrado** (Qwen + DeepSeek + busca livre GGUF) e **Benchmark/Auto-Tuner** pela UI.
- **Aba Harness Ready + `harness_client.py`:** API de controle (`/api/harness/status`, `/api/harness/start`, `/api/harness/export`) + cliente Python zero-dependência com `ensure_model()`, `switch_model()` (hot-swap) e `chat_stream()`.

## Uso Rápido (CLI)

```powershell
# 1. Diagnosticar hardware (GPU, VRAM, CPU, RAM)
python cli.py hw

# 2. Baixar backend nativo llama.cpp CUDA
python cli.py setup

# 3. Ver os melhores modelos Qwen e DeepSeek recomendados para sua máquina
python cli.py recommend

# 4. Buscar qualquer modelo GGUF no Hugging Face
python cli.py hf-search "deepseek r1"
python cli.py hf-files unsloth/Qwen3-8B-GGUF

# 5. Baixar automaticamente a melhor quantização para sua GPU
python cli.py pull qwen3-8b
# ou qualquer repo do Hugging Face:
python cli.py pull bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF

# 6. Rodar benchmarks + auto-tuning e salvar o perfil mais rápido
python cli.py tune Qwen3-8B

# 7. Subir servidor API OpenAI (http://127.0.0.1:8080/v1) + Web UI
python cli.py serve Qwen3-8B --ctx 32768 --kv-quant q8_0 --cache-dir ./kv_cache
```

## Requisitos
- Windows 10/11 x64 + Python 3.10+ (zero dependências pip externas — 100% stdlib).
- GPU NVIDIA com driver atualizado (CUDA 12.x / 13.x) — também funciona em modo CPU.
- `HF_TOKEN` (opcional, apenas para repositórios privados/gated no Hugging Face).
