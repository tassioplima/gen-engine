"""CLI entrypoint for qwen-engine (100% standalone, Hugging Face native, zero Ollama required)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qwen_engine.gguf_meta import read_gguf_metadata
from qwen_engine.hardware import classify_model_fit, detect_system, save_hardware_profile
from qwen_engine.hf_hub import (
    CURATED_CATALOG,
    download_gguf,
    get_recommendations,
    list_repo_ggufs,
    search_gguf_repos,
)
from qwen_engine.runtime import find_exe, install_llama_cpp_cuda
from qwen_engine.server import serve_model
from qwen_engine.tuner import tune_model

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def _resolve_local_model(query: str) -> Path:
    p = Path(query)
    if p.exists():
        return p
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ggufs = sorted(MODELS_DIR.glob("*.gguf"))
    if not ggufs:
        raise FileNotFoundError(
            f"Nenhum modelo .gguf em {MODELS_DIR}. Use 'python cli.py recommend' e 'python cli.py pull <repo>'."
        )
    q = query.lower()
    for g in ggufs:
        if g.name.lower() == q or q in g.name.lower():
            return g
    raise FileNotFoundError(
        f"Modelo '{query}' nao encontrado. Disponiveis: {', '.join(g.name for g in ggufs)}"
    )


def cmd_hw(args) -> None:
    prof = detect_system(ROOT)
    save_hardware_profile(ROOT / "hardware_profile.json", prof)
    print("\n=== Diagnostico de Hardware (qwen-engine) ===")
    print(f"OS:   {prof.os_name} ({prof.arch})")
    print(f"CPU:  {prof.cpu.name} ({prof.cpu.physical_cores}C fisicos / {prof.cpu.logical_cores}T logicos)")
    print(f"RAM:  {prof.ram_total_gb} GB total | {prof.ram_free_gb} GB disponivel")
    print(f"Disk: {prof.disk_free_gb} GB livres")
    if prof.gpu:
        g = prof.gpu
        print(
            f"GPU:  {g.name} | SM {g.compute_cap} | VRAM {g.vram_total_gb} GB "
            f"(livre: {g.vram_free_gb} GB | util p/ modelo: ~{g.usable_vram_gb} GB)"
        )
        print(f"      Driver {g.driver_version} | TDP {g.power_limit_w}W | Temp {g.temp_c}C | PCIe Gen{g.pcie_gen} x{g.pcie_width}")
        print(f"      Flash Attention CUDA: {'SIM' if g.supports_flash_attn else 'NAO'}")
    else:
        print("GPU:  Nenhuma GPU NVIDIA detectada (modo CPU)")
    print(f"Perfil salvo em: {ROOT / 'hardware_profile.json'}\n")


def cmd_setup(args) -> None:
    info = install_llama_cpp_cuda(ROOT, force=args.force)
    print("\nBackend llama.cpp CUDA pronto!")
    print(json.dumps(info, indent=2))


def cmd_recommend(args) -> None:
    prof = detect_system(ROOT)
    recs = get_recommendations(prof)
    print("\n=== Melhores Modelos Qwen no Hugging Face para o SEU Hardware ===")
    if prof.gpu:
        print(f"Alvo: {prof.gpu.name} ({prof.gpu.vram_total_gb} GB VRAM) + {prof.cpu.name} + {prof.ram_total_gb} GB RAM\n")
    for idx, r in enumerate(recs, 1):
        print(f"[{idx}] {r['id']}  ({r['repo']})")
        print(f"    Quant sugerida: {r['preferred_quant']} (~{r['approx_gb']} GB) | ROI: {r['roi_score']}/10")
        print(f"    Encaixe: {r['fit']['label']} | Velocidade est.: {r['fit']['est_tok_s']}")
        print(f"    Ganho:   {r['use_case']}")
        print(f"    Baixar:  python cli.py pull {r['id']}\n")


def cmd_hf_search(args) -> None:
    prof = detect_system(ROOT)
    repos = search_gguf_repos(args.query, limit=args.limit)
    print(f"\n=== Busca Hugging Face GGUF: '{args.query}' ===")
    for idx, r in enumerate(repos, 1):
        gated = " [GATED]" if r["gated"] else ""
        print(f"{idx:2d}. {r['repo']}{gated}  (downloads: {r['downloads']:,} | likes: {r['likes']})")
    print("\nPara ver os arquivos .gguf e o encaixe na sua GPU, rode:")
    print("  python cli.py hf-files <repo_id>\n")


def cmd_hf_files(args) -> None:
    prof = detect_system(ROOT)
    files = list_repo_ggufs(args.repo, prof)
    print(f"\n=== Arquivos GGUF em {args.repo} ===")
    for f in files:
        print(f"  - {f['filename']:<48} {f['size_gb']:5.2f} GB | {f['fit']['label']} ({f['fit']['est_tok_s']})")
    print(f"\nPara baixar automaticamente a melhor quantizacao para sua GPU:")
    print(f"  python cli.py pull {args.repo}\n")


def cmd_pull(args) -> None:
    prof = detect_system(ROOT)
    repo = args.repo
    pref_quant = args.quant
    # Allow shorthand curated IDs like 'qwen3-8b' or 'qwen2.5-3b'
    for item in CURATED_CATALOG:
        if item["id"].lower() == repo.lower():
            repo = item["repo"]
            pref_quant = pref_quant or item["preferred_quant"]
            break
    dest = download_gguf(
        repo_id=repo,
        dest_dir=MODELS_DIR,
        sys_prof=prof,
        filename=args.file,
        preferred_quant=pref_quant,
    )
    print(f"\nPronto! Para otimizar e fazer benchmark desse modelo, rode:")
    print(f"  python cli.py tune {dest.name}\n")


def cmd_models(args) -> None:
    prof = detect_system(ROOT)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ggufs = sorted(MODELS_DIR.glob("*.gguf"))
    profiles = {}
    pf = ROOT / "profiles.json"
    if pf.exists():
        profiles = json.loads(pf.read_text(encoding="utf-8"))

    print(f"\n=== Modelos Locais em {MODELS_DIR} ===")
    if not ggufs:
        print("  (nenhum modelo baixado ainda — use 'python cli.py recommend' ou 'python cli.py pull qwen3-8b')")
        return
    for g in ggufs:
        meta = read_gguf_metadata(g)
        fit = classify_model_fit(meta["size_gb"], prof)
        tuned = profiles.get(g.name)
        status = (
            f"TUNED: tg={tuned['best_metrics']['tg128_tok_s']} tok/s, pp={tuned['best_metrics']['pp512_tok_s']} tok/s"
            if tuned
            else "nao tunado"
        )
        print(f"- {g.name}")
        print(f"  {meta['size_gb']} GB | arch={meta.get('architecture','?')} | layers={meta.get('layers','?')} | {fit['label']}")
        print(f"  Status: {status}")


def cmd_tune(args) -> None:
    prof = detect_system(ROOT)
    model_path = _resolve_local_model(args.model)
    result = tune_model(ROOT, model_path, prof, quick=args.quick)
    bm = result["best_metrics"]
    bc = result["best_config"]
    print("\n=== Tuning Concluido ===")
    print(f"Melhor Decode (tg128):  {bm['tg128_tok_s']} tok/s")
    print(f"Melhor Prefill (pp512): {bm['pp512_tok_s']} tok/s")
    print(f"Config vencedora: ngl={bc['ngl']}, threads={bc['threads']}, fa={bc['flash_attn']}, kv={bc['cache_type_k']}, b={bc['batch_size']}/{bc['ubatch_size']}")
    print(f"Relatorio salvo em: {result['report_path']}\n")


def cmd_serve(args) -> None:
    prof = detect_system(ROOT)
    model_path = _resolve_local_model(args.model)
    draft = _resolve_local_model(args.draft) if args.draft else None
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    sys.exit(
        serve_model(
            ROOT,
            model_path,
            prof,
            host=args.host,
            port=args.port,
            ctx_override=args.ctx,
            draft_model=draft,
            kv_ram=args.kv_ram,
            kv_quant=args.kv_quant,
            cache_dir=cache_dir,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="qwen-engine",
        description="Engine local de alta velocidade adaptada ao seu hardware (100% sem Ollama, integrada ao Hugging Face).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("hw", help="Detecta e exibe a configuracao completa do hardware").set_defaults(func=cmd_hw)

    p_setup = sub.add_parser("setup", help="Baixa/atualiza o backend nativo llama.cpp CUDA")
    p_setup.add_argument("--force", action="store_true", help="Forca reinstalacao do binario")
    p_setup.set_defaults(func=cmd_setup)

    sub.add_parser("recommend", help="Recomenda os melhores modelos Qwen do Hugging Face para seu PC").set_defaults(func=cmd_recommend)

    p_search = sub.add_parser("hf-search", help="Busca modelos GGUF no Hugging Face")
    p_search.add_argument("query", help="Termo de busca (ex: qwen3, qwen2.5-coder, deepseek)")
    p_search.add_argument("--limit", type=int, default=10)
    p_search.set_defaults(func=cmd_hf_search)

    p_files = sub.add_parser("hf-files", help="Lista arquivos .gguf de um repo HF e mostra encaixe na sua GPU")
    p_files.add_argument("repo", help="Repo no Hugging Face (ex: unsloth/Qwen3-8B-GGUF)")
    p_files.set_defaults(func=cmd_hf_files)

    p_pull = sub.add_parser("pull", help="Baixa um modelo GGUF do Hugging Face (ou ID recomendado como qwen3-8b)")
    p_pull.add_argument("repo", help="ID recomendado (ex: qwen3-8b) ou repo HF (ex: Qwen/Qwen2.5-7B-Instruct-GGUF)")
    p_pull.add_argument("--file", default=None, help="Nome exato ou parcial do arquivo .gguf")
    p_pull.add_argument("--quant", default=None, help="Quantizacao preferida (ex: Q4_K_M, Q5_K_M, Q8_0)")
    p_pull.set_defaults(func=cmd_pull)

    sub.add_parser("models", help="Lista modelos locais em models/ e status de tuning").set_defaults(func=cmd_models)

    p_tune = sub.add_parser("tune", help="Executa benchmarks e auto-tuning para encontrar a config mais rapida")
    p_tune.add_argument("model", help="Nome (ou trecho) do arquivo .gguf local")
    p_tune.add_argument("--quick", action="store_true", help="Varredura mais rapida (1 repeticao)")
    p_tune.set_defaults(func=cmd_tune)

    p_serve = sub.add_parser("serve", help="Inicia servidor API OpenAI + Web UI com perfil otimizado")
    p_serve.add_argument("model", help="Nome (ou trecho) do arquivo .gguf local")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--ctx", type=int, default=None, help="Sobrescrever tamanho de contexto (ex: 32768, 65536)")
    p_serve.add_argument("--kv-quant", default=None, choices=["f16", "q8_0", "q4_0"], help="Quantizacao do KV Cache (q4_0 economiza 4x VRAM)")
    p_serve.add_argument("--kv-ram", action="store_true", help="Aloca KV Cache na RAM do sistema (para contextos gigantes sem OOM)")
    p_serve.add_argument("--cache-dir", default=None, help="Pasta no SSD para salvar/recarregar KV cache de prompts longos")
    p_serve.add_argument("--draft", default=None, help="Modelo draft opcional para Speculative Decoding")
    p_serve.set_defaults(func=cmd_serve)

    p_desk = sub.add_parser("desktop", help="Abre a aplicacao Desktop com telemetria GPU/TPS e painel Harness")
    p_desk.add_argument("--port", type=int, default=7860)
    p_desk.add_argument("--no-browser", action="store_true")
    p_desk.set_defaults(func=lambda a: __import__("desktop_app").run_desktop(port=a.port, no_browser=a.no_browser))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
