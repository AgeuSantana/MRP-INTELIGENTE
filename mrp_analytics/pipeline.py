"""
pipeline.py
-----------
Orquestrador principal do MRP Analytics.
Executa todos os módulos em sequência com um único comando.

Uso:
    python pipeline.py
    python pipeline.py --etapa ingestao
    python pipeline.py --etapa transformacao
    python pipeline.py --etapa estatistica
    python pipeline.py --etapa ml
    python pipeline.py --etapa banco
"""

import argparse
import logging
import sys
import os
from datetime import datetime

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/pipeline.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# Adiciona src/ ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def executar_pipeline_completo():
    """Executa todos os módulos em sequência, passando os resultados entre eles."""
    inicio = datetime.now()

    log.info("=" * 60)
    log.info(f"  PIPELINE MRP ANALYTICS — {inicio.strftime('%d/%m/%Y %H:%M:%S')}")
    log.info("=" * 60)

    # ── 1. Ingestão ──────────────────────────────────────────
    log.info("\n[1/5] INGESTÃO")
    from ingestao import carregar_todos, salvar_processados
    dados = carregar_todos()
    salvar_processados(dados)

    # ── 2. Transformação ─────────────────────────────────────
    log.info("\n[2/5] TRANSFORMAÇÃO E KPIs")
    from transformacao import executar_transformacao
    kpis = executar_transformacao(dados)

    # ── 3. Estatística ───────────────────────────────────────
    log.info("\n[3/5] ANÁLISES ESTATÍSTICAS")
    from estatistica import executar_estatistica
    resultado_estat = executar_estatistica(kpis)

    # ── 4. Machine Learning ──────────────────────────────────
    log.info("\n[4/5] MACHINE LEARNING")
    from ml_modelo import executar_ml
    resultado_ml = executar_ml(kpis)

    # ── 5. Banco de Dados ────────────────────────────────────
    log.info("\n[5/5] GRAVAÇÃO NO POSTGRESQL")
    from banco import executar_banco
    df_resumo = executar_banco(kpis, resultado_estat, resultado_ml)

    # ── Resumo final ─────────────────────────────────────────
    duracao = (datetime.now() - inicio).seconds
    score   = kpis.get("score", {})

    log.info("\n" + "=" * 60)
    log.info("  PIPELINE CONCLUÍDO COM SUCESSO")
    log.info(f"  Duração     : {duracao}s")
    log.info(f"  Score MRP   : {score.get('score_geral', 'N/A')} — {score.get('classificacao', '')}")

    if resultado_ml.get("modelos"):
        modelos  = resultado_ml["modelos"]
        melhor   = modelos.get("melhor_modelo", "")
        auc_val  = modelos.get(melhor, {}).get("auc", "N/A")
        log.info(f"  Modelo ML   : {modelos.get(melhor, {}).get('nome', '')} (AUC={auc_val})")

    log.info("  Power BI    : Atualizar dados no dashboard")
    log.info("=" * 60)

    print(f"\n✅ Pipeline completo executado em {duracao}s")
    print(f"   Score MRP: {score.get('score_geral', 'N/A')} — {score.get('classificacao', '')}")
    print("   Abra o Power BI e clique em 'Atualizar' para ver os novos dados.\n")


def executar_etapa(etapa: str):
    """Executa apenas uma etapa específica do pipeline."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

    if etapa == "ingestao":
        from ingestao import carregar_todos, salvar_processados
        dados = carregar_todos()
        salvar_processados(dados)

    elif etapa == "transformacao":
        from transformacao import executar_transformacao
        executar_transformacao()

    elif etapa == "estatistica":
        from estatistica import executar_estatistica
        executar_estatistica()

    elif etapa == "ml":
        from ml_modelo import executar_ml
        executar_ml()

    elif etapa == "banco":
        from banco import executar_banco
        executar_banco()

    else:
        print(f"Etapa desconhecida: '{etapa}'")
        print("Etapas disponíveis: ingestao, transformacao, estatistica, ml, banco")
        sys.exit(1)

    print(f"\n✅ Etapa '{etapa}' concluída.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline MRP Analytics")
    parser.add_argument(
        "--etapa",
        type=str,
        default=None,
        help="Etapa específica a executar (ingestao|transformacao|estatistica|ml|banco)"
    )
    args = parser.parse_args()

    if args.etapa:
        executar_etapa(args.etapa)
    else:
        executar_pipeline_completo()