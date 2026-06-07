"""
banco.py
--------
Responsável por gravar todos os KPIs, métricas estatísticas e
predições de ML no PostgreSQL — fonte de dados do Power BI.

Tabelas criadas automaticamente:
    mrp_kpi_acuracia_pp      → KPI 1: Acurácia do Ponto de Pedido
    mrp_kpi_aderencia_sc     → KPI 2: Taxa SC→PC
    mrp_kpi_lead_time        → KPI 3: Desvio de Lead Time
    mrp_kpi_cobertura        → KPI 4: Cobertura de Estoque
    mrp_kpi_ruptura          → KPI 5: Ruptura + Target ML
    mrp_kpi_score_geral      → Score consolidado do MRP
    mrp_estatistica          → Resultados do teste de hipótese e regressão
    mrp_ml_metricas          → Métricas dos modelos RF e XGBoost
    mrp_ml_predicoes         → Predições de risco por item
    mrp_historico_rodadas    → Histórico de cada execução do pipeline

Credenciais via .env — nunca hardcodar no código.
"""

import pandas as pd
import numpy as np
import os
import json
import logging
from datetime import datetime

from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# Configuração de log
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/banco.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

PASTA_PROCESSED = "data/processed"

# ─────────────────────────────────────────────
# Conexão com o PostgreSQL
# ─────────────────────────────────────────────

def criar_engine():
    """
    Cria a engine de conexão com o PostgreSQL usando variáveis do .env.

    Variáveis esperadas no .env:
        DB_HOST     → ex: localhost
        DB_PORT     → ex: 5432
        DB_NAME     → ex: mrp_analytics
        DB_USER     → ex: postgres
        DB_PASSWORD → ex: sua_senha
    """
    load_dotenv()

    host     = os.getenv("DB_HOST", "localhost")
    port     = os.getenv("DB_PORT", "5432")
    dbname   = os.getenv("DB_NAME", "mrp_analytics")
    user     = os.getenv("DB_USER", "postgres")
    password = os.getenv("DB_PASSWORD", "")

    url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{dbname}"

    try:
        engine = create_engine(url, pool_pre_ping=True)
        # Testa a conexão
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        log.info(f"  ✓ Conectado ao PostgreSQL: {host}:{port}/{dbname}")
        return engine
    except Exception as e:
        log.error(f"  ✗ Falha na conexão com PostgreSQL: {e}")
        log.error("    Verifique as variáveis no arquivo .env")
        raise


# ─────────────────────────────────────────────
# Funções de gravação por tabela
# ─────────────────────────────────────────────

def _gravar_dataframe(
    df: pd.DataFrame,
    tabela: str,
    engine,
    if_exists: str = "replace"
) -> bool:
    """
    Grava um DataFrame no PostgreSQL.

    Parâmetros:
        if_exists : 'replace' para substituir, 'append' para acrescentar
    """
    if df is None or df.empty:
        log.warning(f"  ⚠ DataFrame vazio — tabela '{tabela}' não gravada")
        return False

    try:
        # Converte colunas problemáticas
        df_clean = df.copy()
        for col in df_clean.columns:
            # Converte listas e dicionários para string (não suportados pelo PostgreSQL via pandas)
            if df_clean[col].dtype == object:
                df_clean[col] = df_clean[col].apply(
                    lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (list, dict)) else x
                )
            # Converte Categorical para string
            if hasattr(df_clean[col], "cat"):
                df_clean[col] = df_clean[col].astype(str)

        df_clean.to_sql(
            name=tabela,
            con=engine,
            if_exists=if_exists,
            index=False,
            method="multi",      # insere em lote (mais rápido)
            chunksize=500
        )
        log.info(f"  ✓ {tabela:<35} {len(df_clean):>6} registros gravados")
        return True
    except Exception as e:
        log.error(f"  ✗ Erro ao gravar '{tabela}': {e}")
        return False


def gravar_kpis(kpis: dict, engine) -> dict:
    """
    Grava todos os DataFrames de KPI no banco.

    Parâmetros:
        kpis   : dicionário de transformacao.executar_transformacao()
        engine : engine SQLAlchemy
    """
    log.info("→ Gravando KPIs no PostgreSQL...")

    mapa_tabelas = {
        "acuracia":  "mrp_kpi_acuracia_pp",
        "aderencia": "mrp_kpi_aderencia_sc",
        "lead_time": "mrp_kpi_lead_time",
        "cobertura": "mrp_kpi_cobertura",
        "ruptura":   "mrp_kpi_ruptura",
    }

    resultados = {}
    for chave, tabela in mapa_tabelas.items():
        df = kpis.get(chave)
        if isinstance(df, pd.DataFrame):
            resultados[tabela] = _gravar_dataframe(df, tabela, engine)

    # Score geral (dict → DataFrame de 1 linha)
    score = kpis.get("score")
    if isinstance(score, dict):
        df_score = pd.DataFrame([score])
        df_score["data_gravacao"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        resultados["mrp_kpi_score_geral"] = _gravar_dataframe(
            df_score, "mrp_kpi_score_geral", engine, if_exists="append"
        )

    return resultados


def gravar_estatisticas(resultados_estat: dict, engine) -> bool:
    """
    Grava os resultados do teste de hipótese e regressão linear.

    Parâmetros:
        resultados_estat : dicionário de estatistica.executar_estatistica()
    """
    log.info("→ Gravando resultados estatísticos no PostgreSQL...")

    rows = []
    for analise, resultado in resultados_estat.items():
        if isinstance(resultado, dict):
            for metrica, valor in resultado.items():
                if not isinstance(valor, (list, dict)):  # evita colunas complexas
                    rows.append({
                        "analise":       analise,
                        "metrica":       metrica,
                        "valor":         str(valor),
                        "data_analise":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })

    if rows:
        df_estat = pd.DataFrame(rows)
        return _gravar_dataframe(df_estat, "mrp_estatistica", engine, if_exists="append")
    return False


def gravar_ml(resultado_ml: dict, engine) -> dict:
    """
    Grava métricas dos modelos e predições de risco.

    Parâmetros:
        resultado_ml : dicionário de ml_modelo.executar_ml()
    """
    log.info("→ Gravando resultados de ML no PostgreSQL...")

    resultados = {}

    # Métricas dos modelos
    caminho_metricas = os.path.join(PASTA_PROCESSED, "ml_metricas_modelos.csv")
    if os.path.exists(caminho_metricas):
        df_metricas = pd.read_csv(caminho_metricas, sep=";", encoding="utf-8")
        df_metricas["data_gravacao"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        resultados["mrp_ml_metricas"] = _gravar_dataframe(
            df_metricas, "mrp_ml_metricas", engine, if_exists="append"
        )

    # Predições de risco
    df_pred = resultado_ml.get("predicoes")
    if isinstance(df_pred, pd.DataFrame):
        resultados["mrp_ml_predicoes"] = _gravar_dataframe(
            df_pred, "mrp_ml_predicoes", engine
        )

    return resultados


def gravar_historico_rodada(kpis: dict, resultado_ml: dict, engine) -> bool:
    """
    Registra um resumo de cada execução do pipeline para análise de evolução.
    Permite comparar rodadas do MRP ao longo do tempo no Power BI.
    """
    log.info("→ Gravando histórico da rodada no PostgreSQL...")

    score = kpis.get("score", {})
    modelos = resultado_ml.get("modelos", {})
    melhor  = modelos.get("melhor_modelo", "")

    # Contagem de itens por situação
    df_ruptura = kpis.get("ruptura")
    ruptura_stats = {}
    if isinstance(df_ruptura, pd.DataFrame) and "classificacao_ruptura" in df_ruptura.columns:
        ruptura_stats = df_ruptura["classificacao_ruptura"].value_counts().to_dict()

    rodada = {
        "data_rodada":            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "score_geral":            score.get("score_geral"),
        "classificacao_mrp":      score.get("classificacao"),
        "acuracia_pp_pct":        score.get("acuracia_pp_pct"),
        "aderencia_sc_pc_pct":    score.get("aderencia_sc_pc_pct"),
        "pontualidade_lt_pct":    score.get("pontualidade_lt_pct"),
        "ruptura_evitada_pct":    score.get("ruptura_evitada_pct"),
        "total_itens":            len(df_ruptura) if isinstance(df_ruptura, pd.DataFrame) else 0,
        "rupturas_evitadas":      ruptura_stats.get("RUPTURA_EVITADA", 0),
        "rupturas_ocorridas":     ruptura_stats.get("RUPTURA_OCORRIDA", 0),
        "rupturas_potenciais":    ruptura_stats.get("RUPTURA_POTENCIAL", 0),
        "modelo_ml_campeao":      modelos.get(melhor, {}).get("nome", ""),
        "auc_melhor_modelo":      modelos.get(melhor, {}).get("auc"),
        "f1_melhor_modelo":       modelos.get(melhor, {}).get("f1_score"),
    }

    df_rodada = pd.DataFrame([rodada])
    return _gravar_dataframe(df_rodada, "mrp_historico_rodadas", engine, if_exists="append")


# ─────────────────────────────────────────────
# Verificação das tabelas criadas
# ─────────────────────────────────────────────

def listar_tabelas(engine) -> list:
    """Lista todas as tabelas MRP criadas no banco."""
    with engine.connect() as conn:
        resultado = conn.execute(text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name LIKE 'mrp_%' "
            "ORDER BY table_name"
        ))
        tabelas = [row[0] for row in resultado]
    return tabelas


def verificar_contagens(engine) -> pd.DataFrame:
    """Retorna a contagem de registros de cada tabela MRP."""
    tabelas = listar_tabelas(engine)
    rows = []
    with engine.connect() as conn:
        for tabela in tabelas:
            try:
                count = conn.execute(text(f"SELECT COUNT(*) FROM {tabela}")).scalar()
                rows.append({"tabela": tabela, "registros": count})
            except Exception as e:
                rows.append({"tabela": tabela, "registros": f"ERRO: {e}"})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Pipeline completo
# ─────────────────────────────────────────────

def executar_banco(kpis: dict = None, resultado_estat: dict = None, resultado_ml: dict = None):
    """
    Executa toda a gravação no banco em sequência.

    Pode receber os resultados dos módulos anteriores diretamente,
    ou carrega os CSVs de data/processed/ se não forem passados.
    """
    log.info("=" * 55)
    log.info(f"BANCO MRP ANALYTICS — {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    log.info("=" * 55)

    os.makedirs("logs", exist_ok=True)

    engine = criar_engine()

    # Carrega de arquivo se não foram passados
    if kpis is None:
        kpis = {}
        mapa = {
            "acuracia":  "kpi_acuracia_pp",
            "aderencia": "kpi_aderencia_sc",
            "lead_time": "kpi_lead_time",
            "cobertura": "kpi_cobertura",
            "ruptura":   "kpi_ruptura",
        }
        for chave, arquivo in mapa.items():
            caminho = os.path.join(PASTA_PROCESSED, f"{arquivo}.csv")
            if os.path.exists(caminho):
                kpis[chave] = pd.read_csv(caminho, sep=";", encoding="utf-8")

        score_caminho = os.path.join(PASTA_PROCESSED, "kpi_score_geral.csv")
        if os.path.exists(score_caminho):
            df_score = pd.read_csv(score_caminho, sep=";", encoding="utf-8")
            kpis["score"] = df_score.iloc[0].to_dict() if not df_score.empty else {}

    if resultado_estat is None:
        caminho_json = os.path.join(PASTA_PROCESSED, "resultados_estatisticos.json")
        if os.path.exists(caminho_json):
            with open(caminho_json, "r", encoding="utf-8") as f:
                resultado_estat = json.load(f)

    if resultado_ml is None:
        resultado_ml = {"predicoes": None, "modelos": {}}
        caminho_pred = os.path.join(PASTA_PROCESSED, "ml_predicoes_risco.csv")
        if os.path.exists(caminho_pred):
            resultado_ml["predicoes"] = pd.read_csv(caminho_pred, sep=";", encoding="utf-8")

    # Grava tudo
    gravar_kpis(kpis, engine)

    if resultado_estat:
        gravar_estatisticas(resultado_estat, engine)

    if resultado_ml:
        gravar_ml(resultado_ml, engine)

    gravar_historico_rodada(kpis, resultado_ml, engine)

    # Resumo final
    log.info("-" * 55)
    log.info("RESUMO DAS TABELAS NO POSTGRESQL:")
    df_contagens = verificar_contagens(engine)
    for _, row in df_contagens.iterrows():
        log.info(f"  {row['tabela']:<40} {row['registros']:>6} registros")
    log.info("=" * 55)

    return df_contagens


# ─────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df_resumo = executar_banco()
    print("\n✅ Gravação no PostgreSQL concluída.")
    print("\n📋 Tabelas disponíveis para o Power BI:")
    print(df_resumo.to_string(index=False))
    print("\n   Verifique logs/banco.log")