"""
estatistica.py
--------------
Análises estatísticas do MRP:

    1. Teste de Hipótese (Teste t / Wilcoxon)
       H₀: Lead time cadastrado = Lead time real
       H₁: Existe desvio significativo

    2. Regressão Linear Simples
       Y = dias de cobertura de estoque
       X = consumo médio diário de matéria-prima

Entrada : DataFrames de transformacao.py ou CSVs de data/processed/
Saída   : Resultados estatísticos salvos em data/processed/ para o banco e Power BI
"""

import pandas as pd
import numpy as np
import os
import logging
import json
from datetime import datetime

from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import matplotlib
matplotlib.use("Agg")   # sem janela gráfica — salva em arquivo
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────
# Configuração de log
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/estatistica.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

PASTA_PROCESSED = "data/processed"
PASTA_GRAFICOS  = "data/graficos"


def _garantir_pastas():
    os.makedirs(PASTA_PROCESSED, exist_ok=True)
    os.makedirs(PASTA_GRAFICOS, exist_ok=True)
    os.makedirs("logs", exist_ok=True)


# ─────────────────────────────────────────────
# 1. TESTE DE HIPÓTESE — Lead Time
# ─────────────────────────────────────────────

def teste_hipotese_lead_time(df_lead_time: pd.DataFrame) -> dict:
    """
    Testa se o lead time cadastrado no Protheus é estatisticamente
    diferente do lead time real de entrega.

    H₀ : Não há diferença significativa (lead time cadastrado está correto)
    H₁ : Existe diferença significativa (lead time cadastrado está errado)

    Escolha do teste:
        - Shapiro-Wilk para normalidade
        - Se normal → Teste t pareado
        - Se não normal → Wilcoxon (não paramétrico)

    Parâmetros:
        df_lead_time : DataFrame de kpi_lead_time (transformacao.py)
                       Precisa das colunas lead_time_cadastrado e lead_time_real_medio

    Retorna dicionário com todos os resultados para gravar no banco.
    """
    log.info("→ Executando Teste de Hipótese: Lead Time Cadastrado vs. Real...")

    colunas_necessarias = ["lead_time_cadastrado", "lead_time_real_medio"]
    for col in colunas_necessarias:
        if col not in df_lead_time.columns:
            log.error(f"  ✗ Coluna '{col}' não encontrada em df_lead_time")
            return {}

    # Remove nulos
    df = df_lead_time[colunas_necessarias].dropna()
    n  = len(df)

    if n < 5:
        log.warning(f"  ⚠ Amostra muito pequena (n={n}) — resultados podem não ser confiáveis")

    cadastrado = df["lead_time_cadastrado"].values
    real       = df["lead_time_real_medio"].values
    diferencas = real - cadastrado

    # ── Teste de Normalidade (Shapiro-Wilk) ──
    if n >= 3:
        stat_sw, p_sw = stats.shapiro(diferencas)
        normal = p_sw > 0.05
    else:
        stat_sw, p_sw, normal = None, None, False

    log.info(f"  Shapiro-Wilk: stat={stat_sw:.4f}, p={p_sw:.4f} → {'Normal' if normal else 'Não normal'}")

    # ── Teste Principal ──
    alfa = 0.05

    if normal:
        # Teste t pareado
        stat_teste, p_valor = stats.ttest_rel(real, cadastrado)
        nome_teste = "Teste t Pareado"
    else:
        # Wilcoxon (não paramétrico)
        stat_teste, p_valor = stats.wilcoxon(diferencas)
        nome_teste = "Wilcoxon"

    rejeita_h0 = p_valor < alfa

    # ── Tamanho do Efeito (Cohen's d) ──
    desvio = np.std(diferencas, ddof=1)
    cohens_d = np.mean(diferencas) / desvio if desvio > 0 else 0

    # Interpretação
    if abs(cohens_d) < 0.2:
        tamanho_efeito = "NEGLIGIVEL"
    elif abs(cohens_d) < 0.5:
        tamanho_efeito = "PEQUENO"
    elif abs(cohens_d) < 0.8:
        tamanho_efeito = "MEDIO"
    else:
        tamanho_efeito = "GRANDE"

    # ── Intervalo de Confiança 95% para a diferença média ──
    media_diff = np.mean(diferencas)
    erro_padrao = stats.sem(diferencas)
    ic_95 = stats.t.interval(0.95, df=n-1, loc=media_diff, scale=erro_padrao)

    resultado = {
        "data_analise":          datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_amostras":            int(n),
        "media_lead_time_cad":   round(float(np.mean(cadastrado)), 2),
        "media_lead_time_real":  round(float(np.mean(real)), 2),
        "media_diferenca_dias":  round(float(media_diff), 2),
        "desvio_padrao_diff":    round(float(desvio), 2),
        "shapiro_stat":          round(float(stat_sw), 4) if stat_sw else None,
        "shapiro_p":             round(float(p_sw), 4) if p_sw else None,
        "distribuicao_normal":   bool(normal),
        "nome_teste":            nome_teste,
        "estatistica_teste":     round(float(stat_teste), 4),
        "p_valor":               round(float(p_valor), 6),
        "alfa":                  alfa,
        "rejeita_h0":            bool(rejeita_h0),
        "cohens_d":              round(float(cohens_d), 4),
        "tamanho_efeito":        tamanho_efeito,
        "ic_95_inferior":        round(float(ic_95[0]), 2),
        "ic_95_superior":        round(float(ic_95[1]), 2),
        "conclusao": (
            f"CADASTRO DESATUALIZADO — o lead time real difere em média "
            f"{abs(media_diff):.1f} dias do cadastrado (p={p_valor:.4f}). "
            f"Recomenda-se atualizar os cadastros no Protheus."
            if rejeita_h0 else
            f"CADASTRO ADEQUADO — não há evidência estatística de diferença "
            f"significativa entre lead time cadastrado e real (p={p_valor:.4f})."
        )
    }

    log.info(f"  ✓ {nome_teste}: stat={stat_teste:.4f}, p={p_valor:.6f}")
    log.info(f"  ✓ Rejeita H₀: {rejeita_h0} | Cohen's d: {cohens_d:.4f} ({tamanho_efeito})")
    log.info(f"  ✓ Conclusão: {resultado['conclusao']}")

    # ── Gráfico: Distribuição das diferenças ──
    _grafico_distribuicao_lead_time(diferencas, resultado)

    return resultado


def _grafico_distribuicao_lead_time(diferencas: np.ndarray, resultado: dict):
    """Gera histograma + boxplot das diferenças de lead time."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Teste de Hipótese — Lead Time Cadastrado vs. Real", fontsize=13, fontweight="bold")

    # Histograma
    axes[0].hist(diferencas, bins=15, color="#2196F3", edgecolor="white", alpha=0.85)
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1.5, label="Sem diferença")
    axes[0].axvline(resultado["media_diferenca_dias"], color="orange",
                    linestyle="-", linewidth=2, label=f"Média: {resultado['media_diferenca_dias']:.1f} dias")
    axes[0].set_xlabel("Diferença (Lead Time Real − Cadastrado) em dias")
    axes[0].set_ylabel("Frequência")
    axes[0].set_title("Distribuição das Diferenças")
    axes[0].legend()

    # Boxplot
    axes[1].boxplot(diferencas, patch_artist=True,
                    boxprops=dict(facecolor="#2196F3", alpha=0.7),
                    medianprops=dict(color="red", linewidth=2))
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.5, label="Sem diferença")
    axes[1].set_ylabel("Diferença em dias")
    axes[1].set_title(f"{resultado['nome_teste']} — p={resultado['p_valor']:.4f}\n"
                      f"{'✓ Rejeita H₀' if resultado['rejeita_h0'] else '✗ Não rejeita H₀'}")
    axes[1].legend()

    plt.tight_layout()
    caminho = os.path.join(PASTA_GRAFICOS, "hipotese_lead_time.png")
    plt.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  💾 Gráfico salvo: {caminho}")


# ─────────────────────────────────────────────
# 2. REGRESSÃO LINEAR SIMPLES — Cobertura de Estoque
# ─────────────────────────────────────────────

def regressao_cobertura_estoque(df_cobertura: pd.DataFrame) -> dict:
    """
    Regressão Linear Simples para prever os dias de cobertura do estoque.

    Y (dependente)   : cobertura_dias — quantos dias o estoque dura
    X (independente) : consumo_medio_diario — ritmo de consumo da produção

    Quanto maior o consumo, menor a cobertura.
    O modelo permite projetar quando o estoque vai zerar dado um ritmo de produção.

    Retorna dicionário com coeficientes, métricas e predições.
    """
    log.info("→ Executando Regressão Linear: Cobertura vs. Consumo Médio Diário...")

    colunas = ["codigo_produto", "consumo_medio_diario", "cobertura_dias",
               "estoque_atual", "ponto_pedido"]
    for col in ["consumo_medio_diario", "cobertura_dias"]:
        if col not in df_cobertura.columns:
            log.error(f"  ✗ Coluna '{col}' não encontrada em df_cobertura")
            return {}

    # Remove itens sem movimento e outliers extremos
    df = df_cobertura[
        (df_cobertura["consumo_medio_diario"] > 0) &
        (df_cobertura["cobertura_dias"].notna()) &
        (df_cobertura["cobertura_dias"] < 365)      # remove coberturas irreais (> 1 ano)
    ].copy()

    n = len(df)
    if n < 5:
        log.warning(f"  ⚠ Amostra insuficiente para regressão (n={n})")
        return {}

    X = df["consumo_medio_diario"].values
    y = df["cobertura_dias"].values

    # ── Regressão via statsmodels (mais detalhada) ──
    X_const = add_constant(X)
    modelo   = OLS(y, X_const).fit()

    intercepto  = modelo.params[0]
    coeficiente = modelo.params[1]
    r2          = modelo.rsquared
    r2_adj      = modelo.rsquared_adj
    p_intercepto  = modelo.pvalues[0]
    p_coeficiente = modelo.pvalues[1]
    rmse          = np.sqrt(modelo.mse_resid)

    # Predições do modelo
    df["cobertura_prevista"] = modelo.predict(X_const).round(1)
    df["residuo"]            = (df["cobertura_dias"] - df["cobertura_prevista"]).round(2)

    resultado = {
        "data_analise":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_amostras":        int(n),
        "intercepto":        round(float(intercepto), 4),
        "coeficiente":       round(float(coeficiente), 4),
        "r2":                round(float(r2), 4),
        "r2_ajustado":       round(float(r2_adj), 4),
        "rmse":              round(float(rmse), 4),
        "p_valor_intercept": round(float(p_intercepto), 6),
        "p_valor_coef":      round(float(p_coeficiente), 6),
        "significativo":     bool(p_coeficiente < 0.05),
        "formula":           f"cobertura_dias = {intercepto:.2f} + ({coeficiente:.2f} × consumo_medio_diario)",
        "interpretacao": (
            f"Para cada unidade adicional de consumo diário, a cobertura "
            f"{'diminui' if coeficiente < 0 else 'aumenta'} em "
            f"{abs(coeficiente):.2f} dias. "
            f"O modelo explica {r2*100:.1f}% da variação na cobertura (R²={r2:.4f})."
        )
    }

    log.info(f"  ✓ R² = {r2:.4f} | RMSE = {rmse:.4f}")
    log.info(f"  ✓ Coeficiente: {coeficiente:.4f} (p={p_coeficiente:.6f})")
    log.info(f"  ✓ {resultado['formula']}")

    # Salva predições
    df_pred = df[["codigo_produto", "consumo_medio_diario",
                  "cobertura_dias", "cobertura_prevista", "residuo"]].copy()
    if "descricao" in df.columns:
        df_pred.insert(1, "descricao", df["descricao"])

    caminho_pred = os.path.join(PASTA_PROCESSED, "regressao_predicoes.csv")
    df_pred.to_csv(caminho_pred, index=False, encoding="utf-8", sep=";")
    log.info(f"  💾 Predições salvas: {caminho_pred}")

    # ── Gráfico ──
    _grafico_regressao(df, resultado)

    return resultado


def _grafico_regressao(df: pd.DataFrame, resultado: dict):
    """Gera scatter plot com linha de regressão e resíduos."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Regressão Linear — Cobertura de Estoque vs. Consumo Diário",
                 fontsize=13, fontweight="bold")

    # Scatter + linha de regressão
    axes[0].scatter(df["consumo_medio_diario"], df["cobertura_dias"],
                    alpha=0.6, color="#2196F3", edgecolors="white", s=60)

    x_linha = np.linspace(df["consumo_medio_diario"].min(),
                          df["consumo_medio_diario"].max(), 100)
    y_linha = resultado["intercepto"] + resultado["coeficiente"] * x_linha
    axes[0].plot(x_linha, y_linha, color="red", linewidth=2, label="Regressão")
    axes[0].set_xlabel("Consumo Médio Diário (unid.)")
    axes[0].set_ylabel("Cobertura (dias)")
    axes[0].set_title(f"R² = {resultado['r2']:.4f} | p = {resultado['p_valor_coef']:.4f}")
    axes[0].legend()

    # Resíduos
    axes[1].scatter(df["cobertura_prevista"], df["residuo"],
                    alpha=0.6, color="#FF9800", edgecolors="white", s=60)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Cobertura Prevista (dias)")
    axes[1].set_ylabel("Resíduo")
    axes[1].set_title("Análise de Resíduos")

    plt.tight_layout()
    caminho = os.path.join(PASTA_GRAFICOS, "regressao_cobertura.png")
    plt.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  💾 Gráfico salvo: {caminho}")


# ─────────────────────────────────────────────
# Pipeline completo
# ─────────────────────────────────────────────

def executar_estatistica(kpis: dict = None) -> dict:
    """
    Executa todas as análises estatísticas.

    Parâmetros:
        kpis : dicionário vindo de transformacao.executar_transformacao()
               Se None, carrega os CSVs de data/processed/

    Retorna dicionário com resultados de cada análise.
    """
    _garantir_pastas()

    log.info("=" * 55)
    log.info(f"ESTATÍSTICA MRP ANALYTICS — {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    log.info("=" * 55)

    # Carrega dados se não foram passados
    if kpis is None:
        kpis = {}
        for nome in ["lead_time", "cobertura"]:
            caminho = os.path.join(PASTA_PROCESSED, f"kpi_{nome}.csv")
            if os.path.exists(caminho):
                df = pd.read_csv(caminho, sep=";", encoding="utf-8")
                for col in df.select_dtypes(include="object").columns:
                    df[col] = pd.to_numeric(df[col], errors="ignore")
                kpis[nome] = df
            else:
                log.warning(f"  ⚠ {caminho} não encontrado")
                kpis[nome] = None

    resultados = {}

    # Teste de hipótese
    if kpis.get("lead_time") is not None:
        resultados["hipotese_lead_time"] = teste_hipotese_lead_time(kpis["lead_time"])
    else:
        log.warning("  ⚠ Pulando teste de hipótese — dados de lead time indisponíveis")

    # Regressão linear
    if kpis.get("cobertura") is not None:
        resultados["regressao_cobertura"] = regressao_cobertura_estoque(kpis["cobertura"])
    else:
        log.warning("  ⚠ Pulando regressão — dados de cobertura indisponíveis")

    # Salva resultados em JSON (para banco.py e Power BI)
    caminho_json = os.path.join(PASTA_PROCESSED, "resultados_estatisticos.json")
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2, default=str)
    log.info(f"  💾 Resultados estatísticos salvos: {caminho_json}")

    # Salva em CSV tabular para o Power BI
    rows = []
    for analise, res in resultados.items():
        if isinstance(res, dict):
            for metrica, valor in res.items():
                rows.append({"analise": analise, "metrica": metrica, "valor": str(valor)})
    if rows:
        pd.DataFrame(rows).to_csv(
            os.path.join(PASTA_PROCESSED, "kpi_estatisticas.csv"),
            index=False, encoding="utf-8", sep=";"
        )

    log.info("=" * 55)
    return resultados


# ─────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────
if __name__ == "__main__":
    resultados = executar_estatistica()

    print("\n✅ Análises estatísticas concluídas.")
    if "hipotese_lead_time" in resultados:
        h = resultados["hipotese_lead_time"]
        print(f"\n📊 Teste de Hipótese — Lead Time")
        print(f"   Teste      : {h.get('nome_teste')}")
        print(f"   p-valor    : {h.get('p_valor')}")
        print(f"   Rejeita H₀ : {h.get('rejeita_h0')}")
        print(f"   Conclusão  : {h.get('conclusao')}")

    if "regressao_cobertura" in resultados:
        r = resultados["regressao_cobertura"]
        print(f"\n📈 Regressão Linear — Cobertura de Estoque")
        print(f"   R²        : {r.get('r2')}")
        print(f"   Fórmula   : {r.get('formula')}")
        print(f"   Interpreta: {r.get('interpretacao')}")

    print("\n   Verifique data/processed/, data/graficos/ e logs/estatistica.log")