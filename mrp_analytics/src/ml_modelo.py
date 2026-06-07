"""
ml_modelo.py
------------
Modelos de Machine Learning para classificação de risco de ruptura de estoque.

Pipeline:
    1. Preparação das features a partir dos KPIs calculados
    2. Treinamento: Random Forest e XGBoost
    3. Avaliação: Matriz de Confusão, Curva ROC, AUC
    4. Interpretabilidade: Feature Importance
    5. Predição de risco para todos os itens ativos

Target binário:
    ruptura = 1 → estoque zerou ou ficou abaixo do mínimo
    ruptura = 0 → MRP funcionou, estoque mantido

Entrada : DataFrames de transformacao.py (especialmente kpi_ruptura)
Saída   : Predições, métricas e gráficos salvos em data/processed/ e data/graficos/
"""

import pandas as pd
import numpy as np
import os
import json
import logging
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────
# Configuração de log
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/ml_modelo.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

PASTA_PROCESSED = "data/processed"
PASTA_GRAFICOS  = "data/graficos"
SEED            = 42   # reprodutibilidade


def _garantir_pastas():
    os.makedirs(PASTA_PROCESSED, exist_ok=True)
    os.makedirs(PASTA_GRAFICOS, exist_ok=True)
    os.makedirs("logs", exist_ok=True)


# ─────────────────────────────────────────────
# 1. PREPARAÇÃO DAS FEATURES
# ─────────────────────────────────────────────

def preparar_features(kpis: dict) -> pd.DataFrame:
    """
    Constrói o DataFrame de features para os modelos de ML,
    cruzando todos os KPIs calculados.

    Features utilizadas:
        - estoque_atual
        - ponto_pedido
        - estoque_minimo
        - lead_time_cadastrado
        - consumo_medio_diario
        - cobertura_dias
        - desvio_medio_dias (lead time)
        - taxa_conversao_pct (SC→PC)
        - tempo_medio_aprovacao
        - margem_ponto_pedido_pct

    Target:
        - ruptura (0 ou 1) — vindo de kpi_ruptura
    """
    log.info("→ Preparando features para ML...")

    df_ruptura   = kpis.get("ruptura")
    df_cobertura = kpis.get("cobertura")
    df_acuracia  = kpis.get("acuracia")
    df_aderencia = kpis.get("aderencia")
    df_lead_time = kpis.get("lead_time")

    if df_ruptura is None:
        log.error("  ✗ df_ruptura é obrigatório para ML")
        return pd.DataFrame()

    # Base: ruptura com cobertura
    df = df_ruptura.copy()

    # Junta cobertura se não vier junto
    if df_cobertura is not None and "consumo_medio_diario" not in df.columns:
        cols_cob = ["codigo_produto", "consumo_medio_diario", "cobertura_dias"]
        cols_cob = [c for c in cols_cob if c in df_cobertura.columns]
        df = df.merge(df_cobertura[cols_cob], on="codigo_produto", how="left", suffixes=("", "_cob"))

    # Junta acurácia do ponto de pedido
    if df_acuracia is not None and "margem_ponto_pedido_pct" in df_acuracia.columns:
        df = df.merge(
            df_acuracia[["codigo_produto", "acuracia_pct", "margem_ponto_pedido_pct"]],
            on="codigo_produto", how="left"
        )

    # Junta aderência SC→PC
    if df_aderencia is not None:
        cols_ad = ["codigo_produto", "taxa_conversao_pct", "tempo_medio_aprovacao"]
        cols_ad = [c for c in cols_ad if c in df_aderencia.columns]
        df = df.merge(df_aderencia[cols_ad], on="codigo_produto", how="left")

    # Junta desvio de lead time
    if df_lead_time is not None and "desvio_medio_dias" in df_lead_time.columns:
        df = df.merge(
            df_lead_time[["codigo_produto", "desvio_medio_dias", "taxa_pontualidade_pct"]],
            on="codigo_produto", how="left"
        )

    # ── Features de engenharia ──
    if "estoque_atual" in df.columns and "ponto_pedido" in df.columns:
        df["razao_estoque_pp"] = (df["estoque_atual"] / df["ponto_pedido"].replace(0, np.nan)).round(4)

    if "cobertura_dias" in df.columns and "lead_time_cadastrado" in df.columns:
        df["folga_cobertura_lt"] = df["cobertura_dias"] - df["lead_time_cadastrado"]

    # Lista de features numéricas para o modelo
    features_candidatas = [
        "estoque_atual", "ponto_pedido", "estoque_minimo", "estoque_maximo",
        "lead_time_cadastrado", "consumo_medio_diario", "cobertura_dias",
        "acuracia_pct", "margem_ponto_pedido_pct",
        "taxa_conversao_pct", "tempo_medio_aprovacao",
        "desvio_medio_dias", "taxa_pontualidade_pct",
        "razao_estoque_pp", "folga_cobertura_lt",
    ]

    # Mantém apenas as colunas que existem
    features_usadas = [f for f in features_candidatas if f in df.columns]

    # Remove linhas sem target
    df = df.dropna(subset=["ruptura"])
    df["ruptura"] = df["ruptura"].astype(int)

    # Preenche nulos nas features com mediana (estratégia conservadora)
    for col in features_usadas:
        mediana = df[col].median()
        df[col] = df[col].fillna(mediana)

    log.info(f"  ✓ Features preparadas: {len(features_usadas)} variáveis, {len(df)} itens")
    log.info(f"  ✓ Distribuição do target — ruptura=1: {df['ruptura'].sum()} | ruptura=0: {(df['ruptura']==0).sum()}")

    df.attrs["features"] = features_usadas
    return df


# ─────────────────────────────────────────────
# 2. TREINAMENTO DOS MODELOS
# ─────────────────────────────────────────────

def treinar_modelos(df_features: pd.DataFrame) -> dict:
    """
    Treina Random Forest e XGBoost com validação cruzada estratificada.

    Retorna dicionário com modelos treinados, métricas e predições.
    """
    log.info("→ Treinando modelos Random Forest e XGBoost...")

    features = df_features.attrs.get("features", [])
    if not features:
        log.error("  ✗ Nenhuma feature disponível para treinamento")
        return {}

    X = df_features[features].values
    y = df_features["ruptura"].values

    # Verifica balanceamento
    n_pos = y.sum()
    n_neg = (y == 0).sum()
    ratio = n_neg / n_pos if n_pos > 0 else 1
    log.info(f"  Razão negativo/positivo: {ratio:.2f}")

    # Split treino/teste estratificado
    if len(df_features) < 20:
        log.warning("  ⚠ Dataset pequeno — usando 70/30 sem validação cruzada")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=SEED, stratify=y if n_pos >= 2 else None
        )
        usar_cv = False
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=SEED, stratify=y
        )
        usar_cv = True

    resultados = {}

    # ── Random Forest ──────────────────────────────────────────
    log.info("  Treinando Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        class_weight="balanced",   # lida com desbalanceamento
        random_state=SEED,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    resultados["random_forest"] = _avaliar_modelo(
        modelo=rf,
        nome="Random Forest",
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        features=features,
        usar_cv=usar_cv
    )
    resultados["random_forest"]["modelo"] = rf

    # ── XGBoost ────────────────────────────────────────────────
    log.info("  Treinando XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=ratio,    # lida com desbalanceamento
        eval_metric="logloss",
        random_state=SEED,
        verbosity=0
    )
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    resultados["xgboost"] = _avaliar_modelo(
        modelo=xgb_model,
        nome="XGBoost",
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        features=features,
        usar_cv=usar_cv
    )
    resultados["xgboost"]["modelo"] = xgb_model

    # Armazena splits para gráficos
    resultados["_splits"] = {
        "X_test": X_test, "y_test": y_test,
        "features": features
    }

    # Identifica modelo campeão pelo AUC
    auc_rf  = resultados["random_forest"]["auc"]
    auc_xgb = resultados["xgboost"]["auc"]
    melhor  = "random_forest" if auc_rf >= auc_xgb else "xgboost"
    resultados["melhor_modelo"] = melhor

    log.info(f"  ✓ AUC Random Forest : {auc_rf:.4f}")
    log.info(f"  ✓ AUC XGBoost       : {auc_xgb:.4f}")
    log.info(f"  ✓ Modelo campeão    : {melhor.upper()}")

    return resultados


def _avaliar_modelo(modelo, nome, X_train, X_test,
                    y_train, y_test, features, usar_cv) -> dict:
    """Calcula todas as métricas de avaliação para um modelo."""
    y_pred      = modelo.predict(X_test)
    y_proba     = modelo.predict_proba(X_test)[:, 1]

    # Métricas básicas
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0,0], 0, 0, cm[-1,-1])

    # ROC / AUC
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    auc_score = auc(fpr, tpr)

    # Validação cruzada (se dataset suficientemente grande)
    cv_scores = None
    if usar_cv:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = cross_val_score(modelo, X_train, y_train, cv=skf, scoring="roc_auc")

    # Feature importance
    if hasattr(modelo, "feature_importances_"):
        importancias = pd.DataFrame({
            "feature":    features,
            "importancia": modelo.feature_importances_
        }).sort_values("importancia", ascending=False).reset_index(drop=True)
    else:
        importancias = pd.DataFrame()

    resultado = {
        "nome":              nome,
        "acuracia":          round(float(acc), 4),
        "precisao":          round(float(prec), 4),
        "recall":            round(float(rec), 4),
        "f1_score":          round(float(f1), 4),
        "auc":               round(float(auc_score), 4),
        "tp":                int(tp), "fp": int(fp),
        "tn":                int(tn), "fn": int(fn),
        "cm":                cm.tolist(),
        "fpr":               fpr.tolist(),
        "tpr":               tpr.tolist(),
        "cv_auc_medio":      round(float(cv_scores.mean()), 4) if cv_scores is not None else None,
        "cv_auc_std":        round(float(cv_scores.std()), 4) if cv_scores is not None else None,
        "feature_importance": importancias.to_dict("records"),
        "y_pred":            y_pred.tolist(),
        "y_proba":           y_proba.tolist(),
        "y_test":            y_test.tolist(),
    }

    log.info(f"    {nome}: ACC={acc:.4f} | PREC={prec:.4f} | REC={rec:.4f} | F1={f1:.4f} | AUC={auc_score:.4f}")

    return resultado


# ─────────────────────────────────────────────
# 3. GRÁFICOS
# ─────────────────────────────────────────────

def gerar_graficos(resultados_modelos: dict, df_features: pd.DataFrame):
    """Gera todos os gráficos de avaliação dos modelos."""
    log.info("→ Gerando gráficos de ML...")

    splits = resultados_modelos.get("_splits", {})
    y_test = np.array(splits.get("y_test", []))

    # ── Matrizes de Confusão ──────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Matrizes de Confusão — Random Forest vs. XGBoost",
                 fontsize=13, fontweight="bold")

    for ax, nome_key in zip(axes, ["random_forest", "xgboost"]):
        res = resultados_modelos[nome_key]
        cm  = np.array(res["cm"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Previsto: Sem Ruptura", "Previsto: Ruptura"],
            yticklabels=["Real: Sem Ruptura", "Real: Ruptura"]
        )
        ax.set_title(
            f"{res['nome']}\n"
            f"ACC={res['acuracia']:.2%} | F1={res['f1_score']:.2%} | AUC={res['auc']:.4f}"
        )
        ax.set_ylabel("Valor Real")
        ax.set_xlabel("Valor Previsto")

    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_GRAFICOS, "matriz_confusao.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Curvas ROC ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Aleatório (AUC=0.50)")

    cores = {"random_forest": "#2196F3", "xgboost": "#FF9800"}
    for nome_key in ["random_forest", "xgboost"]:
        res = resultados_modelos[nome_key]
        ax.plot(
            res["fpr"], res["tpr"],
            color=cores[nome_key], linewidth=2.5,
            label=f"{res['nome']} (AUC={res['auc']:.4f})"
        )

    ax.set_xlabel("Taxa de Falsos Positivos", fontsize=11)
    ax.set_ylabel("Taxa de Verdadeiros Positivos", fontsize=11)
    ax.set_title("Curva ROC — Risco de Ruptura de Estoque", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_GRAFICOS, "curva_roc.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Feature Importance — Melhor Modelo ────────────────────
    melhor = resultados_modelos.get("melhor_modelo", "xgboost")
    fi     = pd.DataFrame(resultados_modelos[melhor]["feature_importance"])

    if not fi.empty:
        fi = fi.head(10)  # top 10
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.barh(fi["feature"][::-1], fi["importancia"][::-1],
                       color="#2196F3", edgecolor="white", alpha=0.85)
        ax.set_xlabel("Importância", fontsize=11)
        ax.set_title(
            f"Top 10 Features — {resultados_modelos[melhor]['nome']}\n"
            f"(Modelo Campeão — AUC={resultados_modelos[melhor]['auc']:.4f})",
            fontsize=12, fontweight="bold"
        )
        # Adiciona valores nas barras
        for bar, val in zip(bars, fi["importancia"][::-1]):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_GRAFICOS, "feature_importance.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # ── Comparativo de Métricas ───────────────────────────────
    metricas   = ["acuracia", "precisao", "recall", "f1_score", "auc"]
    labels_pt  = ["Acurácia", "Precisão", "Recall", "F1-Score", "AUC"]
    rf_vals    = [resultados_modelos["random_forest"][m] for m in metricas]
    xgb_vals   = [resultados_modelos["xgboost"][m] for m in metricas]

    x = np.arange(len(metricas))
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - 0.2, rf_vals,  0.35, label="Random Forest", color="#2196F3", alpha=0.85)
    bars2 = ax.bar(x + 0.2, xgb_vals, 0.35, label="XGBoost",       color="#FF9800", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_pt, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Comparativo de Métricas — Random Forest vs. XGBoost",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_GRAFICOS, "comparativo_metricas.png"), dpi=150, bbox_inches="tight")
    plt.close()

    log.info(f"  ✓ Gráficos salvos em {PASTA_GRAFICOS}/")


# ─────────────────────────────────────────────
# 4. PREDIÇÃO DE RISCO — Todos os Itens
# ─────────────────────────────────────────────

def gerar_predicoes(df_features: pd.DataFrame, resultados_modelos: dict) -> pd.DataFrame:
    """
    Aplica o modelo campeão a todos os itens e retorna a probabilidade
    de ruptura para cada um — alimenta o dashboard executivo.
    """
    log.info("→ Gerando predições de risco para todos os itens...")

    melhor   = resultados_modelos.get("melhor_modelo", "xgboost")
    modelo   = resultados_modelos[melhor]["modelo"]
    features = resultados_modelos["_splits"]["features"]

    X = df_features[features].values
    probabilidades = modelo.predict_proba(X)[:, 1]
    predicoes      = modelo.predict(X)

    df_pred = df_features[["codigo_produto"]].copy()
    if "descricao" in df_features.columns:
        df_pred["descricao"] = df_features["descricao"]

    df_pred["prob_ruptura"]       = probabilidades.round(4)
    df_pred["predicao_ruptura"]   = predicoes
    df_pred["ruptura_real"]       = df_features["ruptura"].values
    df_pred["modelo_utilizado"]   = resultados_modelos[melhor]["nome"]
    df_pred["data_predicao"]      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Nível de risco
    df_pred["nivel_risco"] = pd.cut(
        df_pred["prob_ruptura"],
        bins=[-0.001, 0.25, 0.50, 0.75, 1.001],
        labels=["BAIXO", "MEDIO", "ALTO", "CRITICO"]
    )

    # Ordena pelo maior risco
    df_pred = df_pred.sort_values("prob_ruptura", ascending=False).reset_index(drop=True)

    log.info(f"  ✓ {len(df_pred)} itens com predição de risco gerada")
    log.info(f"  ✓ Itens CRITICOS : {(df_pred['nivel_risco'] == 'CRITICO').sum()}")
    log.info(f"  ✓ Itens ALTO     : {(df_pred['nivel_risco'] == 'ALTO').sum()}")

    return df_pred


# ─────────────────────────────────────────────
# Pipeline completo
# ─────────────────────────────────────────────

def executar_ml(kpis: dict = None) -> dict:
    """
    Executa o pipeline completo de ML.

    Parâmetros:
        kpis : dicionário de DataFrames de transformacao.executar_transformacao()
               Se None, carrega de data/processed/

    Retorna dicionário com modelos, métricas e predições.
    """
    _garantir_pastas()

    log.info("=" * 55)
    log.info(f"ML MRP ANALYTICS — {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    log.info("=" * 55)

    # Carrega KPIs se não foram passados
    if kpis is None:
        kpis = {}
        mapa = {
            "ruptura":   "kpi_ruptura",
            "cobertura": "kpi_cobertura",
            "acuracia":  "kpi_acuracia_pp",
            "aderencia": "kpi_aderencia_sc",
            "lead_time": "kpi_lead_time",
        }
        for chave, arquivo in mapa.items():
            caminho = os.path.join(PASTA_PROCESSED, f"{arquivo}.csv")
            if os.path.exists(caminho):
                df = pd.read_csv(caminho, sep=";", encoding="utf-8")
                for col in df.select_dtypes(include="object").columns:
                    df[col] = pd.to_numeric(df[col], errors="ignore")
                kpis[chave] = df
            else:
                kpis[chave] = None

    # 1. Features
    df_features = preparar_features(kpis)
    if df_features.empty:
        log.error("  ✗ Sem features — pipeline ML encerrado")
        return {}

    # 2. Treinamento
    resultados_modelos = treinar_modelos(df_features)
    if not resultados_modelos:
        return {}

    # 3. Gráficos
    gerar_graficos(resultados_modelos, df_features)

    # 4. Predições
    df_predicoes = gerar_predicoes(df_features, resultados_modelos)

    # 5. Salva predições e métricas
    df_predicoes.to_csv(
        os.path.join(PASTA_PROCESSED, "ml_predicoes_risco.csv"),
        index=False, encoding="utf-8", sep=";"
    )

    # Resumo de métricas para o banco
    metricas_resumo = []
    for nome_key in ["random_forest", "xgboost"]:
        res = resultados_modelos[nome_key]
        metricas_resumo.append({
            "modelo":         res["nome"],
            "acuracia":       res["acuracia"],
            "precisao":       res["precisao"],
            "recall":         res["recall"],
            "f1_score":       res["f1_score"],
            "auc":            res["auc"],
            "tp":             res["tp"],
            "fp":             res["fp"],
            "tn":             res["tn"],
            "fn":             res["fn"],
            "cv_auc_medio":   res["cv_auc_medio"],
            "cv_auc_std":     res["cv_auc_std"],
            "melhor_modelo":  nome_key == resultados_modelos["melhor_modelo"],
            "data_treino":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    pd.DataFrame(metricas_resumo).to_csv(
        os.path.join(PASTA_PROCESSED, "ml_metricas_modelos.csv"),
        index=False, encoding="utf-8", sep=";"
    )

    melhor = resultados_modelos["melhor_modelo"]
    log.info("=" * 55)
    log.info(f"MODELO CAMPEÃO : {resultados_modelos[melhor]['nome'].upper()}")
    log.info(f"AUC            : {resultados_modelos[melhor]['auc']:.4f}")
    log.info(f"F1-Score       : {resultados_modelos[melhor]['f1_score']:.4f}")
    log.info("=" * 55)

    return {
        "modelos":    resultados_modelos,
        "predicoes":  df_predicoes,
        "features":   df_features,
    }


# ─────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────
if __name__ == "__main__":
    resultado = executar_ml()

    if resultado:
        modelos   = resultado["modelos"]
        predicoes = resultado["predicoes"]
        melhor    = modelos["melhor_modelo"]

        print(f"\n✅ Pipeline ML concluído.")
        print(f"\n🏆 Modelo Campeão: {modelos[melhor]['nome']}")
        print(f"   AUC       : {modelos[melhor]['auc']:.4f}")
        print(f"   F1-Score  : {modelos[melhor]['f1_score']:.4f}")
        print(f"   Acurácia  : {modelos[melhor]['acuracia']:.4f}")
        print(f"\n⚠  Itens com maior risco de ruptura:")
        print(predicoes[["codigo_produto", "prob_ruptura", "nivel_risco"]].head(10).to_string(index=False))
        print("\n   Verifique data/processed/, data/graficos/ e logs/ml_modelo.log")