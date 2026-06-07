"""
transformacao.py
----------------
Cruzamento planejado vs. realizado e cálculo dos KPIs do MRP.

Lógica central:
    SETUP  (planejado) → setup_programacao.csv + setup_lead_time.csv + setup_previsao_mrp.csv
    DIÁRIO (realizado) → diario_estoque.csv + diario_sc.csv + diario_pc.csv + diario_entradas.csv

KPIs calculados:
    1. Acurácia do Ponto de Pedido   — MRP antecipou a SC corretamente?
    2. Aderência SC → PC             — SC virou PC? Em quanto tempo?
    3. Desvio de Lead Time           — cadastrado vs. realizado
    4. Cobertura de Estoque          — dias de estoque com base no consumo real
    5. Ruptura Evitada               — target binário para ML

Saída: CSVs em data/processed/ + dicionário para banco.py e ml_modelo.py
"""

import pandas as pd
import numpy as np
import os
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/transformacao.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

PASTA = "data/processed"
os.makedirs(PASTA, exist_ok=True)
os.makedirs("logs", exist_ok=True)


# ─────────────────────────────────────────────
# Carregamento dos CSVs processados
# ─────────────────────────────────────────────

def _ler(arquivo: str, datas: list = None) -> pd.DataFrame:
    """Lê CSV de data/processed/ com tratamento seguro."""
    caminho = os.path.join(PASTA, arquivo)
    if not os.path.exists(caminho):
        log.warning(f"  ⚠ {arquivo} não encontrado — rode ingestao.py primeiro")
        return pd.DataFrame()
    df = pd.read_csv(caminho, sep=";", encoding="utf-8", low_memory=False)
    if datas:
        for col in datas:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    # Converte numéricas automaticamente
    for col in df.select_dtypes(include="object").columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _carregar_dados() -> dict:
    """Carrega todos os CSVs processados."""
    log.info("→ Carregando dados processados...")
    return {
        # Setup — planejado
        "programacao":  _ler("setup_programacao.csv"),
        "lead_time":    _ler("setup_lead_time.csv"),
        "previsao_mrp": _ler("setup_previsao_mrp.csv"),
        # Diário — realizado
        "estoque":      _ler("diario_estoque.csv"),
        "sc":           _ler("diario_sc.csv",
                             datas=["data_emissao_sc","data_entrega_sc",
                                    "data_limite_compra","data_emissao_pc"]),
        "pc":           _ler("diario_pc.csv",
                             datas=["data_emissao_pc","data_entrega_prevista"]),
        "entradas":     _ler("diario_entradas.csv",
                             datas=["data_emissao","data_digitacao"]),
    }


def _salvar(df: pd.DataFrame, nome: str):
    """Salva KPI em data/processed/."""
    if df is not None and not df.empty:
        df.to_csv(os.path.join(PASTA, f"{nome}.csv"),
                  index=False, encoding="utf-8", sep=";")
        log.info(f"  💾 {nome}.csv — {len(df)} registros")


# ─────────────────────────────────────────────
# KPI 1 — Acurácia do Ponto de Pedido
# ─────────────────────────────────────────────

def kpi_acuracia_ponto_pedido(prog: pd.DataFrame, estoque: pd.DataFrame,
                               sc: pd.DataFrame) -> pd.DataFrame:
    """
    Compara o estoque real com o estoque de segurança planejado pelo MRP.

    Planejado (prog)  : estoque_seguranca, dias_seguranca, previsao_mrp
    Realizado (estoque): quantidade_total por produto
    SC abertas (sc)   : saldo_sc por produto

    Acerto = SC foi gerada E estoque real ainda está acima do estoque_seguranca
    Erro   = estoque real caiu abaixo do estoque_seguranca sem SC aberta
    """
    log.info("→ KPI 1: Acurácia do Ponto de Pedido...")

    if prog.empty or estoque.empty:
        log.warning("  ⚠ Dados insuficientes para KPI 1")
        return pd.DataFrame()

    # Base: programação (planejado)
    df = prog[[
        "codigo_produto", "descricao", "unidade",
        "estoque_seguranca", "dias_seguranca",
        "consumo_diario", "previsao_mrp",
        "necessidade_compra", "lead_time_cadastrado",
        "cobertura_dias", "comprador"
    ]].copy()

    # Junta estoque real
    df = df.merge(
        estoque[["codigo_produto", "quantidade_total"]].rename(
            columns={"quantidade_total": "estoque_real"}),
        on="codigo_produto", how="left"
    )

    # Junta saldo de SC aberta por produto
    if not sc.empty:
        sc_agg = (sc.groupby("codigo_produto")["saldo_sc"]
                    .sum().reset_index()
                    .rename(columns={"saldo_sc": "saldo_sc_aberto"}))
        df = df.merge(sc_agg, on="codigo_produto", how="left")
    else:
        df["saldo_sc_aberto"] = 0

    df["estoque_real"]     = df["estoque_real"].fillna(0)
    df["saldo_sc_aberto"]  = df["saldo_sc_aberto"].fillna(0)
    df["estoque_seguranca"] = df["estoque_seguranca"].fillna(0)

    # ── Indicadores ──────────────────────────────────────────────

    # Variação: estoque real vs. estoque de segurança planejado
    df["variacao_vs_seguranca"] = df["estoque_real"] - df["estoque_seguranca"]
    df["variacao_pct"] = np.where(
        df["estoque_seguranca"] > 0,
        (df["variacao_vs_seguranca"] / df["estoque_seguranca"] * 100).round(2),
        0
    )

    # Variação: estoque real vs. previsão MRP
    df["variacao_vs_previsao"] = df["estoque_real"] - df["previsao_mrp"].fillna(0)

    # SC foi gerada para o item?
    df["tem_sc_aberta"] = df["saldo_sc_aberto"] > 0

    # Classificação de acurácia
    def classificar(row):
        est   = row["estoque_real"]
        seg   = row["estoque_seguranca"]
        sc_ab = row["tem_sc_aberta"]
        nec   = row["necessidade_compra"] if pd.notna(row["necessidade_compra"]) else 0

        if est <= 0:
            return "RUPTURA"          # estoque zerado
        if est < seg and not sc_ab and nec > 0:
            return "CRITICO"          # abaixo do seg, sem SC e tem necessidade
        if est < seg and sc_ab:
            return "SC_GERADA"        # abaixo do seg mas SC foi aberta — MRP agiu
        if est < seg and not sc_ab and nec == 0:
            return "ATENCAO"          # abaixo do seg mas MRP não identificou necessidade
        if est >= seg and nec > 0 and sc_ab:
            return "CORRETO"          # MRP gerou SC antes de zerar — acerto perfeito
        if est >= seg:
            return "OK"               # estoque adequado, sem necessidade
        return "INDEFINIDO"

    df["status_acuracia"] = df.apply(classificar, axis=1)

    # Score binário para o ML (ruptura iminente = 1)
    df["ruptura"] = df["status_acuracia"].isin(["RUPTURA", "CRITICO"]).astype(int)

    # Cobertura real recalculada com consumo diário real
    df["cobertura_real_dias"] = np.where(
        df["consumo_diario"] > 0,
        (df["estoque_real"] / df["consumo_diario"]).round(1),
        np.nan
    )

    # Desvio de cobertura: planejado vs. real
    df["desvio_cobertura_dias"] = (
        df["cobertura_real_dias"] - df["cobertura_dias"]
    ).round(1)

    # Resumo
    total    = len(df)
    corretos = df["status_acuracia"].isin(["CORRETO", "OK", "SC_GERADA"]).sum()
    criticos = df["status_acuracia"].isin(["CRITICO", "RUPTURA"]).sum()
    acuracia = round(corretos / total * 100, 2) if total > 0 else 0

    log.info(f"  ✓ Acurácia geral: {acuracia}% | Críticos: {criticos} | Total: {total}")
    return df


# ─────────────────────────────────────────────
# KPI 2 — Aderência SC → PC
# ─────────────────────────────────────────────

def kpi_aderencia_sc_pc(sc: pd.DataFrame, pc: pd.DataFrame) -> pd.DataFrame:
    """
    Cruza SCs abertas com PCs gerados.
    Mede: taxa de conversão, tempo de aprovação e aderência à data de necessidade.

    SC (diario_sc) : numero_sc, codigo_produto, quantidade_sc, data_emissao_sc,
                     data_entrega_sc, saldo_sc, comprado
    PC (diario_pc) : numero_sc, numero_pc, data_emissao_pc, data_entrega_prevista,
                     quantidade_pedida, quantidade_entregue, saldo_receber
    """
    log.info("→ KPI 2: Aderência SC → PC...")

    if sc.empty:
        log.warning("  ⚠ Sem dados de SC")
        return pd.DataFrame()

    df = sc[[
        "numero_sc", "codigo_produto", "descricao",
        "quantidade_sc", "saldo_sc", "data_emissao_sc",
        "data_entrega_sc", "data_limite_compra",
        "solicitante", "comprador", "mes_referencia"
    ]].copy()

    if not pc.empty:
        pc_agg = pc.groupby("numero_sc").agg(
            numero_pc             = ("numero_pc", "first"),
            data_emissao_pc       = ("data_emissao_pc", "min"),
            data_entrega_prevista = ("data_entrega_prevista", "min"),
            quantidade_pedida     = ("quantidade_pedida", "sum"),
            quantidade_entregue   = ("quantidade_entregue", "sum"),
            saldo_receber         = ("saldo_receber", "sum"),
            razao_social          = ("razao_social", "first"),
            lead_time_pc_dias     = ("lead_time_pc_dias", "mean"),
        ).reset_index()

        df = df.merge(pc_agg, on="numero_sc", how="left")
    else:
        df["numero_pc"] = np.nan

    # Indicadores
    df["convertida_em_pc"] = df["numero_pc"].notna()

    df["tempo_aprovacao_dias"] = np.where(
        df["convertida_em_pc"],
        (df["data_emissao_pc"] - df["data_emissao_sc"]).dt.days,
        np.nan
    )

    df["atrasou_entrega"] = np.where(
        df["data_entrega_prevista"].notna() & df["data_entrega_sc"].notna(),
        df["data_entrega_prevista"] > df["data_entrega_sc"],
        np.nan
    )

    df["pct_atendido"] = np.where(
        df["quantidade_sc"] > 0,
        (df["quantidade_entregue"].fillna(0) / df["quantidade_sc"] * 100).round(2),
        0
    )

    # Status da SC
    def status_sc(row):
        if not row["convertida_em_pc"]:
            return "PENDENTE"
        if row.get("saldo_receber", 0) <= 0:
            return "ENCERRADO"
        if row.get("atrasou_entrega"):
            return "EM_ATRASO"
        return "EM_ANDAMENTO"

    df["status_sc"] = df.apply(status_sc, axis=1)

    total     = len(df)
    com_pc    = df["convertida_em_pc"].sum()
    taxa      = round(com_pc / total * 100, 2) if total > 0 else 0
    t_medio   = df["tempo_aprovacao_dias"].mean()
    atrasadas = df["atrasou_entrega"].sum()

    log.info(f"  ✓ Taxa SC→PC: {taxa}% | Tempo médio aprovação: {t_medio:.1f} dias | Atrasadas: {int(atrasadas)}")
    return df


# ─────────────────────────────────────────────
# KPI 3 — Desvio de Lead Time
# ─────────────────────────────────────────────

def kpi_desvio_lead_time(lead_time_cadastro: pd.DataFrame,
                          pc: pd.DataFrame,
                          entradas: pd.DataFrame) -> pd.DataFrame:
    """
    Compara lead time cadastrado (aba Lead Time) com lead time real.

    Lead time real = data de entrada NF − data de emissão do PC.

    Alimenta o teste de hipótese em estatistica.py.
    """
    log.info("→ KPI 3: Desvio de Lead Time...")

    if lead_time_cadastro.empty:
        log.warning("  ⚠ Sem cadastro de lead time")
        return pd.DataFrame()

    df_lt = lead_time_cadastro[[
        "codigo_produto", "descricao", "lead_time_dias",
        "familia", "nome_fantasia", "codigo_fornecedor"
    ]].copy()
    df_lt = df_lt.dropna(subset=["lead_time_dias"])

    # Calcula lead time real cruzando PC com Entradas
    if not pc.empty and not entradas.empty:
        # Junta PC com entradas pelo código do produto
        pc_slim = pc[["numero_pc", "codigo_produto", "data_emissao_pc",
                       "razao_social"]].dropna(subset=["data_emissao_pc"])

        ent_slim = entradas[["codigo_produto", "data_digitacao",
                              "quantidade_recebida"]].dropna(subset=["data_digitacao"])

        real = pc_slim.merge(ent_slim, on="codigo_produto", how="inner")
        real["lead_time_real_dias"] = (
            real["data_digitacao"] - real["data_emissao_pc"]
        ).dt.days

        # Mantém só lead times positivos e razoáveis (até 180 dias)
        real = real[(real["lead_time_real_dias"] > 0) &
                    (real["lead_time_real_dias"] <= 180)]

        lt_real_agg = real.groupby("codigo_produto").agg(
            lead_time_real_medio = ("lead_time_real_dias", "mean"),
            lead_time_real_min   = ("lead_time_real_dias", "min"),
            lead_time_real_max   = ("lead_time_real_dias", "max"),
            lead_time_real_std   = ("lead_time_real_dias", "std"),
            qtd_entregas         = ("lead_time_real_dias", "count"),
        ).reset_index()

        df_lt = df_lt.merge(lt_real_agg, on="codigo_produto", how="left")
    else:
        df_lt["lead_time_real_medio"] = np.nan
        df_lt["qtd_entregas"]         = 0

    # Desvio
    df_lt["desvio_dias"] = (
        df_lt["lead_time_real_medio"] - df_lt["lead_time_dias"]
    ).round(1)

    df_lt["desvio_pct"] = np.where(
        df_lt["lead_time_dias"] > 0,
        (df_lt["desvio_dias"] / df_lt["lead_time_dias"] * 100).round(2),
        np.nan
    )

    df_lt["status_lead_time"] = df_lt["desvio_dias"].apply(
        lambda x: "ADIANTADO" if pd.notna(x) and x < -2
        else ("OK" if pd.notna(x) and -2 <= x <= 3
        else ("ATRASADO" if pd.notna(x) and x > 3
        else "SEM_DADO"))
    )

    df_lt["lead_time_real_medio"] = df_lt["lead_time_real_medio"].round(1)

    com_dado  = df_lt["desvio_dias"].notna().sum()
    desvio_m  = df_lt["desvio_dias"].mean()
    atrasados = (df_lt["status_lead_time"] == "ATRASADO").sum()

    log.info(f"  ✓ Itens com dado real: {com_dado} | Desvio médio: {desvio_m:.1f} dias | Atrasados: {atrasados}")
    return df_lt


# ─────────────────────────────────────────────
# KPI 4 — Cobertura de Estoque
# ─────────────────────────────────────────────

def kpi_cobertura_estoque(prog: pd.DataFrame, estoque: pd.DataFrame,
                           lead_time: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula cobertura real vs. planejada por produto.

    Planejado: cobertura_dias da aba Programação (calculado pelo MRP manual)
    Realizado: estoque_real / consumo_diario (dado do dia)

    Situações críticas: cobertura real < lead time (risco de ruptura)
    """
    log.info("→ KPI 4: Cobertura de Estoque...")

    if prog.empty or estoque.empty:
        log.warning("  ⚠ Dados insuficientes para KPI 4")
        return pd.DataFrame()

    df = prog[[
        "codigo_produto", "descricao", "unidade",
        "estoque_seguranca", "dias_seguranca",
        "consumo_diario", "consumo_medio_3m",
        "previsao_mrp", "programacao_mes",
        "lead_time_cadastrado", "lote_multiplo", "lote_minimo",
        "cobertura_dias",          # cobertura planejada pelo MRP
        "necessidade_compra",
        "falta_proximo_mes",
        "comprador"
    ]].copy()

    # Estoque real do dia
    df = df.merge(
        estoque[["codigo_produto", "quantidade_total"]].rename(
            columns={"quantidade_total": "estoque_real"}),
        on="codigo_produto", how="left"
    )

    # Lead time cadastrado real (da aba Lead Time — mais confiável que Programação)
    if not lead_time.empty:
        df = df.merge(
            lead_time[["codigo_produto", "lead_time_dias"]].rename(
                columns={"lead_time_dias": "lead_time_real_cadastro"}),
            on="codigo_produto", how="left"
        )
        # Usa lead time da aba Lead Time se disponível, senão usa da Programação
        df["lead_time_ref"] = df["lead_time_real_cadastro"].fillna(
            df["lead_time_cadastrado"]
        )
    else:
        df["lead_time_ref"] = df["lead_time_cadastrado"]

    df["estoque_real"] = df["estoque_real"].fillna(0)

    # Cobertura real em dias
    df["cobertura_real_dias"] = np.where(
        df["consumo_diario"].fillna(0) > 0,
        (df["estoque_real"] / df["consumo_diario"]).round(1),
        np.nan
    )

    # Desvio de cobertura: real vs. planejado pelo MRP
    df["desvio_cobertura"] = (
        df["cobertura_real_dias"] - df["cobertura_dias"]
    ).round(1)

    df["desvio_cobertura_pct"] = np.where(
        df["cobertura_dias"].fillna(0) > 0,
        (df["desvio_cobertura"] / df["cobertura_dias"] * 100).round(2),
        np.nan
    )

    # Situação do item com base no lead time de referência
    def situacao(row):
        cob  = row["cobertura_real_dias"]
        lt   = row["lead_time_ref"]
        est  = row["estoque_real"]

        if pd.isna(cob):
            return "SEM_MOVIMENTO"
        if est <= 0:
            return "RUPTURA"
        if pd.notna(lt) and cob <= lt:
            return "CRITICO"           # cobertura menor que o lead time — não dá tempo de comprar
        if pd.notna(lt) and cob <= lt * 1.3:
            return "ATENCAO"           # margem apertada
        return "OK"

    df["situacao_cobertura"] = df.apply(situacao, axis=1)

    # Necessidade calculada do dia (o que falta para cobrir o mês)
    df["necessidade_dia"] = np.where(
        df["falta_proximo_mes"].fillna(0) > 0,
        df["falta_proximo_mes"],
        0
    )

    criticos = (df["situacao_cobertura"] == "CRITICO").sum()
    atencao  = (df["situacao_cobertura"] == "ATENCAO").sum()
    rupturas = (df["situacao_cobertura"] == "RUPTURA").sum()

    log.info(f"  ✓ RUPTURA: {rupturas} | CRÍTICO: {criticos} | ATENÇÃO: {atencao}")
    return df


# ─────────────────────────────────────────────
# KPI 5 — Ruptura Evitada (target ML)
# ─────────────────────────────────────────────

def kpi_ruptura_evitada(df_cobertura: pd.DataFrame,
                         df_aderencia: pd.DataFrame) -> pd.DataFrame:
    """
    Classifica cada item quanto ao resultado da atuação do MRP.

    Target binário para ML:
        ruptura = 1 → item em situação CRITICO ou RUPTURA
        ruptura = 0 → MRP manteve o estoque adequado

    Classificações:
        RUPTURA_OCORRIDA  → estoque zerado, sem SC aberta
        RUPTURA_PARCIAL   → estoque zerado, SC aberta mas não chegou a tempo
        RUPTURA_POTENCIAL → cobertura < lead time (risco iminente)
        RUPTURA_EVITADA   → MRP gerou SC, estoque OK
        SEM_RISCO         → item sem necessidade de compra
    """
    log.info("→ KPI 5: Ruptura Evitada (target ML)...")

    if df_cobertura.empty:
        log.warning("  ⚠ Dados de cobertura ausentes")
        return pd.DataFrame()

    df = df_cobertura.copy()

    # Itens com SC aberta
    itens_com_sc = set()
    if not df_aderencia.empty and "codigo_produto" in df_aderencia.columns:
        itens_com_sc = set(
            df_aderencia[df_aderencia["convertida_em_pc"] == True]["codigo_produto"]
        )
    itens_sc_aberta = set()
    if not df_aderencia.empty:
        itens_sc_aberta = set(
            df_aderencia[df_aderencia["status_sc"] == "PENDENTE"]["codigo_produto"]
        )

    df["tem_sc_pc"]     = df["codigo_produto"].isin(itens_com_sc)
    df["tem_sc_aberta"] = df["codigo_produto"].isin(itens_sc_aberta)

    def classificar(row):
        sit     = row["situacao_cobertura"]
        sc_pc   = row["tem_sc_pc"]
        sc_ab   = row["tem_sc_aberta"]
        nec     = row.get("necessidade_compra", 0) or 0

        if sit == "RUPTURA" and not sc_pc and not sc_ab:
            return "RUPTURA_OCORRIDA"
        if sit == "RUPTURA" and (sc_pc or sc_ab):
            return "RUPTURA_PARCIAL"
        if sit == "CRITICO" and not sc_ab and not sc_pc:
            return "RUPTURA_POTENCIAL"
        if sit in ["CRITICO", "ATENCAO"] and (sc_ab or sc_pc):
            return "RUPTURA_EVITADA"
        if sit == "OK" and nec > 0 and sc_pc:
            return "RUPTURA_EVITADA"
        if sit in ["OK", "SEM_MOVIMENTO"]:
            return "SEM_RISCO"
        return "ATENCAO"

    df["classificacao_ruptura"] = df.apply(classificar, axis=1)

    # Target binário para ML
    df["ruptura"] = df["situacao_cobertura"].isin(
        ["RUPTURA", "CRITICO"]
    ).astype(int)

    contagem = df["classificacao_ruptura"].value_counts()
    total    = len(df)
    evitadas = contagem.get("RUPTURA_EVITADA", 0)
    ocorr    = contagem.get("RUPTURA_OCORRIDA", 0) + contagem.get("RUPTURA_PARCIAL", 0)
    pot      = contagem.get("RUPTURA_POTENCIAL", 0)
    efic     = round(evitadas / total * 100, 2) if total > 0 else 0

    log.info(f"  ✓ Evitadas: {evitadas} ({efic}%) | Ocorridas: {ocorr} | Potenciais: {pot}")
    return df


# ─────────────────────────────────────────────
# Score Geral do MRP
# ─────────────────────────────────────────────

def calcular_score(df_acuracia: pd.DataFrame, df_aderencia: pd.DataFrame,
                   df_lead_time: pd.DataFrame, df_ruptura: pd.DataFrame) -> dict:
    """
    Score consolidado 0–100 do MRP para o cartão principal do dashboard executivo.

    Pesos:
        Acurácia PP       30%
        Aderência SC→PC   25%
        Lead Time         25%
        Rupturas Evitadas 20%
    """
    log.info("→ Calculando Score Geral do MRP...")
    scores = {}

    if not df_acuracia.empty and "status_acuracia" in df_acuracia.columns:
        ok = df_acuracia["status_acuracia"].isin(
            ["CORRETO", "OK", "SC_GERADA"]).sum()
        scores["acuracia_pp"] = ok / len(df_acuracia) * 100

    if not df_aderencia.empty and "convertida_em_pc" in df_aderencia.columns:
        scores["aderencia_sc_pc"] = df_aderencia["convertida_em_pc"].mean() * 100

    if not df_lead_time.empty and "status_lead_time" in df_lead_time.columns:
        ok_lt = df_lead_time["status_lead_time"].isin(["OK", "ADIANTADO"]).sum()
        tot   = df_lead_time["status_lead_time"].ne("SEM_DADO").sum()
        scores["pontualidade_lt"] = (ok_lt / tot * 100) if tot > 0 else 0

    if not df_ruptura.empty and "classificacao_ruptura" in df_ruptura.columns:
        evit  = (df_ruptura["classificacao_ruptura"] == "RUPTURA_EVITADA").sum()
        scores["ruptura_evitada"] = evit / len(df_ruptura) * 100

    pesos = {"acuracia_pp": .30, "aderencia_sc_pc": .25,
             "pontualidade_lt": .25, "ruptura_evitada": .20}

    score = sum(scores.get(k, 0) * v for k, v in pesos.items())

    resultado = {
        "score_geral":         round(score, 1),
        "acuracia_pp_pct":     round(scores.get("acuracia_pp", 0), 1),
        "aderencia_sc_pc_pct": round(scores.get("aderencia_sc_pc", 0), 1),
        "pontualidade_lt_pct": round(scores.get("pontualidade_lt", 0), 1),
        "ruptura_evitada_pct": round(scores.get("ruptura_evitada", 0), 1),
        "data_calculo":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "classificacao": (
            "EXCELENTE" if score >= 85 else
            "BOM"       if score >= 70 else
            "ATENCAO"   if score >= 55 else
            "CRITICO"
        )
    }

    log.info(f"  ✓ Score MRP: {resultado['score_geral']} — {resultado['classificacao']}")
    return resultado


# ─────────────────────────────────────────────
# Pipeline completo
# ─────────────────────────────────────────────

def executar_transformacao(dados: dict = None) -> dict:
    """
    Executa todos os KPIs em sequência.

    Parâmetros:
        dados : dicionário de ingestao.carregar_todos()
                Se None, carrega de data/processed/
    """
    log.info("=" * 55)
    log.info(f"TRANSFORMAÇÃO MRP — {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    log.info("=" * 55)

    if dados is None:
        dados = _carregar_dados()

    prog      = dados.get("programacao",  pd.DataFrame())
    lead_time = dados.get("lead_time",    pd.DataFrame())
    estoque   = dados.get("estoque",      pd.DataFrame())
    sc        = dados.get("sc",           pd.DataFrame())
    pc        = dados.get("pc",           pd.DataFrame())
    entradas  = dados.get("entradas",     pd.DataFrame())

    # KPIs
    df_acuracia  = kpi_acuracia_ponto_pedido(prog, estoque, sc)
    df_aderencia = kpi_aderencia_sc_pc(sc, pc)
    df_lead      = kpi_desvio_lead_time(lead_time, pc, entradas)
    df_cobertura = kpi_cobertura_estoque(prog, estoque, lead_time)
    df_ruptura   = kpi_ruptura_evitada(df_cobertura, df_aderencia)
    score        = calcular_score(df_acuracia, df_aderencia, df_lead, df_ruptura)

    # Salva
    _salvar(df_acuracia,  "kpi_acuracia_pp")
    _salvar(df_aderencia, "kpi_aderencia_sc")
    _salvar(df_lead,      "kpi_lead_time")
    _salvar(df_cobertura, "kpi_cobertura")
    _salvar(df_ruptura,   "kpi_ruptura")
    pd.DataFrame([score]).to_csv(
        os.path.join(PASTA, "kpi_score_geral.csv"),
        index=False, encoding="utf-8", sep=";"
    )
    log.info(f"  💾 kpi_score_geral.csv salvo")

    log.info("=" * 55)
    log.info(f"SCORE FINAL: {score['score_geral']} — {score['classificacao']}")
    log.info("=" * 55)

    return {
        "acuracia":   df_acuracia,
        "aderencia":  df_aderencia,
        "lead_time":  df_lead,
        "cobertura":  df_cobertura,
        "ruptura":    df_ruptura,
        "score":      score,
        # passa também os dados brutos para o ml_modelo.py
        "programacao": prog,
        "estoque":     estoque,
        "sc":          sc,
        "pc":          pc,
    }


# ─────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────

if __name__ == "__main__":
    resultado = executar_transformacao()
    score = resultado["score"]
    print(f"\n✅ Transformação concluída.")
    print(f"   Score MRP  : {score['score_geral']} — {score['classificacao']}")
    print(f"   Acurácia PP: {score['acuracia_pp_pct']}%")
    print(f"   Aderência  : {score['aderencia_sc_pc_pct']}%")
    print(f"   Lead Time  : {score['pontualidade_lt_pct']}%")
    print(f"   Rup. Evit. : {score['ruptura_evitada_pct']}%")
    print("   Verifique data/processed/ e logs/transformacao.log")