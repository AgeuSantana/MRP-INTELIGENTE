"""
ingestao.py
-----------
Leitura e validação das abas do arquivo Excel de controle de MP
(1_MATERIA_PRIMA_*.xlsx) e CSVs exportados do Protheus.

DOIS MODOS DE OPERAÇÃO:
    modo='setup'  → carga única: Programação + Lead Time + Prev_Junho
                    Define o baseline do MRP (planejado)
    modo='diario' → carga diária: estoques + SC + PC + Entradas
                    Atualiza o saldo real da fábrica

Uso:
    from ingestao import carregar_todos
    dados = carregar_todos(arquivo='data/raw/MATERIA_PRIMA.xlsx', modo='diario')

    python src/ingestao.py --modo setup  --arquivo data/raw/MATERIA_PRIMA.xlsx
    python src/ingestao.py --modo diario --arquivo data/raw/MATERIA_PRIMA.xlsx
"""

import pandas as pd
import os
import logging
import argparse
from datetime import datetime

# ─────────────────────────────────────────────
# Configuração de log
# ─────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("data/raw", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/ingestao.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

PASTA_PROCESSED = "data/processed"

# ─────────────────────────────────────────────
# Mapeamento de colunas — nomes reais do Excel
# para nomes padronizados do projeto
# ─────────────────────────────────────────────

# Aba Programação (header na linha 2, índice 2)
COLS_PROGRAMACAO = {
    "CÓDIGO":                                                   "codigo_produto",
    "DESCRIÇÃO":                                                "descricao",
    "UN  ":                                                     "unidade",
    "Quantidade Estoque Segurança ":                            "estoque_seguranca",
    "Estoque   Segurança em Dias":                              "dias_seguranca",
    "Consumo médio Faturado             Jan/24 - Mar/24":       "consumo_medio_3m",
    "Exportação":                                               "exportacao",
    "Previsão Julho + Carteira":                                "previsao_mrp",
    "Programação do mês":                                       "programacao_mes",
    "Consumo dia":                                              "consumo_diario",
    "SALDO PI Em (KG) No Armazem  14 E 60":                    "saldo_pi_arm14_60",
    "Estoque     Processo        Pçs/Mi   -   Arm. (11,12,13,18,19,21)": "estoque_arm_processo",
    "Estoque 98 (QUALIDADE)":                                   "estoque_qualidade",
    "Estoque    Arm 05 ":                                       "estoque_arm05",
    "Estoque Atual":                                            "estoque_atual",
    "Dias em Estoque c/base na Previsão":                       "cobertura_dias",
    "Dias de Estoque de PI Bobinas":                            "cobertura_pi_bobinas",
    "Saldo de Julho maior 0":                                   "saldo_mes_atual",
    "Falta para atender Agosto Compra o que for maior que 0":   "falta_proximo_mes",
    "LEAD TIME":                                                "lead_time_cadastrado",
    "Lote Multiplo":                                            "lote_multiplo",
    "Lote Minimo":                                              "lote_minimo",
    "Limite de abertura SC":                                    "limite_abertura_sc",
    "Necessidade de Compra JULHO":                              "necessidade_compra",
    "Data de Entrega":                                          "data_entrega_prevista",
    "PEDIDOS JULHO":                                            "pedidos_mes_atual",
    "SC JULHO":                                                 "sc_mes_atual",
    "PEDIDOS AGOSTO":                                           "pedidos_proximo_mes",
    "SC AGOSTO":                                                "sc_proximo_mes",
    "PEDIDOS SETEMBRO":                                         "pedidos_mes_seguinte",
    "SC SETEMBRO":                                              "sc_mes_seguinte",
    "COMPRADOR":                                                "comprador",
}

# Abas de Estoque (todas têm mesma estrutura)
COLS_ESTOQUE = {
    "Produto":        "codigo_produto",
    "Unnamed: 0":     "codigo_produto",   # Estoque 05 usa Unnamed: 0
    "Tipo":           "tipo",
    "Grupo":          "grupo",
    "Descricao":      "descricao",
    "Unidade":        "unidade",
    "Filial":         "filial",
    "Armazem":        "armazem",
    "Qtde.1a.U.M.":   "quantidade",
    "D/I":            "di",
    "Descricao.1":    "desc_armazem",
    "Real":           "quantidade_real",
}

# Aba SC (SC_Jul, SC_Ago, SC_Set)
COLS_SC = {
    "Numero SC":            "numero_sc",
    "Item SC":              "item_sc",
    "Produto":              "codigo_produto",
    "Descricao":            "descricao",
    "Tp":                   "tipo",
    "Grupo":                "grupo",
    "QTDE":                 "quantidade_sc",
    "UM":                   "unidade",
    "C Custo":              "centro_custo",
    "Data de Emissao":      "data_emissao_sc",
    "Entrega SC":           "data_entrega_sc",
    "Solicitante":          "solicitante",
    "Dt.Limite de Compra":  "data_limite_compra",
    "Saldo SC":             "saldo_sc",
    "Estoque em dias ":     "estoque_em_dias",
    "Comprado":             "comprado",
    "Fornec. SC":           "fornecedor_sc",
    "Razao Social":         "razao_social",
    "Emissao PC":           "data_emissao_pc",
    "Fornecedor":           "fornecedor",
    "Comprador":            "comprador",
}

# Aba PC (Ped_Jul, Ped_Ago, Ped_Set)
COLS_PC = {
    "Num.PC":           "numero_pc",
    "Fornecedor":       "codigo_fornecedor",
    "Razao Social":     "razao_social",
    "Numero da SC":     "numero_sc",
    "Produto":          "codigo_produto",
    "Descricao":        "descricao",
    "Grupo":            "grupo",
    "Emissao":          "data_emissao_pc",
    "Entrega":          "data_entrega_prevista",
    "Quantidade":       "quantidade_pedida",
    "UM":               "unidade",
    "Prc Unitario":     "preco_unitario",
    "Vlr.Total":        "valor_total",
    "Qtd.Entregue":     "quantidade_entregue",
    "Quant. Receber":   "quantidade_receber",
    "Saldo Receber":    "saldo_receber",
    "Res. Elim.":       "res_eliminado",
    "Estoque em dias ": "estoque_em_dias",
    "Comprado":         "comprado",
}

# Aba Lead Time
COLS_LEAD_TIME = {
    "COD PRODUTO":          "codigo_produto",
    "DESCRIÇÃO":            "descricao",
    "FAMILIA":              "familia",
    "SUB-FAMILIA":          "sub_familia",
    "NOME FANTASIA":        "nome_fantasia",
    "CÓD FORN":             "codigo_fornecedor",
    "PRAZO DE PGTO":        "prazo_pagamento",
    "FRETE":                "frete",
    "LEADTIME (DIAS)":      "lead_time_dias",
    "LOTE EMBALAGEM":       "lote_embalagem",
    "FORNECEDORES HOMOLOGADOS": "fornecedores_homologados",
}

# Aba Prev_Junho (previsão MRP)
COLS_PREVISAO = {
    "Produto":    "codigo_produto",
    "Descricao":  "descricao",
    "Tipo":       "tipo",
    "Grupo":      "grupo",
    "CCusto":     "centro_custo",
    "Desc_CC":    "desc_centro_custo",
    "Periodo":    "periodo",
    "UM":         "unidade",
    "Quantid":    "quantidade_prevista",
    "Media 3M":   "media_3m",
}

# Aba Entradas (recebimentos reais)
COLS_ENTRADAS = {
    "Documento":    "numero_nota",
    "DT Emissao":   "data_emissao",
    "DT Digitacao": "data_digitacao",
    "Forn/Cliente": "codigo_fornecedor",
    "Razao Social": "razao_social",
    "Produto":      "codigo_produto",
    "Descricao":    "descricao",
    "Amz":          "armazem",
    "Quantidade":   "quantidade_recebida",
    "Vlr.Unitario": "preco_unitario",
    "Vlr.Mercad":   "valor_total",
}


# ─────────────────────────────────────────────
# Funções auxiliares
# ─────────────────────────────────────────────

def _abrir_excel(arquivo: str):
    """Abre o arquivo Excel e retorna o ExcelFile."""
    if not os.path.exists(arquivo):
        log.error(f"  ✗ Arquivo não encontrado: {arquivo}")
        return None
    try:
        xl = pd.ExcelFile(arquivo)
        log.info(f"  ✓ Arquivo aberto: {arquivo}")
        log.info(f"    Abas disponíveis: {xl.sheet_names}")
        return xl
    except Exception as e:
        log.error(f"  ✗ Erro ao abrir {arquivo}: {e}")
        return None


def _renomear_colunas(df: pd.DataFrame, mapa: dict) -> pd.DataFrame:
    """Renomeia apenas as colunas que existem no DataFrame."""
    mapa_existente = {k: v for k, v in mapa.items() if k in df.columns}
    return df.rename(columns=mapa_existente)


def _limpar_codigo_produto(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza o código do produto: remove espaços e converte para string."""
    if "codigo_produto" in df.columns:
        df["codigo_produto"] = (
            df["codigo_produto"]
            .astype(str)
            .str.strip()
            .str.replace(".0", "", regex=False)  # remove .0 de floats
        )
        df = df[df["codigo_produto"].notna()]
        df = df[df["codigo_produto"] != "nan"]
    return df


def _converter_datas(df: pd.DataFrame, colunas: list) -> pd.DataFrame:
    """Converte colunas de data para datetime."""
    for col in colunas:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
    return df


def _converter_numericos(df: pd.DataFrame, colunas: list) -> pd.DataFrame:
    """Converte colunas para numérico."""
    for col in colunas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _salvar(df: pd.DataFrame, nome: str):
    """Salva DataFrame em data/processed/ como CSV UTF-8."""
    if df is not None and not df.empty:
        caminho = os.path.join(PASTA_PROCESSED, f"{nome}.csv")
        df.to_csv(caminho, index=False, encoding="utf-8", sep=";")
        log.info(f"  💾 {nome}.csv salvo ({len(df)} registros)")


# ─────────────────────────────────────────────
# CARGA SETUP — Planejamento do MRP
# ─────────────────────────────────────────────

def carregar_programacao(xl) -> pd.DataFrame:
    """
    Aba 'Programação' — baseline do MRP.
    Contém: previsão, necessidade de compra, lead time, lotes,
    estoque atual consolidado e cobertura planejada.
    Header real está na linha de índice 2.
    """
    log.info("→ Carregando Programação (baseline MRP)...")
    try:
        df = pd.read_excel(xl, sheet_name="Programação", header=2)

        # Remove linha de totais/rodapé (sem código de produto)
        df = df.dropna(subset=["CÓDIGO"])
        df = df[df["CÓDIGO"] != "CÓDIGO"]  # remove linha de header duplicado

        df = _renomear_colunas(df, COLS_PROGRAMACAO)

        # Remove coluna LINHA (não tem uso analítico)
        if "LINHA" in df.columns:
            df = df.drop(columns=["LINHA"])

        # Remove colunas sem nome (Unnamed)
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

        df = _limpar_codigo_produto(df)

        numericas = [
            "estoque_seguranca", "dias_seguranca", "consumo_medio_3m",
            "exportacao", "previsao_mrp", "programacao_mes", "consumo_diario",
            "saldo_pi_arm14_60", "estoque_arm_processo", "estoque_qualidade",
            "estoque_arm05", "estoque_atual", "cobertura_dias",
            "cobertura_pi_bobinas", "saldo_mes_atual", "falta_proximo_mes",
            "lead_time_cadastrado", "lote_multiplo", "lote_minimo",
            "limite_abertura_sc", "necessidade_compra",
            "pedidos_mes_atual", "sc_mes_atual",
            "pedidos_proximo_mes", "sc_proximo_mes",
            "pedidos_mes_seguinte", "sc_mes_seguinte",
        ]
        df = _converter_numericos(df, numericas)
        df = _converter_datas(df, ["data_entrega_prevista"])

        # Marca a data de referência do setup
        df["data_setup"] = datetime.now().strftime("%Y-%m-%d")

        log.info(f"  ✓ Programação: {len(df)} itens carregados")
        return df

    except Exception as e:
        log.error(f"  ✗ Erro ao carregar Programação: {e}")
        return pd.DataFrame()


def carregar_lead_time(xl) -> pd.DataFrame:
    """
    Aba 'Lead Time' — cadastro de lead time real por produto/fornecedor.
    Usado no teste de hipótese e no cálculo de cobertura.
    """
    log.info("→ Carregando Lead Time...")
    try:
        df = pd.read_excel(xl, sheet_name="Lead Time")
        df = df.dropna(subset=["COD PRODUTO"])
        df = _renomear_colunas(df, COLS_LEAD_TIME)
        df = _limpar_codigo_produto(df)
        df = _converter_numericos(df, ["lead_time_dias", "lote_embalagem", "prazo_pagamento"])
        log.info(f"  ✓ Lead Time: {len(df)} itens carregados")
        return df
    except Exception as e:
        log.error(f"  ✗ Erro ao carregar Lead Time: {e}")
        return pd.DataFrame()


def carregar_previsao_mrp(xl) -> pd.DataFrame:
    """
    Aba 'Prev_Junho' — previsão de consumo gerada pelo MRP.
    Representa o que o MRP planejou consumir — baseline de comparação.
    """
    log.info("→ Carregando Previsão MRP (Prev_Junho)...")
    try:
        df = pd.read_excel(xl, sheet_name="Prev_Junho")
        df = df.dropna(subset=["Produto"])

        # Remove a coluna de data solta (última coluna sem nome)
        df = df.loc[:, ~df.columns.astype(str).str.startswith("20")]

        df = _renomear_colunas(df, COLS_PREVISAO)
        df = _limpar_codigo_produto(df)
        df = _converter_numericos(df, ["quantidade_prevista", "media_3m", "grupo", "centro_custo"])

        # Filtra apenas matéria-prima e insumos (PI e MP)
        if "tipo" in df.columns:
            df_mp = df[df["tipo"].isin(["MP", "PI", "EM", "MQ"])]
            log.info(f"  ✓ Previsão MRP: {len(df_mp)} itens de MP/PI/EM/MQ (de {len(df)} total)")
            return df_mp

        log.info(f"  ✓ Previsão MRP: {len(df)} itens carregados")
        return df

    except Exception as e:
        log.error(f"  ✗ Erro ao carregar Previsão MRP: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────────
# CARGA DIÁRIA — Saldo Real da Fábrica
# ─────────────────────────────────────────────

def carregar_estoques(xl) -> pd.DataFrame:
    """
    Consolida os saldos reais de TODOS os armazéns em um único DataFrame.

    Abas consolidadas:
        Estoque 01  → Armazém 01 (Expedição)
        Estoque 05  → Armazém 05 (Matéria-Prima e Embalagem)
        Estoque 98  → Armazém 98 (Qualidade)
        EST 14 e 60 → Armazéns 14 e 60 (Galvanoplastia)
        EST.11,12,13,18,19,21 → Armazéns de montagem/processo
    """
    log.info("→ Consolidando estoques de todos os armazéns...")

    abas_estoque = {
        "Estoque 01":           "01",
        "Estoque 05":           "05",
        "Estoque 98":           "98",
        "EST 14 e 60":          "14_60",
        "EST.11,12,13,18,19,21":"processo",
    }

    dfs = []
    for aba, codigo_arm in abas_estoque.items():
        if aba not in xl.sheet_names:
            log.warning(f"  ⚠ Aba '{aba}' não encontrada")
            continue
        try:
            df = pd.read_excel(xl, sheet_name=aba)

            # Estoque 05 usa 'Unnamed: 0' como código do produto
            if "Unnamed: 0" in df.columns and "Produto" not in df.columns:
                df = df.rename(columns={"Unnamed: 0": "Produto"})

            df = df.dropna(subset=["Produto"])
            df = _renomear_colunas(df, COLS_ESTOQUE)
            df = _limpar_codigo_produto(df)
            df = _converter_numericos(df, ["quantidade", "grupo", "filial", "armazem"])

            # Remove itens sem quantidade
            df = df[df["quantidade"].notna()]
            df["grupo_armazem"] = codigo_arm
            dfs.append(df)
            log.info(f"    ✓ {aba}: {len(df)} itens")
        except Exception as e:
            log.error(f"    ✗ Erro ao carregar {aba}: {e}")

    if not dfs:
        log.error("  ✗ Nenhum estoque carregado")
        return pd.DataFrame()

    df_total = pd.concat(dfs, ignore_index=True)

    # Adiciona data de referência da carga
    df_total["data_saldo"] = datetime.now().strftime("%Y-%m-%d")

    # Consolida saldo total por produto (soma todos os armazéns)
    df_consolidado = (
        df_total
        .groupby("codigo_produto")
        .agg(
            descricao       = ("descricao", "first"),
            tipo            = ("tipo", "first"),
            grupo           = ("grupo", "first"),
            unidade         = ("unidade", "first"),
            quantidade_total= ("quantidade", "sum"),
            data_saldo      = ("data_saldo", "first"),
        )
        .reset_index()
    )

    log.info(f"  ✓ Total consolidado: {len(df_consolidado)} itens únicos | "
             f"{df_total['grupo_armazem'].nunique()} grupos de armazém")

    # Salva também o detalhado por armazém
    _salvar(df_total, "estoque_por_armazem")

    return df_consolidado


def _carregar_sc_aba(xl, nome_aba: str, mes_ref: str) -> pd.DataFrame:
    """Carrega uma aba de SC (SC_Jul, SC_Ago, SC_Set)."""
    if nome_aba not in xl.sheet_names:
        log.warning(f"  ⚠ Aba '{nome_aba}' não encontrada")
        return pd.DataFrame()
    try:
        df = pd.read_excel(xl, sheet_name=nome_aba)
        df = df.dropna(subset=["Numero SC"])
        df = _renomear_colunas(df, COLS_SC)

        # Remove colunas duplicadas (SC_Ago tem colunas .1)
        df = df.loc[:, ~df.columns.str.endswith(".1")]

        df = _limpar_codigo_produto(df)
        df = _converter_numericos(df, ["numero_sc", "quantidade_sc", "saldo_sc",
                                       "estoque_em_dias", "fornecedor_sc"])
        df = _converter_datas(df, ["data_emissao_sc", "data_entrega_sc",
                                   "data_limite_compra", "data_emissao_pc"])
        df["mes_referencia"] = mes_ref
        df["data_carga"] = datetime.now().strftime("%Y-%m-%d")
        log.info(f"    ✓ {nome_aba}: {len(df)} SCs carregadas")
        return df
    except Exception as e:
        log.error(f"    ✗ Erro ao carregar {nome_aba}: {e}")
        return pd.DataFrame()


def _carregar_pc_aba(xl, nome_aba: str, mes_ref: str) -> pd.DataFrame:
    """Carrega uma aba de PC (Ped_Jul, Ped_Ago, Ped_Set)."""
    if nome_aba not in xl.sheet_names:
        log.warning(f"  ⚠ Aba '{nome_aba}' não encontrada")
        return pd.DataFrame()
    try:
        df = pd.read_excel(xl, sheet_name=nome_aba)
        df = df.dropna(subset=["Num.PC"])
        df = _renomear_colunas(df, COLS_PC)
        df = _limpar_codigo_produto(df)
        df = _converter_numericos(df, ["numero_pc", "numero_sc", "quantidade_pedida",
                                       "quantidade_entregue", "quantidade_receber",
                                       "saldo_receber", "preco_unitario", "valor_total",
                                       "estoque_em_dias", "codigo_fornecedor"])
        df = _converter_datas(df, ["data_emissao_pc", "data_entrega_prevista"])
        df["mes_referencia"] = mes_ref
        df["data_carga"] = datetime.now().strftime("%Y-%m-%d")
        log.info(f"    ✓ {nome_aba}: {len(df)} PCs carregados")
        return df
    except Exception as e:
        log.error(f"    ✗ Erro ao carregar {nome_aba}: {e}")
        return pd.DataFrame()


def carregar_solicitacoes_compra(xl) -> pd.DataFrame:
    """
    Consolida SC_Jul, SC_Ago e SC_Set em um único DataFrame.
    Representa todas as Solicitações de Compra abertas.
    """
    log.info("→ Carregando Solicitações de Compra...")
    dfs = [
        _carregar_sc_aba(xl, "SC_Jul", "julho"),
        _carregar_sc_aba(xl, "SC_Ago", "agosto"),
        _carregar_sc_aba(xl, "SC_Set", "setembro"),
    ]
    dfs = [d for d in dfs if not d.empty]
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    log.info(f"  ✓ SCs consolidadas: {len(df)} registros")
    return df


def carregar_pedidos_compra(xl) -> pd.DataFrame:
    """
    Consolida Ped_Jul, Ped_Ago e Ped_Set em um único DataFrame.
    Representa todos os Pedidos de Compra em aberto.
    """
    log.info("→ Carregando Pedidos de Compra...")
    dfs = [
        _carregar_pc_aba(xl, "Ped_Jul", "julho"),
        _carregar_pc_aba(xl, "Ped_Ago", "agosto"),
        _carregar_pc_aba(xl, "Ped_Set", "setembro"),
    ]
    dfs = [d for d in dfs if not d.empty]
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)

    # Calcula lead time real: dias entre emissão do PC e entrega prevista
    if "data_emissao_pc" in df.columns and "data_entrega_prevista" in df.columns:
        df["lead_time_pc_dias"] = (
            df["data_entrega_prevista"] - df["data_emissao_pc"]
        ).dt.days

    log.info(f"  ✓ PCs consolidados: {len(df)} registros")
    return df


def carregar_entradas(xl) -> pd.DataFrame:
    """
    Aba 'Entradas' — recebimentos reais de materiais.
    Usada para calcular o lead time real (data emissão NF vs. data recebimento).
    """
    log.info("→ Carregando Entradas (recebimentos)...")
    try:
        df = pd.read_excel(xl, sheet_name="Entradas")
        df = df.dropna(subset=["Produto"])
        df = _renomear_colunas(df, COLS_ENTRADAS)
        df = _limpar_codigo_produto(df)
        df = _converter_numericos(df, ["quantidade_recebida", "preco_unitario",
                                       "valor_total", "codigo_fornecedor"])
        df = _converter_datas(df, ["data_emissao", "data_digitacao"])
        df["data_carga"] = datetime.now().strftime("%Y-%m-%d")
        log.info(f"  ✓ Entradas: {len(df)} recebimentos carregados")
        return df
    except Exception as e:
        log.error(f"  ✗ Erro ao carregar Entradas: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────────
# Funções principais
# ─────────────────────────────────────────────

def carregar_setup(arquivo: str) -> dict:
    """
    CARGA ÚNICA — Setup do MRP.
    Carrega o baseline de planejamento: Programação + Lead Time + Previsão MRP.
    Execute uma vez ao iniciar o acompanhamento da rodada do MRP.
    """
    log.info("=" * 55)
    log.info(f"INGESTÃO SETUP MRP — {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    log.info("=" * 55)

    xl = _abrir_excel(arquivo)
    if xl is None:
        return {}

    dados = {
        "programacao": carregar_programacao(xl),
        "lead_time":   carregar_lead_time(xl),
        "previsao_mrp": carregar_previsao_mrp(xl),
    }

    # Salva
    _salvar(dados["programacao"],  "setup_programacao")
    _salvar(dados["lead_time"],    "setup_lead_time")
    _salvar(dados["previsao_mrp"], "setup_previsao_mrp")

    log.info("-" * 55)
    for nome, df in dados.items():
        status = f"{len(df)} registros" if not df.empty else "VAZIO"
        log.info(f"  {'✓' if not df.empty else '✗'} {nome:<20} {status}")
    log.info("=" * 55)

    return dados


def carregar_diario(arquivo: str) -> dict:
    """
    CARGA DIÁRIA — Saldo real da fábrica.
    Carrega estoques + SCs + PCs + Entradas.
    Execute diariamente para atualizar o comparativo planejado vs. realizado.
    """
    log.info("=" * 55)
    log.info(f"INGESTÃO DIÁRIA — {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    log.info("=" * 55)

    xl = _abrir_excel(arquivo)
    if xl is None:
        return {}

    dados = {
        "estoque_consolidado": carregar_estoques(xl),
        "solicitacoes_compra": carregar_solicitacoes_compra(xl),
        "pedidos_compra":      carregar_pedidos_compra(xl),
        "entradas":            carregar_entradas(xl),
    }

    # Salva
    _salvar(dados["estoque_consolidado"], "diario_estoque")
    _salvar(dados["solicitacoes_compra"], "diario_sc")
    _salvar(dados["pedidos_compra"],      "diario_pc")
    _salvar(dados["entradas"],            "diario_entradas")

    log.info("-" * 55)
    for nome, df in dados.items():
        status = f"{len(df)} registros" if not df.empty else "VAZIO"
        log.info(f"  {'✓' if not df.empty else '✗'} {nome:<25} {status}")
    log.info("=" * 55)

    return dados


def carregar_todos(arquivo: str, modo: str = "diario") -> dict:
    """
    Ponto de entrada principal do pipeline.

    Parâmetros:
        arquivo : caminho do arquivo Excel (ex: 'data/raw/MATERIA_PRIMA.xlsx')
        modo    : 'setup' para carga inicial | 'diario' para carga diária
    """
    if modo == "setup":
        return carregar_setup(arquivo)
    elif modo == "diario":
        return carregar_diario(arquivo)
    else:
        log.error(f"Modo inválido: '{modo}'. Use 'setup' ou 'diario'.")
        return {}


# ─────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingestão MRP Analytics")
    parser.add_argument(
        "--modo", type=str, default="diario",
        choices=["setup", "diario"],
        help="setup = carga inicial do MRP | diario = saldo real diário"
    )
    parser.add_argument(
        "--arquivo", type=str,
        default="data/raw/MATERIA_PRIMA.xlsx",
        help="Caminho do arquivo Excel exportado"
    )
    args = parser.parse_args()

    dados = carregar_todos(arquivo=args.arquivo, modo=args.modo)

    print(f"\n✅ Ingestão '{args.modo}' concluída.")
    for nome, df in dados.items():
        if isinstance(df, pd.DataFrame):
            print(f"   {nome:<25} {len(df)} registros")
    print("   Verifique data/processed/ e logs/ingestao.log")