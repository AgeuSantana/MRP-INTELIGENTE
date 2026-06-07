# CLAUDE.md — MRP Analytics | Aliança Metalúrgica S/A

## Contexto do Projeto
Sistema de avaliação de acurácia e eficiência do MRP Protheus, desenvolvido pelo analista de PCP da Aliança Metalúrgica S/A. A empresa utiliza o ERP Protheus (TOTVS) em todos os módulos exceto MRP, que está em fase de implantação e testes.

## Objetivo
Medir a acurácia e eficiência das primeiras rodadas do MRP usando dados reais exportados do Protheus, com evolução futura para conexão direta ao banco de dados.

## Stack Tecnológica
- **Linguagem:** Python 3.x
- **Ambiente:** VS Code + .venv (Windows 10)
- **Banco de dados:** PostgreSQL (já instalado e rodando)
- **Visualização:** Power BI (conectado ao PostgreSQL)
- **Fonte de dados:** CSVs exportados do Protheus (encoding CP1252)

## Módulos do Projeto (src/)
- `ingestao.py` — leitura e validação dos CSVs do Protheus
- `transformacao.py` — cruzamento de dados e cálculo de KPIs
- `estatistica.py` — teste de hipótese (lead time) + regressão linear (cobertura)
- `ml_modelo.py` — Random Forest + XGBoost + Matriz de Confusão + ROC/AUC
- `banco.py` — gravação dos KPIs e predições no PostgreSQL
- `agente.py` — agente LangGraph para diagnóstico em linguagem natural

## Fontes de Dados (data/raw/)
Todos os arquivos são CSVs exportados do Protheus com encoding CP1252:
- `estoque_mp.csv` — posição de estoque de matéria-prima (tabela SB2)
- `solicitacoes_compra.csv` — solicitações de compra geradas pelo MRP (tabela SC1)
- `pedidos_compra.csv` — pedidos de compra aprovados (tabela SC7)
- `apontamentos_pi.csv` — apontamentos de produção/consumo de MP

## KPIs Principais
1. Acurácia do Ponto de Pedido
2. Taxa de Aderência SC → PC e tempo de aprovação
3. Desvio de Lead Time (cadastrado vs. realizado)
4. Cobertura de Estoque Real vs. Planejada
5. Índice de Ruptura Evitada

## Modelos de Machine Learning
- **Target binário:** ruptura = 1 (estoque abaixo do ponto de pedido), ruptura = 0
- **Modelos:** Random Forest e XGBoost
- **Métricas:** Matriz de Confusão, Curva ROC, AUC
- **Estatística:** Teste t de hipótese, Regressão Linear Simples

## Dashboards Power BI
- **Técnico:** detalhes de KPIs, métricas de ML, itens críticos, histórico de rodadas
- **Executivo:** score geral do MRP, rupturas evitadas, impacto financeiro, chat com agente IA

## Agente IA (LangGraph)
Conectado ao PostgreSQL, lê os KPIs calculados e gera diagnósticos automáticos em português, identificando anomalias e sugerindo ações corretivas.

## Convenções de Código
- Sempre usar variáveis e comentários em português
- Docstrings em português em todas as funções
- Encoding CP1252 no carregamento dos CSVs do Protheus
- Variáveis de ambiente via .env (nunca hardcodar credenciais)

## Fase Atual
Fase 1 — dados via CSV manual. Fase 2 (futura) — conexão direta ao banco SQL Server do Protheus via pyodbc/ODBC.

## Comandos Úteis
```bash
# Ativa o ambiente virtual
.venv\Scripts\activate

# Roda o pipeline completo
python src/ingestao.py
python src/transformacao.py
python src/estatistica.py
python src/ml_modelo.py
python src/banco.py
```