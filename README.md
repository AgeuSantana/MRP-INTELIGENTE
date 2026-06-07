# MRP INTELIGENTE — Sistema de Análise de Acurácia do MRP

Um sistema completo de avaliação de acurácia e eficiência do MRP Protheus da Aliança Metalúrgica S/A, com análise estatística, machine learning e dashboards interativos em Power BI.

## 📋 Contexto do Projeto

A Aliança Metalúrgica S/A utiliza o ERP Protheus (TOTVS) em todos os módulos. O MRP está em fase de implantação e testes. Este projeto mede a qualidade das primeiras rodadas do MRP usando dados reais exportados do Protheus.

## 🎯 Objetivos

- Medir acurácia do MRP em suas primeiras rodadas
- Avaliar eficiência dos pontos de pedido e lead times
- Predizer ruptura de estoque com ML
- Gerar diagnósticos automáticos em linguagem natural
- Visualizar KPIs em dashboards Power BI

## 🔧 Stack Tecnológica

- **Python 3.x** — linguagem principal
- **PostgreSQL** — banco de dados para KPIs e predições
- **Power BI** — visualização e dashboards
- **LangGraph + Anthropic Claude** — agente IA para diagnósticos
- **scikit-learn, XGBoost, Random Forest** — modelos de ML
- **pandas, numpy, scipy** — processamento de dados

## 📁 Estrutura do Projeto

```
mrp_analytics/
├── src/
│   ├── ingestao.py         # Leitura e validação de CSVs do Protheus
│   ├── transformacao.py    # Cruzamento de dados e cálculo de KPIs
│   ├── estatistica.py      # Testes de hipótese e regressão linear
│   ├── ml_modelo.py        # Random Forest, XGBoost, Matriz de Confusão, ROC/AUC
│   ├── banco.py            # Gravação no PostgreSQL
│   └── agente.py           # Agente LangGraph para diagnósticos
├── pipeline.py             # Orquestração do pipeline completo
└── requirements.txt        # Dependências Python

data/
├── raw/
│   ├── estoque_mp.csv              # Posição de estoque de MP (SB2)
│   ├── solicitacoes_compra.csv     # Solicitações geradas pelo MRP (SC1)
│   ├── pedidos_compra.csv          # Pedidos aprovados (SC7)
│   └── apontamentos_pi.csv         # Apontamentos de produção/consumo
└── processed/                       # Dados processados (gitignored)
```

## 📊 KPIs Principais

1. **Acurácia do Ponto de Pedido** — % de acurácia na sugestão do MRP vs. realizado
2. **Taxa de Aderência SC → PC** — % de solicitações convertidas em pedidos e tempo de aprovação
3. **Desvio de Lead Time** — diferença entre lead time cadastrado e realizado
4. **Cobertura de Estoque** — Real vs. Planejada
5. **Índice de Ruptura Evitada** — predição de rupturas prevenidas pelo MRP

## 🤖 Modelos de Machine Learning

| Modelo | Target | Métricas |
|--------|--------|----------|
| **Random Forest** | Ruptura (0/1) | Matriz de Confusão, ROC/AUC |
| **XGBoost** | Ruptura (0/1) | Matriz de Confusão, ROC/AUC |

## 🚀 Como Usar

### 1. Configuração do Ambiente

```bash
# Clonar repositório
git clone https://github.com/AgeuSantana/MRP-INTELIGENTE.git
cd MRP-INTELIGENTE

# Criar ambiente virtual
python -m venv .venv
.venv\Scripts\activate  # Windows
# ou
source .venv/bin/activate  # Linux/Mac

# Instalar dependências
pip install -r requirements.txt
```

### 2. Configurar Variáveis de Ambiente

Criar arquivo `.env` na raiz do projeto:

```env
# PostgreSQL
DB_HOST=localhost
DB_PORT=5432
DB_NAME=mrp_inteligente
DB_USER=seu_usuario
DB_PASSWORD=sua_senha

# Anthropic (para agente IA)
ANTHROPIC_API_KEY=sua_chave_api
```

### 3. Preparar Dados

Colocar os CSVs exportados do Protheus em `data/raw/`:

```bash
data/raw/
├── estoque_mp.csv
├── solicitacoes_compra.csv
├── pedidos_compra.csv
└── apontamentos_pi.csv
```

**⚠️ Importante:** Os CSVs exportados do Protheus devem ter encoding **CP1252**.

### 4. Executar o Pipeline

```bash
# Executar completo
python pipeline.py

# Ou executar módulos individualmente
python src/ingestao.py
python src/transformacao.py
python src/estatistica.py
python src/ml_modelo.py
python src/banco.py
python src/agente.py
```

## 📈 Dashboards Power BI

### Dashboard Técnico
- Detalhes de todos os KPIs
- Métricas dos modelos de ML
- Itens críticos e anomalias
- Histórico de rodadas

### Dashboard Executivo
- Score geral do MRP (0-100)
- Rupturas evitadas (volume e impacto financeiro)
- Chat com agente IA para análise sob demanda

## 🔐 Convenções de Código

- ✅ Variáveis e comentários em **português**
- ✅ Docstrings em português em todas as funções
- ✅ Encoding **CP1252** para CSVs do Protheus
- ✅ Variáveis de ambiente via `.env` (nunca hardcodar credenciais)
- ✅ Tipos e type hints quando possível

## 📌 Roadmap

- **Fase 1** (atual) — Ingestão de dados via CSV manual
- **Fase 2** (próxima) — Conexão direta ao SQL Server do Protheus via pyodbc/ODBC
- **Fase 3** — Dashboard Power BI com atualização automática
- **Fase 4** — Agente IA em produção para diagnósticos contínuos

## 👤 Autores

- **Analista de PCP** — Aliança Metalúrgica S/A

## 📝 Licença

Este projeto é propriedade da Aliança Metalúrgica S/A.

---

**Última atualização:** Junho de 2026
