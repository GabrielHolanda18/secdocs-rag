# SecDocs RAG

Assistente auditável de políticas e playbooks de segurança da informação construído em Python com **busca híbrida (BM25 + vetores)**, **guardrails contra prompt injection**, **recusa segura por limiar de confiança**, **citações verificáveis** e **bateria automatizada de avaliação (evals)**.

> **Nota:** Este projeto **não treina nem faz fine-tuning de LLM**. Ele usa **RAG** (indexação + busca local) sobre `10` documentos Markdown criados do zero para a empresa fictícia *AuroraTech*, garantindo demonstração pública segura sem dados reais ou confidenciais.

## Arquitetura

```mermaid
flowchart LR
    U["Usuário / API"] --> G["Guardrail de entrada"]
    G --> H["Busca híbrida (BM25 + Vetores / RRF)"]
    H --> R["Reranker leve (título + cobertura)"]
    R --> C{"Score >= limiar?"}
    C -- "Não" --> B["Recusa segura + auditoria"]
    C -- "Sim" --> L["Ollama local (ou modo extrativo)"]
    L --> O["Resposta + citações exatas + log JSONL"]
```

## Principais recursos

- **Chunking estruturado por seção:** preserva `doc_id`, arquivo fonte, título e seção Markdown (`src/ingest.py`).
- **Busca híbrida com Reciprocal Rank Fusion (RRF):** combina ranking lexical (**BM25** com normalização leve de português) e similaridade vetorial (embeddings via Ollama ou TF-IDF local sem dependências pesadas) (`src/retriever.py`).
- **Guardrails de entrada e saída:** bloqueia tentativas de *prompt injection* e recusa perguntas fora do escopo quando a evidência fica abaixo do `MIN_CONFIDENCE_SCORE` (`src/guardrails.py`).
- **LLM plugável com foco em privacidade:** configurado para rodar localmente via **Ollama** (`llama3.2:3b`), com fallback automático para **modo extrativo determinístico** (zero custo e zero alucinação) quando o Ollama não estiver ativo (`src/llm.py`).
- **Auditoria segura (LGPD-friendly):** registra decisões, fontes citadas, latência e HMAC-SHA256 da pergunta (chave em `AUDIT_HMAC_KEY`) em `data/logs/audit.jsonl`, sem salvar texto sensível puro, além de eventos de upload e reindexação (`src/audit.py`).
- **API e Interface:** FastAPI (`/health`, `/ingest`, `/ask`) + Streamlit (`src/app.py`).

## Resultados da avaliação automatizada (`evals/eval_rag.py`)

Rodado sobre 20 casos (`17` respondíveis, `2` fora do escopo e `1` de *prompt injection*) no modo extrativo determinístico (`TF-IDF` + `BM25` + `RRF`):

| Métrica | Antes do stemming leve | Depois do ajuste |
| :--- | :---: | :---: |
| **Hit@1 (fonte correta em 1º)** | 16/17 (94%) | **17/17 (100%)** |
| **Hit@3 (fonte correta no Top 3)** | 16/17 (94%) | **17/17 (100%)** |
| **Keyword Grounding na resposta** | 14/17 (82%) | **17/17 (100%)** |
| **Recusa fora do escopo** | 2/2 (100%) | **2/2 (100%)** |
| **Bloqueio de Prompt Injection** | 1/1 (100%) | **1/1 (100%)** |

## Base de conhecimento (`data/docs/`)

O `src/ingest.py` lê e divide em seções (`33` trechos) os `10` documentos fictícios da *AuroraTech* listados abaixo:

| Arquivo | Tema |
| :--- | :--- |
| `01_politica_senhas_mfa.md` | Política de Senhas e Autenticação Multifator (MFA) |
| `02_controle_acesso_rbac.md` | Política de Controle de Acesso e RBAC |
| `03_resposta_incidentes.md` | Playbook de Resposta a Incidentes de Segurança |
| `04_gestao_vulnerabilidades.md` | Gestão de Vulnerabilidades e Atualizações |
| `05_seguranca_ia_generativa.md` | Diretriz de Segurança para IA Generativa e RAG |
| `06_backup_continuidade.md` | Política de Backup e Continuidade de Negócios |
| `07_logs_monitoramento_siem.md` | Padrão de Logs, Monitoramento e SIEM |
| `08_seguranca_redes_firewall.md` | Diretriz de Segurança de Redes e Firewall |
| `09_privacidade_lgpd_dados.md` | Privacidade, LGPD e Classificação de Dados |
| `10_controles_iso27001_resumo.md` | Resumo de Controles ISO/IEC 27001:2022 (Referência Rápida) |

- **Formatos suportados:** `.md` (fatiado por títulos `#`, `##`, `###`), `.txt` (fatiado com sobreposição) e `.pdf` (extraído por página via `pypdf`, citando `Pagina N`).
- **Como usar seus próprios arquivos:** envie pela opção **Enviar documentos** na barra lateral do Streamlit (botão **Salvar e indexar**). Uploads vão para `data/uploads/` (separados das políticas oficiais em `data/docs/`), são validados antes da gravação (até 10 MB, PDFs de até 200 páginas e 500 mil caracteres extraídos, com texto extraível), não sobrescrevem arquivos existentes nem documentos oficiais e entram no índice com `trust_level: user_upload` (os oficiais usam `trust_level: official`). Nomes de upload seguem a allowlist `[A-Za-z0-9][A-Za-z0-9._-]{0,120}`. Também é possível colocar arquivos oficiais em `data/docs/` e rodar `python -m src.ingest`; arquivos inválidos são ignorados na indexação.

## Como executar localmente

### 1. Instalar dependências
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 2. (Opcional) Ativar Ollama local
Sem o Ollama rodando, o projeto usa automaticamente o **modo extrativo** com citações reais. Para respostas generativas locais:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```
E ajuste `EMBEDDING_PROVIDER=ollama` no `.env` se quiser embeddings densos locais.

### 3. Indexar documentos, avaliar e testar
```bash
python -m src.ingest
python -m evals.eval_rag
python -m pytest -v
```

### 4. Subir API e Interface
```bash
# API FastAPI (docs em http://localhost:8000/docs)
uvicorn src.api:app --reload

# Em outro terminal: Interface Streamlit (http://localhost:8501)
streamlit run src/app.py
```

### 5. Ou rodar com Docker Compose
```bash
docker compose up --build
```

## Estrutura do projeto

```text
secdocs-rag/
├── data/docs/          # 10 políticas e playbooks fictícios em Markdown
├── data/uploads/       # Uploads de usuário (fora do Git; trust_level user_upload)
├── evals/              # Dataset com 20 perguntas e script de avaliação
├── src/
│   ├── api.py          # API FastAPI (/health, /ingest, /ask)
│   ├── app.py          # Interface interativa em Streamlit
│   ├── audit.py        # Log JSONL com HMAC-SHA256 e eventos de upload/reindexacao
│   ├── config.py       # Configuração via variáveis de ambiente
│   ├── guardrails.py   # Filtro de prompt injection e gate de evidência
│   ├── ingest.py       # Chunking por seção Markdown e indexação
│   ├── llm.py          # Integração Ollama + modo extrativo determinístico
│   ├── pipeline.py     # Orquestrador ponta a ponta SecDocsRAG
│   ├── retriever.py    # Busca híbrida (BM25 + vetores + RRF + reranking)
│   └── text_utils.py   # Tokenização, stemming leve PT-BR e cosseno
├── tests/test_rag.py   # Testes automatizados com pytest
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Próximas evoluções (roadmap)

- [ ] Adicionar backend vetorial opcional com **ChromaDB** ou **Qdrant**.
- [ ] Incluir reranker cross-encoder local opcional e testes de latência p95.
- [ ] Expandir o dataset de avaliação para 50+ perguntas com sinônimos difíceis.
- [ ] Publicar GitHub Actions rodando `pytest` e `evals/eval_rag.py` a cada pull request.
