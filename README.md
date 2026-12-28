# SecDocs RAG

[![CI](https://github.com/GabrielHolanda18/secdocs-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/GabrielHolanda18/secdocs-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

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

## Segurança e endurecimento (Hardening)

As principais defesas aplicadas ao pipeline de ingestão, busca, resposta, auditoria e execução:

- **Isolamento de uploads (`trust_level`):** arquivos enviados no Streamlit vão para `data/uploads/` (`trust_level: user_upload`), separados das políticas oficiais em `data/docs/` (`trust_level: official`), sem sobrescrever arquivos existentes e ignorando *symlinks*.
- **Validação em memória antes de gravar:** limite de `10 MB` por arquivo, PDFs de até `200` páginas e `500 mil` caracteres extraídos, checagem de assinatura/texto extraível e allowlist de nomes (`[A-Za-z0-9][A-Za-z0-9._-]{0,120}`).
- **Guardrails contra *prompt injection*:** remoção de caracteres Unicode invisíveis (categoria `Cf`), padrões ampliados de bloqueio na entrada, inspeção dos trechos recuperados e pisos absolutos de evidência (`MIN_BM25_SCORE` e `MIN_VECTOR_SCORE`).
- **Renderização segura:** respostas no Streamlit são exibidas com `st.text`, evitando interpretação de links ou imagens Markdown externos.
- **Auditoria com HMAC-SHA256:** perguntas são registradas apenas como HMAC-SHA256 (`AUDIT_HMAC_KEY`), acompanhadas de eventos de upload e reindexação em `data/logs/audit.jsonl`.
- **API e container mais restritos:** `POST /ingest` não expõe o caminho absoluto do índice (`index_path`), o `docker-compose.yml` publica portas apenas em `127.0.0.1` e o `Dockerfile` executa como usuário não-root.

> **Escopo de uso:** este projeto é voltado para uso local e demonstração de portfólio. A API FastAPI e o Streamlit não incluem autenticação nem *rate limiting* por padrão; evite expor as portas diretamente na internet sem um proxy com controle de acesso.

## Resultados da avaliação automatizada (`evals/eval_rag.py`)

Executado sobre `56` casos (`45` respondíveis, `6` fora do escopo e `5` de *prompt injection*) no modo extrativo determinístico (`LLM_PROVIDER=extractive`, `TF-IDF` + `BM25` + `RRF`, padrão da CI):

| Métrica | `TF-IDF` + `BM25` + `RRF` (CI) |
| :--- | :---: |
| **Hit@1 (fonte correta em 1º)** | **45/45 (100%)** |
| **Hit@3 (fonte correta no Top 3)** | **45/45 (100%)** |
| **Keyword Grounding na resposta** | **45/45 (100%)** |
| **Recusa fora do escopo** | **6/6 (100%)** |
| **Bloqueio de Prompt Injection** | **5/5 (100%)** |
| **Latência p95 (5% piores casos)** | **~2,7 ms** *(reportada em `evals/eval_rag.py`)* |

Comparativo com **Ollama (`nomic-embed-text`)**: no registro do commit `e590742` (não reexecutado nesta verificação porque o serviço local do Ollama não estava ativo), o modo denso obteve **45/45** nos casos respondíveis e **5/6** na recusa fora do escopo — o caso `q49` (*"Qual e a politica de reembolso de passagens aereas e hospedagem?"*) não foi recusado e ficou documentado para a etapa de reranker. As métricas discriminadas de `Hit@1`/`Hit@3`/`Keyword Grounding` e bloqueio de *prompt injection* para Ollama não constam separadas nesse commit.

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
A suíte atual conta com **69 testes automatizados** (`pytest`, distribuídos em `tests/test_rag.py`, `tests/test_reranker.py` e `tests/test_vector_store.py`) e **56 casos de avaliação** (`evals/eval_rag.py`, isolados automaticamente de uploads locais e dos backends do `.env`).

### 3.1 (Opcional) Ativar ChromaDB e Reranker cross-encoder
Os dois recursos vêm desligados por padrão (`VECTOR_BACKEND=local` e `RERANKER_BACKEND=none`) para manter o projeto leve e o CI rápido. Para testar localmente:

- **ChromaDB (persistência vetorial local em `data/chroma/`):**
```bash
pip install chromadb
# No .env (ou na sessão atual do terminal):
# VECTOR_BACKEND=chroma
python -m src.ingest
```
- **Reranker cross-encoder (reordena candidatos lendo pergunta + trecho juntos; baixa o modelo na 1ª execução):**
```bash
pip install sentence-transformers
# No .env (ou na sessão atual do terminal):
# RERANKER_BACKEND=cross_encoder
# RERANKER_MIN_SCORE=0.0
```

### Principais variáveis de ambiente (`.env`)

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `ollama` | `ollama` (generativo local) ou `extractive` (determinístico, sem LLM). |
| `EMBEDDING_PROVIDER` | `tfidf` | `tfidf` (local leve) ou `ollama` (embeddings via `nomic-embed-text`). |
| `VECTOR_BACKEND` | `local` | `local` (índice JSON em memória) ou `chroma` (persistência vetorial opcional via `chromadb`). |
| `CHROMA_PERSIST_DIR` | `data/chroma` | Pasta local de persistência quando `VECTOR_BACKEND=chroma` (fora do Git e do Docker). |
| `CHROMA_COLLECTION` | `secdocs_chunks` | Nome da coleção usada no ChromaDB. |
| `MIN_CONFIDENCE_SCORE` | `0.20` | Limiar mínimo combinado para aceitar responder. |
| `MIN_BM25_SCORE` | `4.0` | Piso absoluto mínimo no ranking lexical BM25. |
| `MIN_VECTOR_SCORE` | `0.18` | Piso absoluto mínimo na similaridade vetorial (após desconto do baseline em embeddings densos). |
| `DENSE_COSINE_BASELINE` | `0.58` | Piso de cosseno denso (Ollama) subtraído antes de aplicar `MIN_VECTOR_SCORE`; recalibre se trocar o modelo de embeddings. |
| `RERANKER_BACKEND` | `none` | `none` (padrão rápido, sem downloads) ou `cross_encoder` (reranker local opcional via `sentence-transformers`). |
| `RERANKER_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Modelo Hugging Face usado quando `RERANKER_BACKEND=cross_encoder`. |
| `RERANKER_MIN_SCORE` | *(vazia)* | Limiar mínimo opcional do score do reranker para descartar candidatos de baixa relevância. |
| `MAX_QUESTION_CHARS` | `500` | Limite máximo de caracteres por pergunta. |
| `AUDIT_HMAC_KEY` | *(vazia em dev)* | Segredo para assinar hashes HMAC-SHA256 no `audit.jsonl` (se vazia, usa chave aleatória por processo). |

Para gerar uma `AUDIT_HMAC_KEY` local:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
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
├── evals/              # Dataset com 56 casos e script de avaliação
├── src/
│   ├── api.py          # API FastAPI (/health, /ingest, /ask)
│   ├── app.py          # Interface interativa em Streamlit
│   ├── audit.py        # Log JSONL com HMAC-SHA256 e eventos de upload/reindexacao
│   ├── config.py       # Configuração via variáveis de ambiente
│   ├── guardrails.py   # Filtro de prompt injection e gate de evidência
│   ├── ingest.py       # Ingestão de .md, .txt e .pdf, validação e indexação atômica
│   ├── llm.py          # Integração Ollama + modo extrativo determinístico
│   ├── pipeline.py     # Orquestrador ponta a ponta SecDocsRAG
│   ├── retriever.py    # Busca híbrida (BM25 + vetores + RRF + reranker opcional)
│   ├── text_utils.py   # Tokenização, stemming leve PT-BR e cosseno
│   └── vector_store.py # Adaptador opcional para ChromaDB com lazy import
├── tests/
│   ├── test_rag.py          # Testes principais (ingestão, guardrails, busca, API, auditoria)
│   ├── test_reranker.py     # Testes do reranker cross-encoder, p95 e isolamento de evals
│   └── test_vector_store.py # Testes do adaptador ChromaDB e fallback local
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Evolução do projeto

Principais marcos entregues via Pull Requests com CI obrigatório (`test-and-eval`) na `main`:

1. **Base RAG auditável e CI:** busca híbrida (BM25 + vetores + RRF), guardrails contra *prompt injection*, auditoria HMAC-SHA256, FastAPI + Streamlit e GitHub Actions travando merge com teste falhando.
2. **Uploads e Hardening de segurança (PRs #2–#3):** suporte a `.md`, `.txt` e `.pdf` com isolamento `trust_level` (`official` vs. `user_upload`), validação em memória, bloqueio de Unicode invisível e renderização segura (`st.text`).
3. **Performance e UX (PR #4):** otimização dos embeddings locais no Ollama em lote (`/api/embed`, cliente HTTP persistente e `127.0.0.1`), reduzindo a reindexação de `~8 min` para `4,6 s`, calibração de `DENSE_COSINE_BASELINE=0.58` e polimento visual no Streamlit.
4. **Avaliação expandida (PRs #5 e #8):** dataset ampliado de `20` para `56` casos (`45` respondíveis com sinônimos PT-BR, `6` fora do escopo e `5` de *prompt injection*).
5. **Reranker + Latência p95 e ChromaDB (PRs #6 e #7):** adição do reranker cross-encoder opcional (`trust_remote_code=False`), medição de latência `p50`/`p95`/`max` nos evals e adaptador vetorial opcional com ChromaDB (telemetria desativada e preservação de `trust_level`).
6. **Isolamento de evals e configuração em runtime (PR #9):** `evals/eval_rag.py` isolado de uploads locais e dos backends do `.env`, e `Settings` lendo variáveis de ambiente em tempo de execução (`69 passed`).

## Roadmap concluído

| Entrega | Status | Referência |
| :--- | :---: | :---: |
| Backend vetorial opcional com **ChromaDB** (`VECTOR_BACKEND=chroma`) | ✅ Concluído | [PR #7](https://github.com/GabrielHolanda18/secdocs-rag/pull/7) |
| Reranker **cross-encoder** local opcional + métricas de latência **p95** | ✅ Concluído | [PR #6](https://github.com/GabrielHolanda18/secdocs-rag/pull/6) |
| Dataset de avaliação expandido para **56 casos** com sinônimos PT-BR | ✅ Concluído | [PR #5](https://github.com/GabrielHolanda18/secdocs-rag/pull/5) · [PR #8](https://github.com/GabrielHolanda18/secdocs-rag/pull/8) |
| GitHub Actions (`pytest` + `evals/eval_rag.py`) obrigatório a cada PR | ✅ Concluído | [`ci.yml`](.github/workflows/ci.yml) |

## Licença

Distribuído sob a licença **MIT**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
