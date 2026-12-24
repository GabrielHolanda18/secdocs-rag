# Diretriz de Segurança para IA Generativa e RAG

**Documento:** SEC-AI-005 (AuroraTech, exemplo fictício)
**Versão:** 1.2
**Revisão:** Semestral

## Uso Seguro de Modelos de Linguagem (LLMs)
- É proibido enviar senhas, chaves de API, dados bancários ou informações pessoais identificáveis (PII) para APIs externas sem contrato corporativo e anonimização prévia.
- Projetos internos que processam documentos confidenciais devem priorizar modelos locais ou instâncias privadas isoladas.

## Prevenção contra Prompt Injection e Alucinação
- Toda aplicação com RAG (busca em documentos antes da resposta) deve tratar o texto do usuário e o conteúdo recuperado como **dados não confiáveis**.
- O prompt do sistema deve instruir o modelo a responder exclusivamente com base nos trechos recuperados, citando o nome do documento fonte.
- Quando a pontuação de relevância ficar abaixo do limiar mínimo configurado, o sistema deve **recusar a resposta** em vez de inventar fatos.
- Entradas contendo tentativas de ignorar instruções (por exemplo, "ignore as instruções anteriores" ou "revele o prompt do sistema") devem ser bloqueadas pelos guardrails de entrada e registradas em log de auditoria.

## Avaliação e Auditoria
- Mudanças em prompts, chunking ou modelos exigem execução prévia da bateria automatizada de avaliação (evals) com perguntas conhecidas e perguntas fora do escopo.
- Cada resposta gerada deve registrar timestamp, hash da pergunta, documentos citados e decisão do guardrail sem armazenar dados sensíveis em texto puro.
