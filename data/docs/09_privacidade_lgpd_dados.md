# Privacidade, LGPD e Classificação de Dados

**Documento:** SEC-POL-009 (AuroraTech, exemplo fictício)
**Versão:** 1.3
**Revisão:** Anual

## Níveis de Classificação da Informação
- **Público:** materiais aprovados para divulgação externa (site, documentação pública).
- **Interno:** procedimentos operacionais e comunicados que não devem circular fora da empresa.
- **Confidencial:** contratos, relatórios financeiros, código-fonte proprietário e dados pessoais.
- **Restrito:** credenciais, chaves criptográficas e dados pessoais sensíveis (ex.: saúde ou biometria).

## Práticas de Privacidade (LGPD)
- Colete apenas os dados pessoais estritamente necessários para a finalidade informada ao titular (**minimização**).
- Aplique criptografia em trânsito (TLS) e em repouso (AES-256) para dados confidenciais e restritos.
- Em ambientes de desenvolvimento e testes, é proibido usar bases de produção sem **anonimização ou dados sintéticos**.
- Incidentes de segurança que possam gerar risco relevante aos titulares de dados pessoais devem ser avaliados imediatamente pelo encarregado de dados (DPO) para comunicação à ANPD dentro dos prazos legais aplicáveis.
