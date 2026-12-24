# Gestão de Vulnerabilidades e Atualizações

**Documento:** SEC-POL-004 (AuroraTech, exemplo fictício)
**Versão:** 1.5
**Revisão:** Anual

## Descoberta Contínua
- Varreduras automatizadas de vulnerabilidades ocorrem semanalmente em ativos internos e diariamente em serviços expostos à internet.
- Dependências de software (Python, Java, Node.js) são verificadas automaticamente a cada pull request no pipeline de CI/CD.

## Prazos de Correção (SLA)
Os prazos seguem a criticidade medida pela pontuação CVSS e exposição real do ativo:
- **Crítica (CVSS 9.0 a 10.0):** correção ou mitigação em até **72 horas**.
- **Alta (CVSS 7.0 a 8.9):** correção em até **7 dias corridos**.
- **Média (CVSS 4.0 a 6.9):** correção em até **30 dias corridos**.
- **Baixa (CVSS 0.1 a 3.9):** correção em até **90 dias corridos** ou no próximo ciclo planejado.

## Exceções
Quando uma correção imediata não for tecnicamente possível, a área responsável deve aplicar controle compensatório (ex.: regra de firewall, restrição de rede ou desativação temporária do recurso) e registrar aceitação formal de risco com validade máxima de **30 dias**.
