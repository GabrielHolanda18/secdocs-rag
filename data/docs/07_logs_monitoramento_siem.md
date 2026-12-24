# Padrão de Logs, Monitoramento e SIEM

**Documento:** SEC-POL-007 (AuroraTech, exemplo fictício)
**Versão:** 2.0
**Revisão:** Anual

## Eventos Obrigatórios para Registro
Todo sistema corporativo deve enviar logs estruturados em JSON para a plataforma central de monitoramento (ex.: Elasticsearch/SIEM), contendo no mínimo:
- Timestamp sincronizado via NTP em formato UTC (ISO 8601).
- Identificador do serviço, ambiente e nível de severidade.
- Eventos de autenticação (sucesso, falha, bloqueio e uso de MFA).
- Alterações de privilégio, criação/remoção de usuários e acessos administrativos.
- Erros de aplicação e bloqueios de firewall ou WAF.

## O Que Nunca Registrar em Log
- Senhas em texto puro ou hashes reutilizáveis.
- Tokens de sessão, chaves privadas, chaves de API ou cabeçalhos `Authorization`.
- Dados completos de cartão de crédito ou documentos pessoais sem mascaramento.

## Retenção e Integridade
- Logs operacionais ficam disponíveis para busca quente por **90 dias**.
- Logs de segurança e auditoria devem ser arquivados por no mínimo **12 meses** em armazenamento somente leitura (append-only).
