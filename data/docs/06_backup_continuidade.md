# Política de Backup e Continuidade de Negócios

**Documento:** SEC-POL-006 (AuroraTech, exemplo fictício)
**Versão:** 1.4
**Revisão:** Anual

## Regra 3-2-1-1-0
Todos os bancos de dados críticos e repositórios de configuração seguem a estratégia de backup resiliente:
- **3 cópias** dos dados (produção + 2 backups).
- **2 mídias ou serviços distintos** de armazenamento.
- **1 cópia fora do local principal** (região diferente na nuvem).
- **1 cópia imutável** (protegida contra exclusão ou criptografia por ransomware).
- **0 erros** nos testes periódicos de restauração.

## Objetivos de Recuperação (RPO e RTO)
- **RPO (perda máxima de dados aceitável):** até **1 hora** para sistemas críticos e **24 horas** para sistemas internos secundários.
- **RTO (tempo máximo de indisponibilidade):** até **4 horas** para serviços críticos de clientes e **1 dia útil** para ferramentas internas.

## Testes de Restauração
- Testes automatizados de restauração de bancos críticos ocorrem mensalmente em ambiente isolado.
- Um exercício completo de recuperação de desastres (DR) deve ser executado e documentado ao menos **1 vez por ano**.
