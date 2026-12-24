# Playbook de Resposta a Incidentes de Segurança

**Documento:** SEC-RUN-003 (AuroraTech, exemplo fictício)
**Versão:** 3.0
**Revisão:** Semestral

## Fases do Processo
O tratamento de incidentes segue seis etapas sequenciais:
1. Preparação
2. Identificação e triagem
3. Contenção (curto e longo prazo)
4. Erradicação
5. Recuperação e retorno controlado
6. Lições aprendidas (post-mortem sem culpados)

## Classificação de Severidade e SLAs
- **P1 (Crítico):** vazamento confirmado de dados, ransomware ativo ou indisponibilidade total de produção. Tempo máximo para início da resposta: **15 minutos**.
- **P2 (Alto):** comprometimento de conta privilegiada sem evidência de exfiltração ou falha crítica explorada externamente. Resposta em até **1 hora**.
- **P3 (Médio):** malware isolado em estação de trabalho ou tentativa persistente de força bruta bloqueada. Resposta em até **4 horas**.
- **P4 (Baixo):** eventos informativos, phishing reportado sem clique ou desvios leves de configuração. Resposta em até **1 dia útil**.

## Comunicação e Evidências
- Preserve logs originais, hashes e capturas de memória antes de formatar qualquer máquina comprometida.
- Em incidentes P1 e P2, o time de segurança atualiza o comitê de crise a cada **60 minutos**.
- O relatório final de lições aprendidas deve ser entregue em até **5 dias úteis** após o encerramento do incidente.
