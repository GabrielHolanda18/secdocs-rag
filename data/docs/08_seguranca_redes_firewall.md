# Diretriz de Segurança de Redes e Firewall

**Documento:** SEC-POL-008 (AuroraTech, exemplo fictício)
**Versão:** 1.6
**Revisão:** Anual

## Segmentação de Rede
- A rede corporativa deve ser dividida em zonas isoladas: **DMZ** (serviços públicos), **Aplicação**, **Dados** (bancos internos), **Gerência** e **Rede de Convidados**.
- Servidores de banco de dados nunca podem ser expostos diretamente à internet.
- Acesso administrativo remoto exige VPN corporativa com MFA e passa por host bastião ou túnel privado.

## Regras de Firewall
- A política padrão de todo firewall é **negar tudo (default deny)** e liberar apenas portas, protocolos e origens explicitamente documentados.
- Regras amplas (origem e destino `0.0.0.0/0` em portas administrativas como SSH 22 ou RDP 3389) são proibidas.
- Todas as regras de firewall devem ter justificativa de negócio, dono responsável e data de revisão semestral.

## Proteção de Borda e Tráfego
- Todo tráfego externo deve usar criptografia **TLS 1.2 ou superior** (preferencialmente TLS 1.3).
- Aplicações web públicas devem ficar atrás de WAF (Web Application Firewall) com proteção contra DDoS e rate limiting.
