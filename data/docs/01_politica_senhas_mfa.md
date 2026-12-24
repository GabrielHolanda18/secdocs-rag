# Política de Senhas e Autenticação Multifator (MFA)

**Documento:** SEC-POL-001 (AuroraTech, exemplo fictício)
**Versão:** 2.1
**Revisão:** Anual

## Objetivo
Estabelecer requisitos mínimos para criação, armazenamento, troca e proteção de senhas e fatores adicionais de autenticação em todos os sistemas corporativos.

## Requisitos de Senha
- O comprimento mínimo para contas de usuário padrão é de **12 caracteres**.
- Contas privilegiadas (administradores de nuvem, banco de dados e firewall) exigem no mínimo **16 caracteres**.
- Recomenda-se o uso de frases-senha longas em vez de substituições simples de letras por símbolos.
- É proibido reutilizar qualquer uma das últimas **5 senhas** anteriores.
- Senhas comprometidas ou presentes em bases públicas de vazamento devem ser bloqueadas automaticamente.

## Autenticação Multifator (MFA)
- O uso de MFA é obrigatório para acesso a e-mail corporativo, VPN, painéis de nuvem, repositórios de código e sistemas financeiros.
- Métodos aprovados: aplicativo autenticador (TOTP) ou chave física de segurança (FIDO2/WebAuthn).
- Códigos enviados por SMS não devem ser utilizados como fator principal em contas administrativas, devido ao risco de troca de chip (SIM swap).

## Bloqueio e Recuperação
- Após **5 tentativas consecutivas** de login com erro em um intervalo de 15 minutos, a conta deve ser bloqueada temporariamente por **15 minutos**.
- A redefinição de senha de contas administrativas exige verificação presencial ou chamada de vídeo com registro em chamado interno.
