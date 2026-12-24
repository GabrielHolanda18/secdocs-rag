# Política de Controle de Acesso e RBAC

**Documento:** SEC-POL-002 (AuroraTech, exemplo fictício)
**Versão:** 1.8
**Revisão:** Semestral

## Princípios Gerais
Todo acesso a sistemas, bancos de dados e repositórios segue dois princípios obrigatórios:
- **Menor privilégio:** cada usuário ou serviço recebe apenas as permissões estritamente necessárias para executar sua função.
- **Necessidade de conhecer:** informações classificadas como confidenciais ou restritas só ficam acessíveis a equipes diretamente envolvidas.

## Controle de Acesso Baseado em Papéis (RBAC)
- Permissões devem ser atribuídas a **grupos/papéis**, nunca diretamente a contas individuais.
- Contas de serviço não devem usar credenciais compartilhadas com pessoas e precisam ter dono técnico identificado.
- O acesso administrativo temporário (Just-in-Time) expira automaticamente em até **4 horas**.

## Revisão e Desligamento
- Revisões trimestrais de acesso devem ser realizadas pelos gestores de cada área para contas privilegiadas.
- Em casos de desligamento voluntário ou involuntário, a revogação de acessos deve ocorrer em até **2 horas** após a notificação do RH (ou imediatamente em desligamentos críticos).
- Contas inativas por mais de **60 dias** devem ser desabilitadas automaticamente até revalidação formal.
