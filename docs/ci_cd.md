# CI/CD e proteção do repositório

O fluxo segue `feature → PR → develop → PR → main → tag → release`.
O check obrigatório se chama `ci`. Ele reúne a política de promoção, os testes
em Linux e Windows e a construção do pacote Python.

```mermaid
flowchart LR
    F[Branch de trabalho] --> P[PR para develop]
    P --> C[Política, Ruff, pytest e pacote]
    C --> D[develop]
    D --> M[PR de develop para main]
    M --> C2[CI obrigatório]
    C2 --> MAIN[main]
    MAIN --> T[Tag v correspondente à versão]
    T --> V[Verificar ancestralidade, versão e CI]
    V --> R[GitHub Release com wheel, sdist e SHA256SUMS]
```

## Integração contínua

`.github/workflows/ci.yml` executa em PRs para `develop` e `main`, pushes
nessas branches, grupos de merge e chamadas do workflow de release.
É possível iniciar uma execução manual.

- Python 3.12, uv 0.11.18 e dependências resolvidas por `uv.lock`.
- Ruff cobre código, testes e hooks.
- Pytest inclui os extras de árvores e notebooks para exercitar também as figuras.
- Linux e Windows executam a mesma suíte.
- Coverage mede linhas e branches do pacote. O relatório de Linux é enviado ao
  Codecov por OIDC em um job com `id-token: write`. PRs de forks preservam o
  relatório como artefato. A cobertura aparece como informação nos PRs.
- O pacote é construído com `uv build --no-sources`. O wheel é instalado
  e a CLI é chamada fora do checkout para confirmar que o artefato funciona.
- Resultados JUnit ficam disponíveis por sete dias e distribuições por 14 dias.
- O job `ci` falha se qualquer verificação necessária falhar, for cancelada
  ou ficar sem execução.

O envio ao Codecov precisa da autorização do repositório na conta Codecov.
Uma falha de autenticação aparece no job `coverage`, incluído no check `ci`.
Consulte [as integrações de pesquisa](platforms.md) para a ativação das contas.

O CI usa fixtures sintéticas. A validação científica com os eventos públicos
continua sendo um experimento separado, com configurações e resultados próprios.
Os runners precisam baixar as dependências, e as execuções consomem a franquia
de GitHub Actions do repositório privado.

## Regras das branches

`.github/branch-rules.json` contém o ruleset para `develop` e `main`.
Aplicá-lo exige permissão administrativa e suporte do plano GitHub a rulesets
em repositórios privados. O JSON versionado descreve a configuração desejada.
O estado efetivo deve ser confirmado em Settings → Rules → Rulesets.

O ruleset foi ativado no repositório privado em 17 de novembro de 2026, com
ID `27480622`. A API confirmou `enforcement: active` e ausência de bypass.
O GitHub Education inclui GitHub Pro para estudantes verificados, que permite
rulesets em repositórios privados. A consulta do plano com a credencial Git
não retornou o nome do plano, e a ativação do ruleset confirmou a capacidade
disponível neste repositório.
[Benefícios Education](https://education.github.com/pack)

As regras exigem PR, resolução das conversas e o check `ci` do GitHub Actions,
com atualização em relação à branch de destino. Elas bloqueiam exclusão e
force push e permitem commits de merge. A lista de bypass está vazia.
O CI exige que PRs para `main` venham da `develop` deste repositório.

A configuração usa zero aprovações obrigatórias para permitir o fluxo individual.
Quando houver outro mantenedor, aumentar o número de aprovações para um.
O GitHub precisa disponibilizar proteção para repositórios privados no plano
da conta para que essas regras sejam impostas no servidor.
[Disponibilidade de rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets)

## Segurança e atualizações

As actions são fixadas por SHA completo e o checkout desativa a persistência
de credenciais. O token do CI tem somente leitura de conteúdo. Apenas o job que
publica a release recebe escrita. Os workflows utilizam runners hospedados pelo GitHub.

O Dependabot abre PRs semanais para atualizar actions e dependências uv na
`develop`. Esses PRs passam pelos mesmos checks. O fluxo mantém o cache de
dependências e instala o ambiente fora do checkout.

## Entrega de versões

`.github/workflows/release.yml` responde a tags `v*` iniciadas por número.
A tag precisa corresponder exatamente à versão de `pyproject.toml` e apontar
para um commit contido em `main`. O workflow executa novamente todo o CI e
publica as distribuições produzidas nessa execução.

Para lançar uma versão, atualizar a versão por PR seguindo o fluxo das branches.
Depois do merge em `main`, criar e enviar a tag correspondente, por exemplo
`v0.1.1`. A publicação usa o token temporário do GitHub Actions.
O arquivo `SHA256SUMS` permite conferir a integridade dos arquivos baixados.
Uma tag enviada representa a decisão de publicar a versão.

Se um check falhar, corrigir na branch do PR e aguardar a nova execução.
Se a release falhar antes da publicação, corrigir a causa e repetir a execução
da tag. Uma release já existente requer revisão antes de qualquer substituição
dos artefatos.
