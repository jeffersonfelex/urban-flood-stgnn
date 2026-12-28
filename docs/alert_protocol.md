# Protocolo: limite de aviso ajustado no treino

**Regras de 28/12/2026, escritas e commitadas antes de calcular qualquer aviso com limite ajustado.** Completam o
[estudo com dados medidos](real_data_protocol.md) e não mudam nenhum modelo, previsão ou resultado dele.

**Autorização.** Ofereci melhorar o alerta de níveis altos, avisando que nas quatro cidades o teste já foi aberto e que o
resultado ali seria só exploratório. O usuário respondeu em 28/12/2026: "Quero que você faça todos, inclusive a 4". Foi
lido como ordem para fazer. O usuário não leu este texto antes do commit.

## Por que

Nos esgotos, o modelo escolhido perde de 70% a 80% dos níveis altos, mas o ROC-AUC é de 0,85 a 0,92: ele ordena bem os
momentos e prevê valores baixos demais. Hoje o aviso sai quando a previsão passa do mesmo limite que define o nível alto.
A pergunta é se um limite de aviso próprio, tirado só do treino, melhora o aviso.

## Regras

- **Nível alto:** igual ao estudo, acima do P95 do próprio medidor nos eventos do treino. Não quer dizer água na rua.
- **Aviso atual:** previsão acima desse mesmo limite.
- **Aviso ajustado (principal):** previsão acima do percentil `q` das previsões que o próprio modelo fez para aquele medidor
  no treino. São as previsões já salvas da escolha do modelo, feitas para blocos de eventos que ele não viu. Há um só `q`
  por cidade, para todos os medidores, entre 80 e 99, de 1 em 1. Vence o de maior CSI no treino, somando todos os
  pares; no empate, o maior.
- **Aviso sensível (descritivo):** o maior `q` que acerta ao menos 80% dos níveis altos no treino; se nenhum chega, 80.
- **Modelo:** o escolhido para a versão com sensores e chuva, 30 min à frente, na célula principal. O `linear` passa pelo
  mesmo ajuste, só para comparar. A última leitura do próprio medidor entra com o limite atual, como referência.
- Nada do teste entra na escolha de `q`. O limite do teste é fixo em mm.

## O que se mede

- CSI, recall, precisão, avisos falsos e perdidos, nos mesmos pares do erro principal.
- **Comparação principal:** CSI do aviso ajustado menos CSI do atual, por cidade, com intervalo de 95% por semanas (50.000
  sorteios, semente 7, caudas alargadas pela distribuição t). **Melhora:** intervalo todo acima de zero. **Piora:** todo
  abaixo. **Sem conclusão:** inclui zero. Só há conclusão geral se as cidades concordarem.
- **Por evento (descritivo):** entre os pares de evento e medidor com nível alto, em quantos houve aviso até o primeiro
  momento alto, ou seja, emitido ao menos 30 min antes dele; e, entre os pares sem nível alto, em quantos houve aviso
  falso.

## Como ler

- **Nas quatro cidades o resultado é exploratório.** O teste já foi aberto, e a ideia nasceu de olhar para ele.
- Uma confirmação precisa de dados ainda não usados. Os candidatos são os anos anteriores de Odense e de Milão. Se servirem,
  as regras do período e do ajuste entram aqui, com data, antes de calcular; o modo de escolher `q` não muda.
- Um limite mais baixo sempre acerta mais níveis altos e também dá mais avisos falsos. O CSI pesa os dois. Um recall maior
  sozinho não é melhora.
- O resultado é registrado como sair, mesmo que seja negativo.
