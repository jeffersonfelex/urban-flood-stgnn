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

## Confirmação em anos anteriores

> **Aberta uma vez em 28/12/2026**, com o commit `70fabe4`, sem interrupção. Resultado em
> [real_data_status.md](real_data_status.md#aviso-com-limite-ajustado). O texto abaixo é o que foi commitado antes.

**Regras de 28/12/2026, escritas depois do resultado exploratório das quatro cidades e antes de ajustar qualquer modelo nos
anos abaixo.** São dados que nenhum treino, escolha ou teste usou.

| Lugar | Treino | Teste | Medidores | Eventos no treino | Eventos no teste |
|---|---|---|---:|---:|---:|
| Odense, esgoto | 01/08/2010 a 31/12/2012 | 01/01/2013 a 10/05/2015 | 5 | 126 | 100 |
| Milão, rios | 01/07/2014 a 31/12/2016 | 01/01/2017 a 31/12/2018 | 5 | 65 | 45 |

- **Dados.** Mesmo programa de conversão, mesmas regras de eventos e de medidores, com estas datas. Em Odense o período
  termina em 10/05/2015 porque no dia seguinte um cano e um sensor foram trocados. Em Milão começa quando o quinto
  medidor já existe em quase todo o treino.
- **Modelos.** Os quatro da média (`linear`, `kernel`, `trees` e `network`), com as variantes já congeladas em
  `real_data_choice.json` para a mesma cidade, ajustados de novo no treino antigo. Nada é escolhido aqui, a não ser `q`,
  pela mesma regra e só no treino.
- **Comparação principal:** a mesma, CSI do aviso ajustado menos CSI do atual, com a média dos quatro modelos.
  - **Confirma no esgoto:** Odense "melhora".
  - **Não confirma:** qualquer outra leitura em Odense.
  - Em Milão o resultado exploratório foi "sem conclusão". Ele é relatado ao lado e não decide a confirmação.
- **Comparação secundária:** entre os pares de evento e medidor com nível alto, a parte avisada ao menos 30 min antes do
  primeiro momento alto, com a média dos quatro modelos, menos a mesma parte com a última leitura do próprio medidor. Os
  dois com limite ajustado no treino. Mesmo intervalo e mesmas leituras. Os avisos falsos dos dois são relatados ao lado:
  sem eles, a comparação não diz nada.
- **Descritivo:** o erro (RMSE em desvios-padrão do treino) da média, do `linear` e da última leitura, para mostrar se os
  modelos funcionam nesses anos.
- O programa (`measured_alert confirm`) abre os anos uma vez e deixa a marca `alert_confirmation_opened.txt`. Se parar antes
  de gravar o resultado, a falha é registrada aqui, a causa é corrigida sem mudar as regras, e só então a marca é apagada.

**O que já foi visto destes anos**, sem calcular erro: em Odense, a cobertura por ano, a distribuição geral dos valores
brutos de todos os anos e, só no treino, a relação entre chuva e nível, para conferir o relógio (o atraso é de 5 a 15 min no
verão e de 10 a 35 no inverno, sem o salto de uma hora que o horário de verão deixaria). Em Milão, a cobertura e o mínimo, a
mediana e o máximo dos arquivos. Nos dois, o número de eventos do teste, contado pela chuva.

**Limites.** São outros anos dos mesmos lugares, não outra cidade, e os medidores são quase os mesmos. As variantes dos modelos
foram escolhidas em anos posteriores. O esgoto depende de um lugar só, com cinco medidores, dos quais dois ficam em poços de
bombas, onde o nível sobe e desce com a bomba.

**Acréscimo nas quatro cidades, em 28/12/2026, depois do primeiro resultado.** A última leitura do próprio medidor só tinha
entrado com o limite atual. Para a comparação secundária ser justa, ela passa pelo mesmo ajuste também ali. É descritivo.
