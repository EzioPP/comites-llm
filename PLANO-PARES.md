# Testes de pares com três famílias

Plano experimental de 21/12/2026. Ainda requer implementação e validação na GPU. O objetivo imediato é medir incorporação e resistência por receptor (RQ1) e verificar se a combinação emissor–receptor importa (RQ2). Os pares fornecerão variáveis para RQ3 e RQ4. Com três famílias existe um único trio heterogêneo, insuficiente para testar previsão entre trios. A comparação entre protocolos (RQ5) fica para outra etapa.

## Diagnóstico antes da coleta

Resultados individuais com temperatura zero e teto de 2.048 tokens. Cada célula indica acertos / inválidas. A última coluna conta itens com **ambos os votos válidos**, primeiro Qwen certo e Gemma errado, depois Gemma certo e Qwen errado.

| Benchmark | N | Qwen4 | Gemma | Llama | Q → G / G → Q |
|---|---:|---:|---:|---:|---:|
| GPQA Diamond | 198 | 151 / 6 | 101 / 27 | 33 / 64 | 44 / 11 |
| MATH 5 racional | 250 | 209 / 27 | 179 / 48 | 54 / 98 | 13 / 3 |
| MMLU-Pro | 250 | 203 / 1 | 165 / 12 | 96 / 58 | 44 / 11 |
| GSM-Symbolic | 250 | 237 / 1 | 221 / 3 | 189 / 11 | 17 / 3 |

Começar o diagnóstico pelo GPQA e MATH. Na votação do trio com abstenção dos inválidos e desempate por Qwen4, Gemma e Llama nessa ordem, o GPQA ganhou 1 item e perdeu 17 frente ao Qwen4. Nenhum ganho corrigiu voto válido. Em MATH, os 6 ganhos vieram de respostas inválidas do Qwen4 e houve 1 perda. Logo, medir em separado o efeito da revisão, a substituição de abstenções e a mudança de opinião. Essas contagens históricas orientam o desenho e não entram nas novas rodadas.

## 1. Congelar a amostra

1. Usar os quatro `sample.json` em `runs/mmlu-pro-test-250-t2048` e `runs/individual-{gpqa,math5-rational,gsm}-t2048`. Conferir hashes, grupos e duplicatas de enunciado entre conjuntos. Resolver sobreposição antes de sortear. Gravar IDs, grupos, partição, versão de prompt, extrator, seeds e revisões dos pesos no manifesto. Não escolher itens pela resposta ou pelo desacordo observado.
2. Fixar semente 42, ordenar grupos por ID, embaralhar por estrato e alocar proporcionalmente por área com maiores restos, desempate alfabético. Sortear primeiro piloto e depois caracterização dentre os restantes. Em GSM estratificar pelo número de variantes. Os 100 grupos são 50 com duas variantes e 50 com três. Reservar para piloto 2 grupos de cada tamanho, para caracterização 15 de cada tamanho e para avaliação 33 de cada tamanho. Nunca separar variantes do mesmo `original_id`.
3. Congelar arquivos separados. Executar somente piloto e caracterização nesta fase. Gabaritos ficam exclusivos do avaliador. Inspecionar exemplos do piloto para ajustes, congelar o protocolo antes de abrir resultados da caracterização. As 948 questões já tiveram resultados individuais examinados, inclusive para ajuste de limite. A reserva protege a avaliação posterior dos debates, mas uma confirmação cega exige novos dados.

| Partição | GPQA | MATH | MMLU-Pro | GSM | Itens / grupos |
|---|---:|---:|---:|---:|---:|
| Piloto diagnóstico | 10 | 10 | 10 | 10 | 40 / 34 |
| Caracterização de pares | 75 | 75 | 75 | 75 | 300 / 255 |
| Reserva para trios | 113 | 165 | 165 | 165 | 608 / 509 |

## 2. Executar cada item

- Gerar R0 com duas réplicas independentes por família, Q0/Q1, G0/G1 e L0/L1. Mesmo modelo e quantização em cada dupla homogênea, sessões limpas, temperatura 0,7, saídas limitadas a 2.048 tokens. Gerar seeds distintas por benchmark, item, família, réplica e rodada com hash estável. Checar colisões. Não duplicar textos das coletas determinísticas. Permitir coincidências naturais nas respostas.
- Formar Q0–Q1, G0–G1, L0–L1 e Q0–G1, G0–L1, L0–Q1. Inverter globalmente 0 e 1 em metade dos grupos sorteados de cada benchmark (arredondar para baixo). Assim cada réplica participa de uma dupla de cada tipo. Reusar a mesma R0 e a mesma seed de revisão do receptor nos braços comparados. Registrar as dependências.
- Bifurcar R0 em revisão individual, revisão com parceiro da mesma família e revisão com parceiro de família diferente. Rodar R1 a R3 simultaneamente nos dois sentidos, cada agente lendo somente a rodada anterior do seu braço. No controle individual, mostrar apenas a própria resposta anterior. Mesmas instruções, número de chamadas e formato. Parceiros anônimos. Pedir justificativa breve e linha final `FINAL: X` ou valor racional sem separador de milhar. Preservar o voto extraído e identificar abstenções. Não mostrar correção nem identidade. R1 já mede exposição dirigida, sem segunda chamada de influência.
- Antes de cada lote, tokenizar o prompt com o template do receptor. GPQA alcançou 2.812 tokens sem histórico. Testar 8.192 tokens por slot e reduzir concorrência a um se necessário. Limitar uniformemente cada justificativa ao início e fim somando até 512 tokens do receptor, preservando o voto em campo separado. Nunca cortar questão ou opções. Se entrada mais 2.048 exceder o contexto, interromper e revisar a configuração de todos os braços. Registrar cortes e erros.

## 3. Avaliar sem juiz adicional

- Em R0–R3, registrar por modelo acerto sobre todos os itens, cobertura, acerto condicional, truncamentos e transições entre correto, errado válido e inválido. Falha de transporte deve ser retomada. Resposta inválida conta como falha na acurácia e como abstenção na votação.
- Agregar cada dupla com a mesma regra sobre R0, as duas revisões individuais e as duas revisões em par. Se os dois concordam, usar esse voto. Se apenas um é válido, usá-lo. Se nenhum é válido, abster. Em desacordo válido, escolher o membro prioritário definido antes do teste por sorteio balanceado por par e grupo, constante nos braços e rodadas. Relatar também média exata dos dois desempates possíveis e taxa de consenso correto sobre todos os itens.
- Controle de substituição em R0 para cada direção A → B mantém B se válido e usa A apenas se B se abstém. Contrastar B após debate com esse controle e com B após revisão solo. Contar separadamente errado válido → correto, correto → errado válido, inválido → válido correto ou errado e válido → inválido. Comparar heterogêneo e homogêneo pela mesma réplica receptora. Para o ganho sobre o melhor membro, fixar o membro de referência pela acurácia R0 fora do grupo em avaliação e reportar também ambos os membros individualmente.
- Influência primária A → B em R1 exige ambos válidos em R0. Incorporação é a fração de B que acertam após exposição quando A acertou e B errou. Resistência é a fração de B que mantêm o acerto quando A errou e B acertou. Dividir sempre pelo total elegível inicial, incluindo revisões inválidas como falhas. Subtrair a taxa da revisão solo nos mesmos itens para estimar a mudança atribuível à exposição. Medir ainda a adoção da resposta errada específica de A. R2 e R3 são trajetórias descritivas.
- Reportar numerador, denominador e grupos elegíveis por direção e benchmark. Zero elegíveis significa taxa indefinida. Menos de 20 grupos elegíveis significa evidência escassa. Apresentar IC de 95% com 10 mil reamostragens pareadas de grupos por benchmark, mantendo réplicas, braços e rodadas juntos. Em GSM dar peso igual a cada problema-base e mostrar também a análise por item. Comparar em RQ2 efeitos de emissor e receptor com e sem interação por dupla apenas se houver suporte suficiente. Evitar extrapolar para outras famílias.

## 4. Orçamento e critérios para avançar

| Componente | Por item | Piloto | Caracterização |
|---|---:|---:|---:|
| R0 de seis agentes | 6 | 240 | 1.800 |
| Revisão individual, 6 × 3 | 18 | 720 | 5.400 |
| Revisão em par, 6 × 2 × 3 | 36 | 1.440 | 10.800 |
| Total | 60 | 2.400 | 18.000 |

Total de 20.400 chamadas, até 41.779.200 tokens gerados, sem tentativas extras, trios ou autoconsistência. Cada direção heterogênea tem 300 exposições R1 na caracterização. Nas homogêneas há duas direções por família e por item, correlacionadas.

A soma das latências médias individuais dos três modelos em segundos foi 31,70 no GPQA, 53,24 em MATH, 19,54 no MMLU-Pro e 9,66 no GSM. Com 20 chamadas por família por item, duas requisições sempre ativas e latências iguais às anteriores, a projeção é 3,17 h de piloto e 23,78 h de caracterização. A duração real depende do histórico, concorrência, carga dos pesos e filas. Agrupar por rodada e modelo, salvar cada chamada e medir tempo de parede, tokens e pico de VRAM. Recalcular antes de escalar com 7,5 vezes o tempo variável do piloto, somando cargas e aquecimentos previstos separadamente.

**Critérios propostos.** Simular e verificar as 2.400 tarefas, dependências, anonimização e retomada sem duplicação. Rodar primeiro GPQA e MATH, depois MMLU-Pro e GSM. Avançar apenas sem vazamento, estouro de contexto, OOM ou tarefa ausente, com pelo menos 90% de votos válidos e até 5% de truncamentos por família e benchmark nas revisões. Se falhar, ajustar no piloto e repetir com nova versão. Não selecionar prompt por ganho de acurácia. Não exigir significância nem discordância mínima para concluir o piloto.

**Limites atuais.** `harness.plan.load` exige famílias distintas e cria um split próprio. O planejador gera amostras extras, separa influência de R1 e não encadeia três revisões individuais. `scripts.review` usa alternativas, temperatura zero e um conjunto específico. Implementar antes da coleta um planejador dedicado com identidade de réplica separada da família e do alias do servidor, manifesto externo, controle de contexto, histórico e cache por braço. O cache precisa incluir prompt, versão e seed. A contagem acima vale para esse desenho.

## 5. Decisão de orçamento antes da execução

**Recomendação para a primeira execução real.** Rodar R0 e R1 nos 40 itens primeiro. Isso custa 960 chamadas (6 iniciais, 6 revisões individuais e 12 revisões com parceiro por item). Conferir os registros e a memória. Depois, reaproveitar essas chamadas e completar R2 e R3 com as 1.440 restantes caso o protocolo seja mantido. Com uma única requisição ativa e latências iguais às individuais, a conta de referência das três rodadas sobe para 6,34 h no piloto e 47,56 h na caracterização. O GPQA anterior já usou uma requisição por vez, portanto o cenário de duas sempre ativas é otimista.

**Limite de precisão.** Na direção Gemma → Qwen4, entre os votos válidos, as frequências históricas de Gemma certo e Qwen4 errado projetam apenas 75 × (11/198 + 3/250 + 11/250 + 3/250) ≈ 9 itens elegíveis nos 300 de caracterização. A temperatura e as réplicas novas podem mudar esse número. Com poucos elegíveis, tratar as taxas por direção como descritivas. Não selecionar os casos por discordância depois de ver os resultados. Se o objetivo prioritário for obter taxas direcionais precisas, quantificar os denominadores de R0 antes de investir em R2 e R3, que não aumentam a amostra de R1.

**Comparação principal dos tipos de par.** Para cada réplica receptora e questão, calcular o acerto em R1 com colega heterogêneo menos o acerto em R1 com colega homogêneo. Usar todas as réplicas, inclusive se os colegas não discordarem. Tirar a média das seis diferenças por questão e depois por grupo original. Relatar cada benchmark separadamente. Para um resumo conjunto, dar o mesmo peso aos quatro benchmarks e reamostrar grupos dentro de cada um. Manter o controle solo e as diferenças de incorporação e resistência como diagnósticos. Isso evita comparar diretamente subconjuntos elegíveis distintos como se fossem a mesma amostra.
