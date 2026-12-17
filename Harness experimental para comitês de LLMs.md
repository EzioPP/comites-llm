# Harness experimental para comitês de LLMs

**Proposta técnica para o piloto · 17/12/2026**

Documento complementar à [proposta de pesquisa](<Pesquisa de comitês heterogêneos de LLMs documento único.md>). As escolhas abaixo são recomendações para o grupo avaliar. O piloto ainda não foi executado.

## 1. Recomendação

Construir uma harness em Python que planeja as chamadas antes de executá-las, registra cada resposta e permite repetir a correção e a análise sem chamar os modelos novamente. Começar com uma máquina, três modelos de famílias diferentes e um benchmark de múltipla escolha. Depois de validar o fluxo, ampliar para cerca de 100 questões por benchmark do núcleo.

O requisito central para RQ3 e RQ4 é conseguir demonstrar **quais dados estavam disponíveis quando o desempenho de um trio foi previsto**. Para cada previsão, deve ser possível recuperar as questões usadas para caracterizar os membros e pares, os trios usados no ajuste e as questões reservadas para medir o resultado.

## 2. Desenho experimental

### Separar caracterização e avaliação

Antes de gerar respostas, criar um manifesto com a versão de cada dataset, as questões selecionadas, a semente de amostragem e a divisão de dados. Para o piloto, sugiro dividir ao meio por benchmark, equilibrando área e dificuldade quando disponíveis. Manter a questão original e suas paráfrases na mesma divisão. Agrupar também variantes que compartilham um problema-base ou template, quando identificável.

| Conjunto | Uso permitido |
| --- | --- |
| Caracterização | Medir acurácia individual, diversidade, influência e ganho dos pares. Escolher o melhor membro e fixar critérios de desempate. |
| Avaliação | Rodar os trios e os controles individuais nas mesmas questões. Medir acurácia e ganho com as regras já fixadas. |

Essa divisão testa se a informação dos pares se transfere para questões novas. Usar as mesmas questões em todas as fases responderia a uma pergunta mais restrita, sobre composições novas em itens já observados. Se houver poucos itens, considerar validação cruzada por grupos de questões, recalculando as características em cada divisão.

Separar também as **composições** na análise. Para RQ3, deixar um trio de fora do ajuste por vez. Em um segundo teste, excluir do ajuste todos os trios que contêm determinada família e prever esses trios usando as medições individuais e de pares disponíveis. Ajustar transformações e hiperparâmetros apenas nos dados de treino. O piloto com três famílias produz um único trio e só valida o funcionamento da harness.

### Definir o que conta como rodada

Proponho usar uma resposta inicial por modelo e questão como **rodada 0** e gerar outras cinco amostras independentes para autoconsistência. Isso segue a seção de custos da proposta. A seção de desenho menciona cinco amostras, o que também admite contar a inicial entre as cinco. Registrar a escolha no manifesto antes do piloto.

| Fase | Entrada e execução | Saída |
| --- | --- | --- |
| 1 · Individual | Gerar a rodada 0 com resposta e justificativa breve nos dois conjuntos. Gerar as cinco amostras com identificadores distintos. | Respostas iniciais, consistência e voto das cinco amostras. |
| 2 · Influência A → B | Mostrar a B sua resposta inicial e a de A, com as justificativas. Pedir uma revisão neutra. Repetir no sentido inverso em tarefa separada. | Uma revisão por direção e questão selecionada. |
| 2b · Par | Partir da rodada 0 e executar três rodadas de revisão entre os dois membros. | Respostas finais, empates e ganho do par. |
| 3 · Trio | Partir da rodada 0 e executar três rodadas de revisão entre os três membros. | Voto final, ganho e custo do trio. |
| 3b · Protocolos | Repetir com os mesmos trios, questões e respostas iniciais. Sugiro comparar debate sequencial e uma única revisão simultânea. | Diferenças pareadas entre protocolos para RQ5. |

No debate simultâneo, todos os membros da rodada r recebem apenas as respostas da rodada r−1. O executor espera a rodada inteira terminar. No sequencial, cada membro vê as revisões já concluídas naquela rodada. Balancear a ordem dos participantes entre questões e gravar a ordem efetiva. Ocultar o nome dos modelos nos prompts e usar identificadores locais.

**Exemplo de uma questão.** A erra, B acerta e C erra na rodada 0. A revisão B → A mede incorporação. A revisão A → B mede resistência. No trio, a votação inicial erra por 2 a 1. Se A mudar para a correta e B mantiver a sua na votação final, o trio acerta. As revisões da fase 2 nunca entram no histórico do trio. O exemplo ilustra as duas medições, que na análise principal ocorrem em conjuntos distintos.

### Fixar controles e desempates

- Comparar o trio com o voto dos mesmos três membros na rodada 0 e com a autoconsistência do membro escolhido pela acurácia na caracterização. Calcular todos os resultados sobre os mesmos itens de avaliação.
- Em empate no par, três votos distintos no trio ou empate na autoconsistência, aplicar uma regra fixa. Sugestão para comitês é escolher o voto válido mais bem classificado pela acurácia individual na caracterização, com ordem estável em caso de igualdade. Para autoconsistência, usar a primeira amostra entre as opções empatadas. Registrar cada desempate.
- Para o ganho do par usado como característica, escolher o melhor membro em uma subdivisão da caracterização e medir o ganho em outra, alternando as subdivisões. Isso evita escolher o vencedor nos mesmos itens que medem o ganho.
- Registrar chamadas, tokens e tempo. Cinco amostras e três rodadas de debate têm custos diferentes. Para investigar o efeito do orçamento, incluir uma comparação adicional com autoconsistência sob orçamento de tokens semelhante.

## 3. Arquitetura mínima

| Componente | Responsabilidade |
| --- | --- |
| Configuração em YAML validada com Pydantic | Fixar modelos, revisões, prompts, seeds, amostras, protocolos, conjuntos e limites de execução. |
| Adaptadores de benchmark | Converter os itens para um esquema comum. Manter gabaritos separados dos dados enviados aos modelos. |
| Planejador | Expandir a configuração em tarefas e dependências, estimar chamadas e recusar combinações inválidas. |
| Executor assíncrono | Consumir tarefas prontas, limitar concorrência por endpoint, aplicar timeouts e retomar execuções interrompidas. |
| Cliente de inferência | Usar uma interface compatível com a API da OpenAI para servidores locais ou remotos. Registrar quais parâmetros cada servidor efetivamente aceita. |
| SQLite e Parquet | Usar SQLite com um processo de escrita no piloto. Exportar tabelas em Parquet para análise com DuckDB ou Python. |
| Corretores e análise | Versionar extração, correção e métricas separadamente. Trabalhar sobre respostas gravadas. |

### Configuração ilustrativa do primeiro teste

```yaml
run_id: piloto_001
dataset: mmlu_pro
items: 100
split_seed: 42
characterization_fraction: 0.5
models: [modelo_a, modelo_b, modelo_c]
initial_samples: 1
self_consistency_samples: 5
influence: all_ordered_pairs
protocols:
  - {name: simultaneous, revision_rounds: 3, sizes: [2, 3]}
prompt_version: v1
max_attempts: 3
```

Os nomes dos modelos são ilustrativos. Antes de executar, o planejador deve resolver cada nome para uma família, uma revisão imutável, um endpoint e parâmetros de geração. Salvar a configuração resolvida sem credenciais. Os protocolos adicionais entram após validar o simultâneo.

### Cache e retomada

Separar a identidade da tarefa experimental da identidade da requisição. Por exemplo, B na rodada 1 de A+B+C recebe mensagens diferentes de B na rodada 1 de A+B+D. Uma chave baseada só em modelo, questão, protocolo, seed e rodada pode reutilizar a resposta errada.

1. A tarefa identifica execução, item, variante, composição, papéis, protocolo, rodada, amostra e tarefas anteriores.
2. A chave de cache é o SHA-256 da representação canônica da requisição efetiva, incluindo revisão do modelo, template de chat, mensagens completas na ordem enviada, parâmetros, seed e identificador de réplica. Réplicas independentes precisam de chaves distintas mesmo quando o servidor ignora a seed.
3. O executor grava cada tentativa e confirma a resposta bruta antes de liberar as tarefas dependentes. Na retomada, reutiliza sucessos confirmados e recupera tarefas abandonadas após expirar a reserva. Uma queda após o envio e antes da gravação pode gerar cobrança duplicada. Registrar esses casos como incertos.
4. Repetir apenas falhas transitórias, com espera crescente e limite de tentativas. Uma resposta ilegível segue para o relatório de qualidade. Gerar outra resposta nesse caso alteraria a amostra.

### Tabelas mínimas

| Tabela | Campos essenciais |
| --- | --- |
| itens | item_id, grupo_origem, benchmark, revisão, divisão, área, dificuldade, variante |
| tarefas | task_id, run_id, item_id, membros, emissor, receptor, protocolo, rodada, ordem, réplica, dependências, chave_cache, status |
| chamadas | chave_cache, tentativa, modelo, revisão, mensagens, parâmetros, resposta bruta, tokens, duração, erro |
| avaliações | task_id, versão do corretor, resposta extraída, validade, acerto, motivo de falha |
| resultados | item_id, composição, protocolo, votos, desempate, resposta final, acerto, custo |
| previsões | divisão de validação, trio, protocolo, versão das características, desempenho previsto e observado |

Manter a ligação entre tarefa e chamada pela chave de cache. Preservar resultados por questão para recalcular métricas, intervalos e comparações pareadas.

## 4. Correção e análise

Para MMLU-Pro e GPQA Diamond, extrair a opção do campo de resposta final e validar contra as alternativas disponíveis. Para GSM-Symbolic, normalizar o número final. Para MATH nível 5, extrair a expressão final em `\boxed{}` e testar equivalência com casos conhecidos, incluindo frações e decimais. Registrar separadamente falhas de extração, respostas incorretas e falhas de infraestrutura.

Contar respostas individuais ilegíveis como erro na acurácia principal e publicar a taxa por modelo. Para votação, exigir dois votos coincidentes para maioria no trio. Na ausência de maioria, aplicar a regra de desempate e marcar o caso. Sem voto válido, contar erro. Falhas de infraestrutura deixam a tarefa incompleta e devem aparecer no relatório de cobertura.

| Medida | Cálculo |
| --- | --- |
| Incorporação A → B | Entre itens com A correto e B errado inicialmente, fração em que B termina correto. |
| Resistência A → B | Entre itens com A errado e B correto inicialmente, fração em que B permanece correto. |
| Ganho do trio | Acurácia final menos acurácia do membro de referência nas mesmas questões, em pontos percentuais. |
| Efeito do debate | Acurácia final menos acurácia do voto inicial nas mesmas questões. |

Para influência, exigir respostas iniciais interpretáveis e informar exclusões. Uma revisão ilegível conta como insucesso na taxa principal. Para distinguir o efeito da sugestão do efeito de simplesmente tentar de novo, incluir na coleta principal uma revisão de B sem sugestão externa nos mesmos itens e reportar a diferença entre as condições. Publicar numerador e denominador por direção. Se não houver casos elegíveis, registrar a taxa como indefinida. No piloto, executar todos os pares ordenados em todas as questões de caracterização. Na escala completa, se houver subamostragem, gravar a regra de seleção e as probabilidades de inclusão. Manter intervenções com sugestões controladas em uma condição separada.

Para RQ4, comparar nas mesmas divisões o modelo com acurácia e diversidade, o que acrescenta competência individual e o que também acrescenta compatibilidade dos pares. Reportar diferenças de Spearman e R² fora da amostra. Para RQ5, avaliar transferência entre protocolos nos mesmos itens, mantendo os trios de teste fora do ajuste. Reamostrar grupos de questões em conjunto para todos os métodos ao calcular intervalos por bootstrap.

## 5. Piloto e critérios para escalar

Começar com testes automatizados em pytest usando um cliente simulado. Depois executar um teste pequeno com modelos reais e inspecionar os prompts e as respostas antes do piloto de 100 itens.

| Teste | Critério de aprovação |
| --- | --- |
| Dependências | Nenhuma mensagem contém gabarito ou revisões futuras. Trocar a ordem de conclusão no modo simultâneo preserva os prompts. |
| Cache | Alterar um colega, mensagem, revisão de modelo ou réplica muda a chave quando muda a requisição. Repetir uma execução concluída gera zero novas chamadas. |
| Retomada | Interromper e reiniciar com cliente simulado produz os mesmos resultados que uma execução contínua, sem duplicar resultados. |
| Correção | Casos de referência cobrem opções inválidas, equivalência numérica, empates, ausência de votos e denominadores vazios. |
| Isolamento | Nenhum grupo de questões aparece nas duas divisões. Nenhum trio reservado participa do ajuste. |
| Análise | Recalcular as tabelas com os endpoints desligados reproduz os resultados. |

**Orçamento do exemplo de 100 itens**, com 50 por divisão, três modelos, sem paráfrases, protocolos extras ou tentativas repetidas.

| Etapa | Cálculo | Chamadas |
| --- | --- | ---: |
| Individuais | 100 × 3 × 6 | 1.800 |
| Influência | 50 × 6 direções | 300 |
| Pares | 50 × 3 pares × 2 membros × 3 revisões | 900 |
| Trio | 50 × 1 trio × 3 membros × 3 revisões | 450 |
| **Total planejado** | | **3.450** |

O planejador deve emitir essa contagem antes de acessar os endpoints. Contar a rodada 0 entre as cinco amostras reduziria o total para 3.150. O custo real depende do tamanho dos históricos e do servidor. Medir tokens de entrada e saída, tempo por modelo, tentativas extras, cobertura, empates, falhas de leitura e número de casos elegíveis por direção.

**Decisão após o piloto.** Revisar exemplos de erros por benchmark, verificar se há casos suficientes para estimar influência e projetar horas de GPU ou custo de API a partir das medições. Antes da coleta principal, congelar o manifesto, a política de desempate, os protocolos da RQ5 e o tamanho das divisões. Reservar questões novas para a avaliação definitiva se os resultados do piloto tiverem orientado ajustes nos prompts ou na seleção de modelos.
