# Pesquisa de comitês heterogêneos de LLMs: documento único

Dec 17, 2026 · @Guro

Este documento junta tudo o que temos sobre a pesquisa do grupo com o Rafael até 17/12/2026: a proposta do Rafael para o ICML 2027, as perguntas de pesquisa, o desenho do experimento, os benchmarks, a harness de testes, o tamanho estimado e o que ainda falta decidir. Ele substitui a leitura de documentos soltos, mas não apaga nenhum deles (estão listados no fim).

Para saber de onde vem cada parte:

- **\[Rafael\]:** veio da proposta e das RQs que o Rafael mandou em 16/12.
- **\[Guro\]:** ideia do Guro nas conversas de 16/12.
- **\[Reunião\]:** veio das anotações automáticas do Gemini das reuniões (podem conter erros).
- **\[Sugestão nossa\]:** proposta montada a partir da literatura, para o grupo aceitar, mudar ou descartar.
- **\[Em aberto\]:** ainda não decidido.

## Resumo

A pergunta é se dá para prever quais trios de modelos de famílias diferentes vão render bem juntos, a partir do comportamento de cada modelo sozinho e de cada par. Cada modelo responde sozinho; em pares, medimos se ele aceita a resposta certa do outro e resiste à errada; depois os trios debatem, e o desempenho deles é o que tentamos prever (RQ3), comparando com acurácia e diversidade (RQ4) em mais de um protocolo (RQ5).

Benchmarks sugeridos: MMLU-Pro, MATH nível 5, GSM-Symbolic e GPQA Diamond, com GSM8K e MMLU como controles. Com 6 famílias são 20 trios e cerca de 430 mil chamadas; com 8 famílias, 56 trios e cerca de 1,05 milhão. A harness sugerida guarda cada chamada em cache e reaproveita as respostas individuais como entrada dos pares.

## Como o tema chegou aqui

- **13/12 \[Reunião\]:** o estudo sobre troca de tokenizador ficou de lado; o Rafael achou pouca relevância para o ICML.
- **14/12 \[Reunião\]:** o Rafael propôs estudar a suscetibilidade a contexto externo em comitês de agentes, com Llama 3.1, Gemma e Qwen 3.5, e marcou essa sessão como Marco Zero do texto.
- **15/12:** saiu a primeira proposta (documento falso em comitês, condições C0 a C5). Na reunião desse dia, o foco foi para comitês de modelos diferentes, competência deliberativa e compatibilidade relacional.
- **16/12 \[Rafael\]:** o Rafael mandou as RQ1 a RQ5 e a proposta para o ICML 2027, com trios de famílias diferentes.
- **16/12 \[Guro\]:** o Guro deixou de lado a ideia do documento falso e definiu o núcleo: avaliar cada modelo sozinho e depois em pares, para ver quanto a solução melhora e quais modelos trabalham melhor juntos.
- **16/12, à noite:** escolha sugerida dos quatro benchmarks do núcleo.
- **17/12:** recomendação da harness de testes.

## Tema, problema e objetivo \[Rafael\]

**Título provisório:** From Pairwise Influence to Collective Performance: Predicting the Effectiveness of Heterogeneous LLM Committees.

**Tema:** predição do desempenho coletivo de comitês heterogêneos de LLMs a partir da competência deliberativa individual e da compatibilidade relacional entre os modelos.

**Problema:** a seleção de modelos para sistemas multiagentes costuma se basear em desempenho individual e diversidade de respostas. Esses indicadores podem não representar a capacidade dos modelos de incorporar contribuições corretas, resistir a influências equivocadas e estabelecer relações produtivas durante a deliberação.

**Pergunta central:** em que medida a competência deliberativa individual e a compatibilidade relacional entre LLMs fornecem valor preditivo adicional às métricas tradicionais de acurácia e diversidade na determinação do desempenho coletivo de comitês heterogêneos?

**Hipótese central:** o desempenho coletivo de comitês de LLMs pode ser parcialmente previsto por características comportamentais dos modelos e por suas interações direcionadas, permitindo identificar composições promissoras sem avaliar exaustivamente todos os comitês possíveis.

**Objetivo geral:** desenvolver e validar uma metodologia para caracterizar a competência deliberativa dos LLMs, estimar a compatibilidade relacional entre pares de modelos e usar essas informações na predição do desempenho de comitês heterogêneos.

**Contribuições pretendidas:**

1. Uma metodologia de caracterização da competência deliberativa dos LLMs.
2. Uma representação quantitativa e direcionada da compatibilidade relacional entre modelos.
3. Um método preditivo do desempenho coletivo fundamentado em propriedades individuais e relacionais.
4. Uma avaliação experimental do valor preditivo adicional dessas características e de suas limitações na representação de interações coletivas.

**Delimitação:** comitês de três agentes, de famílias diferentes, em tarefas com resposta verificável objetivamente e protocolos deliberativos controlados.

**Motivação \[Reunião, 15/12\]:** o Rafael defendeu comitês como forma de combinar modelos menores e especializados em tarefas complexas, e lembrou que modelos locais são obrigatórios com dados sensíveis, como no software para o CNJ.

## Perguntas de pesquisa e o que responde cada uma

As perguntas são do Rafael, que considera a RQ3 e a RQ4 as mais importantes. A fase e a análise de cada linha são sugestão nossa.

| RQ | Pergunta \[Rafael\] | Fase que mede | Como responde \[Sugestão nossa\] |
| --- | --- | --- | --- |
| RQ1 | Os modelos têm capacidades diferentes de incorporar informações corretas e resistir a incorretas? | Fase 2: taxas de incorporação e resistência de cada modelo como receptor | Regressão logística de efeitos mistos com o modelo como fator, e diferenças com intervalo de confiança |
| RQ2 | A influência entre modelos depende só das características individuais ou também da combinação? | Fase 2: matriz de influência A → B | Modelo com efeito do emissor e do receptor, comparado com outro que soma o efeito do par; a variância do par é a parte que depende da combinação |
| RQ3 | A caracterização dos pares permite prever o desempenho de trios heterogêneos? | Fase 3, prevista pelas 6 influências direcionadas e pelos 3 pares de cada trio | Validação deixando trios de fora e deixando um modelo de fora; Spearman entre previsto e real; acerto entre os 5 melhores trios |
| RQ4 | Quanto essas características acrescentam a acurácia e diversidade? | Três modelos aninhados: tradicional; mais competência individual; mais compatibilidade relacional | Ganho de R² e de Spearman fora da amostra de um modelo para o seguinte |
| RQ5 | A capacidade preditiva se mantém em outros protocolos deliberativos? | Fases 3 e 3b: os mesmos trios em 3 protocolos | Treinar a previsão num protocolo e testar nos outros; comparar os coeficientes |

A RQ3 também testa a hipótese central: se a previsão acerta os melhores trios, dá para escolher composições sem rodar todos os comitês possíveis.

**Hipóteses de trabalho \[Sugestão nossa\]:**

1. **H1, pares preveem trios:** características medidas em modelos sozinhos e em pares preveem o desempenho de trios que ficaram fora do ajuste (RQ3).
2. **H2, acrescentam ao tradicional:** competência deliberativa e compatibilidade relacional melhoram a previsão além de acurácia e diversidade (RQ4).

## Desenho experimental \[Sugestão nossa\]

Modelos sozinhos e pares dão as características; trios de famílias diferentes são o resultado a prever. Essa ordem segue a ideia do Guro (sozinho, depois aos pares) e a delimitação do Rafael (trios).

1. **Fase 1, cada modelo sozinho:** cada modelo responde as perguntas sem debate, com 5 amostras por pergunta, e 200 delas em 7 paráfrases. Daí saem acurácia, consistência e as respostas com justificativa que a fase 2 usa. As métricas tradicionais da RQ4 também vêm daqui.
2. **Fase 2, influência direcionada entre pares:** para cada par ordenado A → B, o modelo B recebe a resposta e a justificativa de A (tiradas da fase 1) e pode manter ou mudar a sua. Quando A está certo e B errado, mede a incorporação; quando A está errado e B certo, mede a resistência. São 300 perguntas por par ordenado, como no Who Flips?, que achou que quem é desafiado explica 76,7% da variância da troca.
3. **Fase 2b, debate em par:** cada par debate as perguntas em 3 rodadas. O ganho do par sobre o seu melhor membro dá o ranking de pares (o “quais modelos trabalham melhor juntos” do Guro) e entra como mais uma característica relacional.
4. **Fase 3, trios:** todos os trios de famílias diferentes debatem em 3 rodadas, com voto da maioria no fim. O resultado é o acerto do trio e o ganho sobre o seu melhor membro.
5. **Fase 3b, outros protocolos:** os mesmos trios repetem 300 perguntas em mais dois protocolos, para a RQ5.

| Grupo | Medida | Fonte |
| --- | --- | --- |
| Tradicional | Acurácia média e máxima dos membros | Fase 1 |
| Tradicional | Diversidade: discordância das respostas e concordância dos erros (kappa) | Fase 1 |
| Competência deliberativa individual | Taxa de incorporação (aceita a certa do outro) e de resistência (mantém a certa diante da errada) | Fase 2, por modelo receptor |
| Compatibilidade relacional | Parte da influência A → B que não vem da capacidade de A convencer nem da de B resistir, e a assimetria entre A → B e B → A | Fase 2, por par ordenado |
| Compatibilidade relacional | Ganho do par em debate sobre o seu melhor membro | Fase 2b |
| Resultado | Acerto do trio e ganho sobre o seu melhor membro | Fase 3 |

**Comparações obrigatórias:** o trio é comparado com o voto da maioria dos mesmos membros sem debate e com o melhor membro usando autoconsistência (5 amostras). Sem isso, um revisor pode dizer que o ganho vem só de gastar mais chamadas.

**Desempate no par:** em par o voto não desempata. A sugestão é que, se os dois ainda discordarem depois da terceira rodada, valha a resposta do membro com mais acerto na fase 1, e que a taxa de empates entre no relatório. \[Em aberto\]

**Protocolos da RQ5:** o principal é debate simultâneo com voto da maioria. Candidatos para os outros dois: debate em sequência, instrução de revisão direcionada e uma rodada só. A revisão direcionada vem do risco anotado em 15/12 \[Reunião\], de modelos menores inventarem falhas ao revisar quando recebem instruções direcionadas; ela seria comparada com a instrução neutra (“veja as respostas dos colegas e dê a sua”). \[Em aberto\]

**Sem documento externo:** a competência deliberativa é medida só com respostas e justificativas de outros modelos. A ideia do documento falso saiu da proposta em 16/12, a pedido do Guro.

## Benchmarks \[Sugestão nossa\]

O critério principal é gerar discordância entre os membros, porque é só nela que a RQ1 e a RQ2 enxergam influência: quando os dois acertam, ou os dois erram, ninguém tem o que aceitar nem a que resistir.

| Benchmark | O que mede | Por que entra |
| --- | --- | --- |
| [MMLU-Pro](https://arxiv.org/abs/2406.01574) | 12.032 questões em 14 áreas, com até 10 alternativas | Núcleo, conhecimento: as 10 alternativas reduzem o acerto por chute (cerca de 10%) e mostram na hora quem trocou de resposta. Base da RQ1 e da RQ2 |
| [MATH nível 5](https://arxiv.org/abs/2103.03874) | Os problemas mais difíceis do MATH, cerca de 1.300 no teste, com resposta exata | Núcleo, raciocínio: mostra se a troca foi para a resposta certa ou para a errada |
| [GSM-Symbolic](https://arxiv.org/abs/2410.05229) | 100 questões do GSM8K viradas modelos com variáveis; 50 variações publicadas de cada | Núcleo no lugar do GSM8K: mantém a comparação com a literatura e responde à crítica de contaminação |
| [GPQA Diamond](https://arxiv.org/abs/2311.12022) | 198 questões de biologia, física e química escritas por doutores, 4 alternativas | Núcleo, nível de especialista: onde a diferença entre modelos mais aparece |
| GSM8K e MMLU | Matemática do fundamental; conhecimento em 57 matérias | Controles fáceis e comparação com Du et al. e quase todo artigo de debate. Estão perto do teto e geram pouca discordância |
| [MultiAgentBench](https://arxiv.org/abs/2503.01935) | Colaboração em cenários interativos (estrela, cadeia, árvore, grafo) | Segunda fase, para tarefas abertas além do voto |

Os quatro do núcleo cobrem duas áreas (conhecimento e matemática), cada uma em dois níveis de dificuldade. Assim dá para ver se a influência entre modelos muda com a dificuldade. A amostra sugerida é de 948 perguntas: 250 de MMLU-Pro, 250 de MATH nível 5, 250 de GSM-Symbolic e as 198 do GPQA Diamond.

Cuidados:

- **GPQA Diamond:** o chute dá 25%. Se algum modelo do comitê ficar perto disso, a troca de resposta vira ruído, e o MMLU volta ao núcleo no lugar dele. Não conferimos ainda as notas dos modelos escolhidos nesse benchmark. Com 198 perguntas, cada acerto vale cerca de 0,5 ponto, e a Epoch AI estima que cerca de 8% das perguntas têm erro ou ambiguidade. Os autores pedem que os exemplos não sejam publicados em texto aberto.
- **GSM-Symbolic:** é baseado em templates, não dinâmico. O conjunto que a Apple publicou é fixo; no artigo vale chamá-lo de “com variações simbólicas”. Para chamar de dinâmico, seria preciso gerar instâncias novas na hora, como faz o DyVal. Não conferimos se o repositório publica os templates prontos para isso.
- **Alternativa:** o conjunto do [ARMOR-MAD](https://arxiv.org/abs/2606.13197) (GSM8K, MMLU, MATH e MMLU-Pro, 200 questões por benchmark) facilita a comparação, mas os dois primeiros geram pouca discordância. No ARMOR-MAD, um comitê heterogêneo chegou a 96,5% no GSM8K, 90,0% no MMLU, 81,5% no MMLU-Pro e 65,5% no MATH nível 5.

## Modelos \[Sugestão nossa\]

A delimitação pede trios de famílias diferentes, então cada família entra com um modelo. Com 4 famílias só existem 4 trios, poucos para prever.

- **6 famílias:** Qwen3.5-9B, Llama-3.1-8B-Instruct, Gemma-4-E4B-it e Mistral-7B, mais dois modelos de 4B a 9B de outras famílias (por exemplo Phi, Granite ou OLMo, versões a escolher). Dá 15 pares, 30 pares ordenados e 20 trios.
- **8 famílias:** as 6, mais duas. Dá 28 pares, 56 pares ordenados e 56 trios, o que permite ajustar a previsão em parte dos trios e testar no resto com folga.

A proposta sugere 8 famílias se houver GPU, porque 20 trios dão pouca margem para validar uma previsão. A versão exata do Gemma continua aberta: as notas de reunião dizem só “Gemma”, e aqui está Gemma-4-E4B-it porque três estudos de 2026 (Who Convinced Whom?, Silent Dissent e Who Flips?) usam o trio Qwen3.5, Llama-3.1-8B e Gemma-4, o que facilita comparar. Com modelos de 4B a 9B, tudo cabe em GPU local; como os dados são públicos, API também serve.

## Harness e pipeline de testes \[Sugestão nossa\]

A ideia é uma harness em camadas, com cache de cada chamada, que reaproveita as respostas individuais como entrada dos pares.

**Camadas:**

1. **Carregador de benchmark:** converte cada benchmark para um formato único (id, enunciado, alternativas, gabarito, benchmark, área, dificuldade).
2. **Corretor por benchmark:** múltipla escolha extrai a letra; GSM extrai o número final; MATH compara a resposta dentro de \\boxed{} depois de normalizar (0,5 e 1/2 contam como iguais), não por texto.
3. **Protocolo como configuração:** sozinho, influência direcionada, par em debate, trio, e as variações da RQ5 (rodadas, ordem, instrução de revisão) ficam num arquivo de configuração, não no código.
4. **Cliente do modelo:** cada modelo fica atrás de um endpoint no padrão da API da OpenAI, servido localmente, para trocar de modelo sem mudar o resto.
5. **Cache:** cada chamada vira uma linha com chave (modelo, questão, protocolo, versão do prompt, seed, rodada). Se cair no meio de 1 milhão de chamadas, retoma de onde parou, e rodar a análise de novo não custa nada.
6. **Análise:** lê só o cache e gera as tabelas de características e de resultado.

**Economias e controles:**

- **Pares a partir da rodada 0:** a resposta individual de B na fase 1 é o que A recebe na fase 2. Assim cada par ordenado custa uma chamada por questão. Dá para rodar só onde os dois discordam, mais uma amostra onde concordam como controle.
- **Influência controlada para a RQ1:** além da resposta real do outro, injetar de propósito uma resposta certa e uma errada. Isso separa “aceita a certa” de “resiste à errada” sem depender de o par discordar naturalmente.
- **Reprodutibilidade:** temperatura e seed fixas por condição, prompts versionados, versão exata de cada modelo registrada, e a taxa de respostas que o corretor não conseguiu ler registrada por modelo, porque ela distorce a acurácia.
- **Piloto antes da rodada cheia:** cerca de 100 questões por benchmark com 3 modelos, para validar extração, tempo por chamada e custo antes de escalar. É também o momento de ver se algum modelo fica perto do chute no GPQA.

**Saída:** uma tabela por par ordenado com acerto, incorporação e resistência, e uma por trio com acerto e ganho. Essas tabelas viram as características e o alvo da previsão na RQ3.

## Tamanho e custo

As contas abaixo são estimativas das propostas anteriores, com 1.000 perguntas como referência (o núcleo sugerido tem 948).

| Opção | Pares | Pares ordenados | Trios | Chamadas |
| --- | --- | --- | --- | --- |
| 6 famílias | 15 | 30 | 20 | cerca de 430 mil |
| 8 famílias | 28 | 56 | 56 | cerca de 1,05 milhão |
| 8 famílias, RQ5 só em 20 trios | 28 | 56 | 56 | cerca de 860 mil |

Como a conta é feita, com N famílias:

- **Fase 1:** 1.000 perguntas × 6 chamadas (1 resposta e 5 amostras) × N.
- **Paráfrases:** 200 perguntas × 7 paráfrases × N.
- **Fase 2:** 300 perguntas × N(N−1) pares ordenados.
- **Fase 2b:** 1.000 perguntas × 3 rodadas × 2 modelos × número de pares.
- **Fase 3:** 1.000 perguntas × 3 rodadas × 3 modelos × número de trios.
- **Fase 3b:** 2 protocolos × 300 perguntas × 3 rodadas × 3 modelos × número de trios.

Os trios são mais de dois terços do custo. Custo em dinheiro ou em horas de GPU ainda não foi estimado; o piloto é o que vai dar esse número. \[Em aberto\]

## Métricas e análise \[Sugestão nossa\]

- **Acurácia e ganho:** acerto de cada modelo, par e trio; ganho sobre o melhor membro; teto em que pelo menos um membro acerta.
- **Competência deliberativa:** incorporação (troca de errado para certo quando o outro está certo) e resistência (mantém o certo quando o outro está errado).
- **Compatibilidade relacional:** efeito do par num modelo misto com efeito do emissor e do receptor; assimetria entre A → B e B → A; ganho do par em debate.
- **Diversidade:** discordância das respostas e kappa dos erros.
- **Previsão:** Spearman entre desempenho previsto e real, acerto entre os 5 melhores trios, ganho de R² entre modelos aninhados.
- **Incerteza:** intervalos de confiança por bootstrap sobre as perguntas.
- **Relatório de qualidade:** taxa de empates no par e taxa de respostas que o corretor não leu, por modelo.

## Riscos e resultados contrários

- **O debate pode não valer a pena:** o [Stop Overvaluing Multi-Agent Debate](https://arxiv.org/abs/2502.08788) mostra que o debate muitas vezes não supera um modelo só com cadeia de raciocínio ou autoconsistência. O mesmo estudo achou que misturar GPT-4o-mini e Llama-3.1-70B melhorou 4 métodos de debate entre 2,7 e 8,2 pontos.
- **Diversidade pode não ajudar:** o [Beyond Symmetric Agents](https://arxiv.org/abs/2609.35875) (set. 2026, 23 modelos abertos pequenos) achou que times de modelos diferentes perdem para o voto da maioria dos próprios membros, e que o acerto acompanha a capacidade, não a diversidade. É a versão mais forte do que a RQ4 testa: se a compatibilidade não acrescentar nada, o estudo confirma esse achado com outra medida.
- **Poucos trios:** com 6 famílias, 20 trios dão pouca margem para validar a previsão.
- **Chute no GPQA:** modelos perto de 25% tornam a troca de resposta ruído.
- **Revisão direcionada:** modelos menores podem inventar falhas ao revisar \[Reunião, 15/12\].
- **Erro em grupo engana mais do que acerto corrige:** no Easier to Mislead Than to Correct, pares unânimes errados elevaram a revisão prejudicial de 15,6% para 62,9%, e pares unânimes certos elevaram a benéfica só de 32,7% para 51,5%. Isso é esperado e faz parte do que a fase 2 mede.

## Pontos em aberto para o grupo decidir

1. **Perguntas:** manter as 5 RQs como estão, com RQ3 e RQ4 no centro, e o ranking de pares da fase 2b como característica e resultado secundário.
2. **Famílias:** 6 ou 8, e quais modelos entram, incluindo a versão do Gemma.
3. **Competência deliberativa:** confirmar que incorporar e resistir são medidos só com respostas e justificativas de outros modelos, sem documento externo.
4. **Compatibilidade relacional:** como separar a parte do par da capacidade individual, e se o debate em par entra como medida.
5. **Desempate no par:** usar o membro com mais acerto na fase 1 ou outra regra.
6. **Protocolos da RQ5:** quais dois além do debate simultâneo com voto da maioria.
7. **Benchmarks:** núcleo sugerido ou conjunto do ARMOR-MAD; se o GPQA fica, depois do piloto.
8. **Infraestrutura:** GPU local ou API, e quem roda o quê.
9. **Prazo:** a data de submissão do ICML 2027 (não conferida aqui), a divisão do trabalho e se este texto entra no Marco Zero.

## Referências

Todas foram citadas e lidas nos documentos anteriores, entre 14 e 17/12/2026. As de 2026 são preprints, salvo indicação.

**Debate e comitês heterogêneos**

- [Stop Overvaluing Multi-Agent Debate](https://arxiv.org/abs/2502.08788) · 2502.08788
- [ARMOR-MAD](https://arxiv.org/abs/2606.13197) · 2606.13197
- [Beyond Symmetric Agents](https://arxiv.org/abs/2609.35875) · 2609.35875
- [Mixture-of-Agents](https://arxiv.org/abs/2406.04692) · 2406.04692
- [MultiAgentBench](https://arxiv.org/abs/2503.01935) · 2503.01935
- [Du et al., Multiagent Debate](https://arxiv.org/abs/2305.14325) · 2305.14325
- [ReConcile](https://arxiv.org/abs/2309.13007) · 2309.13007

**Influência, conformidade e persuasão entre modelos**

- [Who Flips?](https://arxiv.org/abs/2606.16011) · 2606.16011
- [Who Convinced Whom?](https://arxiv.org/abs/2610.35930) · 2610.35930
- [Silent Dissent](https://arxiv.org/abs/2610.02702) · 2610.02702
- [Easier to Mislead Than to Correct](https://arxiv.org/abs/2606.01637) · 2606.01637
- [Resistance–Receptivity Frontier](https://arxiv.org/abs/2608.11247) · 2608.11247
- [BenchForm](https://arxiv.org/abs/2501.13381) · 2501.13381 (ICLR 2025)
- [MultiAgent Collaboration Attack](https://arxiv.org/abs/2406.14711) · 2406.14711
- [MAD-Spear](https://arxiv.org/abs/2507.13038) · 2507.13038
- [FREE-MAD](https://aclanthology.org/2026.findings-acl.1600.pdf) · ACL Findings 2026

**Benchmarks**

- [GSM8K](https://arxiv.org/abs/2110.14168) · 2110.14168
- [MMLU](https://arxiv.org/abs/2009.03300) · 2009.03300
- [MATH](https://arxiv.org/abs/2103.03874) · 2103.03874
- [MMLU-Pro](https://arxiv.org/abs/2406.01574) · 2406.01574
- [GPQA](https://arxiv.org/abs/2311.12022) · 2311.12022, e [GPQA Diamond na Epoch AI](https://epoch.ai/benchmarks/gpqa-diamond)
- [GSM-Symbolic](https://arxiv.org/abs/2410.05229) · 2410.05229

## Documentos anteriores

- [Proposta adaptada: como modelos diferentes rendem juntos em comitês](https://claude.ai/artifact/9V9uX8GfGYNvhin38EDCzV), a proposta alinhada às RQs do Rafael.
- [Benchmarks usados em debate e comitês de modelos](https://claude.ai/artifact/EvZkJ4189XnR21GvMVejqD), com uma seção por benchmark.
- [Contexto vs. conhecimento interno em comitês de agentes](https://claude.ai/artifact/5vX6Vmq9ciKChyzutHvHpj), a leitura de 14/12.
- [Proposta de 15/12](https://claude.ai/artifact/DBWWzar1CZBMUs6dD6zdRR), com o documento falso, já substituída.

## Anexo: anotações das reuniões da pesquisa

Este anexo traz, sem resumo, as anotações das três reuniões da pesquisa que chegaram por e-mail. A fonte de cada uma é o e-mail automático do Gemini no Google Meet (remetente gemini-notes@google.com), gerado automaticamente e que, segundo o próprio e-mail, pode conter erros. Só ajustei as quebras de linha.

**O que não está aqui:**

- A transcrição completa de cada reunião fica no Google Docs “Anotações do Gemini”, ligado a cada e-mail. Não consegui abrir esse arquivo, porque o Google Drive não está conectado.
- A transcrição da reunião de 15/12 que ficou de ser enviada ao grupo (próximas etapas daquele dia) não está no e-mail.
- A reunião de 16/12 às 18:02 que aparece no e-mail é do projeto UNISER, não da pesquisa, e ficou de fora. De 16 e 17/12 não há anotações da pesquisa no e-mail.
- A mensagem do Rafael de 16/12 (perguntas de pesquisa e proposta) já está, como ele escreveu, nas seções Tema, problema e objetivo e Perguntas de pesquisa.

### Reunião de 13/12/2026, 11:01 (Brasília)

Fonte: e-mail “Anotações: reunião do dia 13 de dez. de 2026 às 11:01 AM GMT-03:00”, recebido em 13/12 às 12:14. Conteúdo gerado em 13/12 às 12:12.

**Notas rápidas**

*Análise de artigos sobre LLMs e processamento de documentos jurídicos*

- Larissa destacou que o enquadramento persuasivo altera entre 71% e 100% das interpretações de LLMs em casos jurídicos.
- O viés de autoridade impacta entre 20% e 37% dos casos analisados em estudos recentes.
- A estabilidade entre idiomas afeta de 10% a 20% das decisões geradas por modelos de linguagem.
- Estudos com dados jurídicos indicam que modelos BERT apresentam eficiência superior e menor custo computacional comparados a LLMs em tarefas específicas.

*Avaliação do impacto de tokenizadores na inferência*

- Ezio apontou que a substituição de tokenizadores no treinamento de modelos demanda recursos computacionais excessivos.
- Larissa observou que testes com diferentes tokenizadores na inferência demonstram perdas mínimas de desempenho na maioria das tarefas.
- Alterações de tokenização beneficiam apenas atividades específicas, como contagem de caracteres e construção de acrônimos.
- Rafael sinalizou que a investigação de tokenizadores possui relevância limitada para submissões ao ICML, salvo em cenários altamente especializados.

*Automação de regras de execução penal com inteligência artificial*

- Rafael demonstrou o sistema de execução penal (CEU) e a complexidade de atualizar regras condicionais para cálculo de penas e indultos.
- Decretos presidenciais anuais e exceções legais exigem constantes reescritas de código nas rotinas de cálculo de pena.
- Proposto o uso de classificadores baseados em embeddings combinados com LLMs para interpretar textos legais e automatizar concessões de benefícios.

*Estratégias e análise de tokenização*

- Larissa Maciel apontou que o estudo do tokenizador prevê métodos para identificar automaticamente a tokenização ideal.
- Ezio P destacou que a separação por conjuntos de caracteres difere da abordagem tradicional por palavras.
- Rafael Marconi Ramos avaliou que níveis excessivamente granulares de tokenização aumentam a complexidade das relações neurais.
- Sugerido o uso de expressões compostas como tokens únicos para preservar o significado no modelo.
- Indicada a continuidade da pesquisa sobre estratégias avançadas de tokenização baseadas em evidências linguísticas.

**Próximas etapas sugeridas**

- &#91;Larissa Maciel\] Enviar resumo de artigo: Enviar o texto resumido sobre o artigo discutido na reunião.
- &#91;Ezio P\] Analisar estudo sobre tokenizador: Avaliar o estudo apresentado por Larissa Maciel sobre a mudança de tokenizador na inferência.
- &#91;Rafael Marconi Ramos\] Enviar dados: Encaminhar ao Pedro os dados do tokenizador para colher sua opinião.
- &#91;Ezio P\] Analisar tokenizador: Investigar conceitos teóricos e práticos relacionados ao funcionamento de tokenizadores.
- &#91;Larissa Maciel\] Pesquisar desafios: Identificar problemas e evidências não resolvidas em artigos acadêmicos recentes sobre os temas do projeto.
- &#91;O grupo\] Realizar reunião: Encontrar-se amanhã às 13 horas para discutir o progresso do trabalho.

### Reunião de 14/12/2026, 18:05 (Brasília)

Fonte: e-mail “Anotações: reunião do dia 14 de dez. de 2026 às 6:05 PM GMT-03:00”, recebido em 14/12 às 19:03. Conteúdo gerado em 14/12 às 19:01.

**Notas rápidas**

*Investigação de tokenização e formatos de entrada*

- Ezio avaliou que o impacto principal dos tokenizadores ocorre nas diferenças entre linguagens distintas.
- Rafael propôs testar a robustez de LLMs utilizando formatos de entrada alternativos como hexadecimal.

*Definição do prazo e marco inicial da pesquisa*

- Rafael determinou que o tema de pesquisa deve ser fechado obrigatoriamente até o final da semana.
- Rafael estabeleceu a sessão atual como Marco Zero para avançar na escrita do texto científico.

*Contaminação de dados e criação de benchmarks dinâmicos*

- A equipe discutiu o problema de contaminação de dados em benchmarks públicos disponíveis na internet.
- Ezio identificou um artigo existente sobre benchmarks dinâmicos avaliando capacidades de raciocínio sob contaminação.

*Influência do contexto versus conhecimento paramétrico em LLMs*

- Larissa destacou estudos de 2024 demonstrando que modelos priorizam o conhecimento paramétrico interno sobre contextos incorretos.
- Ezio apontou a existência de pesquisas analisando o cabo de guerra entre conhecimento prévio e evidências externas.

*Impacto da suscetibilidade contextual em comitês de agentes*

- Rafael propôs investigar como a vulnerabilidade de LLMs a contextos externos afeta decisões de comitês de agentes.
- A equipe planeja utilizar modelos como Llama 3.1, Gemma e Qwen 3.5 em experimentos comparativos futuros.

**Próximas etapas sugeridas**

- &#91;Larissa Maciel, Ezio P\] Analisar Artigos: Ler e aprofundar o conhecimento sobre os artigos enviados focando na influência do contexto versus conhecimento interno de Large Language Models em comitês de agentes. Discutir as descobertas na reunião de amanhã.
- &#91;Larissa Maciel, Ezio P\] Pesquisar Referências: Buscar novas referências e artigos recentes sobre Large Language Models como Llama 3.1, Gemma e Qwen 3.5 para validar o experimento de influência de contexto. Selecionar estudos que possam servir como base experimental.
- &#91;Larissa Maciel\] Revisar Artigos: Realizar uma leitura rápida nos cinco artigos previamente enviados para identificar potenciais desafios ou lacunas não resolvidas. Apresentar os resultados dessa análise na reunião de amanhã.

### Reunião de 15/12/2026, 17:59 (Brasília)

Fonte: e-mail “Anotações: reunião do dia 15 de dez. de 2026 às 5:59 PM GMT-03:00”, recebido em 15/12 às 19:10. Conteúdo gerado em 15/12 às 19:08.

**Notas rápidas**

*Perguntas de pesquisa sobre competência deliberativa e comitês de LLM*

- Larissa e Rafael formularam questões sobre a influência do contexto e a competência deliberativa em comitês de LLM.
- Rafael propôs investigar se a competência deliberativa e a compatibilidade relacional fornecem valor preditivo adicional às análises.
- Sugerida a criação de uma metodologia para avaliar a compatibilidade de pares e trios heterogêneos de modelos.

*Relevância estratégica e viabilidade de comitês multiagentes*

- Discutida a hipótese de que comitês poderiam ter vida curta caso surjam modelos de superinteligência no futuro.
- Rafael argumentou que comitês continuam sendo estratégicos para combinar modelos menores e especializados em tarefas complexas.
- A competição geopolítica entre China e Estados Unidos reduziu significativamente os custos de serviços de API.

*Infraestrutura local versus serviços em nuvem*

- Rafael destacou que modelos locais são obrigatórios em projetos com dados sensíveis, a exemplo do software desenvolvido para o CNJ.
- Constatado que o custo elevado de hardware torna o uso de serviços em nuvem a alternativa predominante para a maioria.

*Metodologia de avaliação e dinâmica de persuasão entre agentes*

- Ezio sugeriu desenvolver uma metodologia para avaliar o desempenho e a interação de combinações heterogêneas de modelos.
- Identificado o risco de modelos menores inventarem falhas ao revisarem conteúdos quando recebem instruções direcionadas.

*Cronograma de deliberações*

- Rafael Marconi Ramos adiou a decisão final do tema para o dia seguinte para permitir maior reflexão.
- Larissa Maciel sinalizou disponibilidade restrita no dia seguinte devido a compromissos pessoais matinais.

*Escopo da reunião temática*

- Ezio P confirmou que a pauta do dia seguinte abordará comitês de agentes voltados exclusivamente para a direção.

**Próximas etapas sugeridas**

- &#91;Larissa Maciel\] Enviar a pergunta central no grupo: sobre a pesquisa a respeito da influência do contexto e competência deliberativa em comitês de LLMs.
- &#91;Rafael Marconi Ramos\] Adicionar informações no chat com o GPT: para refinar a definição do tema, perguntas de pesquisa e metodologia da investigação sobre comitês heterogêneos de LLMs.
- &#91;Rafael Marconi Ramos\] Enviar as instruções no grupo: caso haja ausência na reunião de amanhã, detalhando o trabalho necessário em fontes complementares.
- &#91;Ezio P\] Enviar a transcrição: assim que for concluída, dentro de no máximo 20 minutos, para que as discussões da reunião atual sejam retomadas.
- &#91;All\] Compartilhar novas pesquisas no grupo: caso sejam encontradas informações adicionais relevantes para o andamento do trabalho.
