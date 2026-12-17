# Cronograma de pesquisa · ICML 2027

**Atualizado em 17/12/2026.** Plano proposto para a trilha principal. As datas internas dependem da disponibilidade do grupo e da capacidade medida no piloto. Todos os itens em aberto precisam de um responsável definido pelo grupo.

## Prazos externos

O [calendário oficial](https://icml.cc/Conferences/2027/Dates) recomenda criar as contas OpenReview até **31/12/2026**. A submissão abre em **08/01/2027**. Os prazos são **14/01 para o resumo** e **22/01 para o artigo**, em Anywhere on Earth (AoE). Segundo a [chamada de trabalhos](https://icml.cc/Conferences/2027/CallForPapers), título, lista de autores e resumo precisam estar completos na primeira entrega. A versão principal tem limite de oito páginas e o material suplementar tem o mesmo prazo do artigo.

**Metas internas em horário de Brasília** — enviar o resumo em 13/01 e o artigo em 21/01. Reservar os dias dos prazos oficiais para contingências.

## Avanços de engenharia em 17/12

- [x] Importador de MMLU-Pro e checagem de gabaritos testados com registros sintéticos. Validação na fonte real pendente.
- [x] [Execução agrupada em uma GPU](LOCAL.md) validada em simulação. Medição na GPU pendente.
- [x] Análise exploratória de RQ3 e RQ4 com 20 trios simulados, incluindo testes de separação entre treino e avaliação.

## Próximas 48 horas · 18 e 19/12

- [ ] **Infraestrutura** — escolher três famílias, fixar revisões, confirmar GPU ou API, acesso e teto de gasto. Validar uma requisição por modelo, incluindo seed, formato de saída e uso de tokens.
- [ ] **Dados** — implementar o importador de MMLU-Pro para o [formato da harness](README.md#preparar-dados-e-modelos). Registrar origem e versão. Conferir manualmente dez questões, inclusive mapeamento de letras e gabaritos.
- [ ] **Experimento** — executar essas dez questões com três modelos, cinco grupos em cada divisão e só debate simultâneo. Conferir 345 chamadas previstas, conteúdo dos prompts, isolamento dos gabaritos, votos e retomada. Usar identificadores de execução distintos para simulação e inferência real.
- [ ] **Artigo** — atribuir responsáveis por infraestrutura, dados, análise e escrita. Verificar as contas OpenReview de todos os autores. Abrir o manuscrito com RQ3 e RQ4 como perguntas centrais.

## Linha do tempo e critérios de conclusão

| Período | Trabalho previsto | Entrega que permite avançar |
| --- | --- | --- |
| 17/12 | ✓ Harness inicial, cache, revisão direcionada, debates e relatório offline | Seis testes passam. Ensaio sintético de 3.450 chamadas com retomada pelo cache. Validação real pendente. |
| 18–19/12 | Integração mínima descrita acima | Dez itens reais auditados e custo por modelo registrado. |
| 20–23/12 | Piloto de 100 itens de MMLU-Pro com três famílias. Testar importadores e corretores de GSM-Symbolic, MATH nível 5 e GPQA Diamond em amostras pequenas. | Relatório de tempo, tokens, falhas de leitura, empates e casos elegíveis por direção. Decisão sobre capacidade e benchmarks. |
| 24–27/12 | Validar amostras adicionais por benchmark conforme orçamento. Implementar diversidade, características relacionais e validação em dados sintéticos com vários trios. Redigir métodos. | Testes detectam vazamento entre grupos e entre trios de treino e teste. Corretores validados nos tipos de resposta incluídos. |
| 28–30/12 | Fechar famílias, questões, controles e protocolos. Medir desempenho com a configuração final em pequena escala. | Manifesto, prompts, regra de desempate, orçamento e plano de análise versionados. Conferir contas OpenReview. |
| 31/12–07/01 | Executar coleta principal por benchmark e acompanhar cobertura diariamente. Em paralelo, preparar tabelas, introdução e trabalhos relacionados. | Todas as tarefas previstas contabilizadas. Medições individuais, pares e trios rastreáveis por questão. |
| 08–11/01 | Avaliar RQ3 e RQ4 fora da amostra. Calcular incerteza e revisar RQ1 e RQ2. Verificar o formulário de submissão e eventuais taxas. | Tabelas principais reproduzíveis, limitações identificadas e primeira versão completa do artigo. |
| 12–13/01 | Revisar resultados, título, autoria e resumo em grupo. | Submeter o resumo até 13/01 e guardar confirmação. **Prazo oficial em 14/01.** |
| 14–17/01 | Finalizar análises de robustez e RQ5 se prevista no manifesto. Conferir controles, casos de falha e material suplementar. | Reproduzir tabelas a partir dos registros e ajustar conclusões à evidência. |
| 18–20/01 | Revisão independente, anonimização, conferência de referências, declaração de impacto, limites e anexos. | PDF final conferido pelo grupo e artefatos sem credenciais ou questões restritas. |
| 21/01 | Submeter artigo e materiais, verificar arquivos no OpenReview. | Guardar confirmação. **Prazo oficial em 22/01.** |

## Decisão de escala em 23/12

O piloto com três famílias gera um único trio. Ele mede viabilidade operacional. A previsão de desempenho precisa de vários trios. Proponho avaliar seis e oito famílias antes de escolher, pois 20 trios dão pouca margem para ajustar muitas características e os trios compartilham membros.

| Famílias | Trios | Chamadas por 100 itens | Chamadas por 948 itens |
| --- | ---: | ---: | ---: |
| 3 | 1 | 3.450 | 32.706 |
| 6 | 20 | 18.600 | 176.328 |
| 8 | 56 | 41.200 | 390.576 |

Projeção para a implementação atual com metade dos itens em cada divisão, uma resposta inicial mais cinco amostras, todos os pares direcionados na caracterização e três revisões simultâneas. Exclui controle neutro, variantes, protocolos extras e novas tentativas. Os 948 itens são um cenário da proposta original. O total disponível pode cair ao reservar itens do piloto. Substituir a estimativa pela soma de `python -m harness plan` para cada configuração congelada.

- Projetar o tempo com a vazão observada por fase e o custo com tokens de entrada e saída ou horas de GPU. Incluir folga para interrupções e disponibilidade da equipe nas festas.
- Se a previsão ultrapassar 07/01, reduzir primeiro protocolos secundários e paráfrases. Preservar a separação de questões, o voto inicial, a autoconsistência e a diversidade de composições. Registrar cortes antes de examinar resultados da avaliação.
- Se o piloto orientar ajustes, excluir da avaliação definitiva todos os grupos usados nesses ajustes. Se faltarem casos de incorporação ou resistência, rever o tamanho da caracterização e documentar taxas indefinidas.
- Se houver capacidade apenas para três famílias, limitar as conclusões ao piloto e reavaliar a submissão. Um trio não sustenta o teste de RQ3 e RQ4.

## Análises que precisam estar prontas antes de interpretar resultados

- [ ] **RQ1 e RQ2** — medir incorporação e resistência com denominadores, comparar ao controle neutro e separar efeitos de emissor, receptor e par. Testar se o ajuste é identificável.
- [ ] **RQ3** — prever acurácia e ganho do trio. Separar validação por trio e por família. Calcular Spearman e recuperação dos cinco melhores sobre previsões fora da amostra.
- [ ] **RQ4** — comparar acurácia e diversidade, depois acrescentar competência individual e, por fim, compatibilidade relacional. Usar as mesmas divisões para diferenças de R² e Spearman. Reamostrar grupos de questões em conjunto para todos os métodos.
- [ ] **RQ5** — se mantida, avaliar transferência entre protocolos nos mesmos itens com os trios de teste fora do ajuste.
- [ ] **Reprodução** — registrar commit, dependências, versões dos dados e modelos, custo e exclusões. Regerar resultados offline. Preservar os dados restritos fora do Git.
