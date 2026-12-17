# Comitês heterogêneos de LLMs

Veja o [cronograma de pesquisa](TIMELINE.md) para as próximas etapas, decisões de escala e prazos do ICML 2027.

Harness de piloto em Python 3.11+ para medir influência direcionada, debate em pares e desempenho de trios. Consulte o [desenho experimental](<Harness experimental para comitês de LLMs.md>) para as hipóteses e as análises previstas.

## Executar a demonstração

Com as dependências de `requirements.txt` instaladas (PyYAML e Pydantic), execute na raiz do projeto.

```bash
python -m unittest -v
python -m harness plan examples/demo.yaml
python -m harness run examples/demo.yaml
python -m harness report runs/demo
```

Se necessário, prepare um ambiente com `python -m venv .venv`, `source .venv/bin/activate` e `python -m pip install -r requirements.txt`.

O exemplo usa oito questões sintéticas e respostas simuladas determinísticas. As 324 chamadas incluem os três protocolos. Os resultados só servem para validar o fluxo. Repetir o comando de execução reutiliza as respostas confirmadas. Cada execução deve ter um único processo escritor. Para retomar após uma queda, repita o comando com o mesmo YAML e os mesmos dados.

## Preparar dados e modelos

Copie o YAML, altere `run_id` e informe em `source` um caminho relativo ao YAML. Forneça um JSONL já convertido, com uma questão por linha e identificadores textuais únicos.

```json
{"id":"q01","group":"problema-1","question":"2 + 2 = ?","options":["3","4"],"answer":"B","area":"aritmética","difficulty":"easy"}
```

Para `mmlu_pro` e `gpqa_diamond`, informe opções e gabarito em letra maiúscula. Para `gsm_symbolic` e `math`, omita opções e use respostas racionais em texto, sem separador de milhar. O corretor aceita decimais, frações simples e expressões numéricas simples em `\boxed{}`. Expressões simbólicas gerais exigem outro corretor. Use o mesmo `group` em todas as variantes do problema. A divisão é por grupos, então o número de itens pode diferir da fração configurada.

Para reproduzir o orçamento de 3.450 chamadas do documento, use 100 grupos de um item, três famílias e apenas o protocolo simultâneo de três rodadas para pares e trios. A opção `neutral_control: true` acrescenta uma revisão sem colega por modelo e questão de caracterização. As cinco amostras de autoconsistência são adicionais à rodada inicial.

Para inferência real, cada entrada em `models` deve identificar uma família distinta. Exemplo de uma entrada no YAML:

```yaml
- name: nome-servido
  family: familia-a
  revision: identificador-da-revisao
  endpoint: http://127.0.0.1:8000/v1/chat/completions
  key_env: MODEL_A_API_KEY
```

Use o nome exato aceito pelo servidor. Fixe e confira a revisão no servidor, pois a harness só registra o identificador declarado. O endpoint deve aceitar mensagens de chat, seed, temperature e max_tokens. Omita `key_env` se a autenticação for dispensável. Guarde a chave na variável de ambiente indicada. Use HTTPS para servidores externos e mantenha credenciais fora da URL.

```bash
python -m harness plan data/piloto.yaml
python -m harness run data/piloto.yaml --live
python -m harness report runs/piloto
```

O exemplo assume `run_id: piloto`. Apenas `run --live` envia questões e respostas aos servidores configurados e pode gerar custos. Use IDs diferentes para simulação e inferência real. O limite `concurrency` vale por endpoint. Cada item termina antes de começar o seguinte. Falhas transitórias têm até `max_attempts` tentativas por execução. Uma chamada interrompida pode ter sido cobrada antes da retomada.

## Auditar resultados

Em `runs/<run_id>/` ficam dados potencialmente sensíveis, ignorados pelo Git.

- `manifest.json` registra configuração, questões, gabaritos, divisão e modo de execução.
- `run.sqlite` contém tentativas, requisições, respostas brutas e tempos. Em `attempts.task` a ordem dos campos é item, fase, membros, ator, rodada e réplica.
- `results.jsonl` registra votos e controles por comitê e questão.
- `report.json` contém acurácia individual, influência por direção com denominadores, ganhos, empates e qualidade. Taxas sem casos elegíveis ficam nulas. Filtre por protocolo e tamanho do comitê.

O relatório funciona offline e recusa execuções incompletas. A referência de cada par exclui o grupo de questões avaliado. Para trios, a escolha usa toda a caracterização. Empates seguem a ordem de acurácia individual e, em igualdade, a ordem do YAML. O voto de autoconsistência usa a primeira amostra entre as empatadas.

## Escopo do piloto

A entrada é JSONL normalizado. Ainda faltam importadores dos datasets originais, exportação Parquet, equivalência simbólica geral e análises preditivas com validação cruzada e bootstrap. Um trio único permite verificar a execução, mas é insuficiente para testar RQ3 e RQ4. Os testes HTTP usam transporte simulado.

## Git local

Neste ambiente a pasta `.git` está montada somente para leitura. O repositório usa `.git-local/` e o script `./git-local` na raiz. Exemplos de uso são `./git-local status` e `./git-local log --oneline`. Para trabalhar em outra pasta com Git convencional, execute `git clone .git-local ../comites` em um local com permissão de escrita e use `git` no clone.
