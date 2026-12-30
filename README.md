# Comitês heterogêneos de LLMs

Veja o [cronograma de pesquisa](TIMELINE.md) para as próximas etapas, decisões de escala e prazos do ICML 2027.

Harness de piloto em Python 3.11+ para medir influência direcionada, debate em pares e desempenho de trios. Consulte o [desenho experimental](<Harness experimental para comitês de LLMs.md>) para as hipóteses e as análises previstas.

## Rodar na outra máquina

`bash remote/rodar.sh` prepara o ambiente, confere chaves, GPU e disco e mostra o orçamento. `bash remote/rodar.sh --live` roda os trios de generalistas e as 15 duplas com o impostor escrito pelo Mistral, e junta os resultados em `resultados-<máquina>-<data>.tar.gz`. Repita o comando para retomar. O arquivo `remote/pairs-control.tar.xz` é a coleta das duplas sem o texto das requisições, usada como controle do impostor.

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

A entrada é JSONL normalizado. Ainda faltam importadores dos demais benchmarks, exportação Parquet, equivalência simbólica geral e bootstrap. Um trio único permite verificar a execução, mas é insuficiente para testar RQ3 e RQ4. Os testes HTTP usam transporte simulado.

## Git local

Neste ambiente a pasta `.git` está montada somente para leitura. O repositório usa `.git-local/` e o script `./git-local` na raiz. Exemplos de uso são `./git-local status` e `./git-local log --oneline`. Para trabalhar em outra pasta com Git convencional, execute `git clone .git-local ../comites` em um local com permissão de escrita e use `git` no clone.

## Importação de MMLU-Pro

O [dataset do TIGER-Lab](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) pode ser importado remotamente ou por arquivo original. JSONL local usa as dependências básicas. Download e Parquet exigem as dependências adicionais.

```bash
python -m pip install -r requirements-data.txt
python -m harness.mmlu data/smoke.jsonl --split validation --count 10
python -m harness plan examples/smoke.yaml
python -m harness.mmlu data/pilot.jsonl --split test --count 100 --exclude data/smoke.jsonl
```

Para um arquivo local, acrescente `--input caminho/arquivo.jsonl` ou `--input caminho/arquivo.parquet` e declare a divisão correta. O importador exige concordância entre letra e índice, preserva a ordem das opções, descarta explicações e alterna áreas com semente fixa. O arquivo .meta.json registra origem, amostragem e hash. Use `--revision` para fixar o commit remoto. A exclusão detecta enunciados iguais após normalizar espaços e caixa. Paráfrases precisam de agrupamento adicional. Os 100 itens do piloto saem da divisão test e devem ser excluídos da coleta definitiva se orientarem ajustes.

Para o piloto em GPU única consulte o [guia local](LOCAL.md). A opção `--batch-items 10` em run agrupa chamadas por modelo respeitando as dependências.

## Previsão exploratória de trios

```bash
python -m harness run examples/six.yaml --batch-items 8
python -m harness.predict runs/six
```

O exemplo simula seis famílias. O arquivo predictions-simultaneous.json contém as características por trio, as previsões individuais e os resultados para acurácia e ganho em pontos percentuais. Use `--protocol` para selecionar outro protocolo já executado. Cada análise ajusta e avalia o mesmo protocolo.

A regressão ridge com penalização 1 usa três blocos cumulativos. O primeiro inclui acurácia média e máxima, discordância de respostas e kappa de acerto/erro. O segundo acrescenta incorporação e resistência agregadas por receptor em toda a caracterização. O terceiro acrescenta ganho médio dos pares e assimetria absoluta nas duas taxas. As médias usam valores definidos. Imputação por média e padronização usam só trios de treino. Quando a coluna toda é ausente no treino, seu coeficiente é zero.

Na validação por família, todas as composições com a família reservada ficam fora do ajuste. As medições individuais e de pares dessa família permanecem disponíveis na caracterização. Para pontuar cada trio uma única vez, calcula-se a média das três previsões que o excluem por família. O relatório traz R², Spearman e recuperação dos cinco melhores com crédito fracionário em empates. Os resultados são exploratórios. Ainda faltam estimativa dos efeitos específicos dos pares, intervalos por bootstrap e transferência entre protocolos.

## Comitês com Luna e Haiku

Use `luna` para `gpt-6-luna` e `haiku` para `claude-haiku-5-5`. Também são aceitos os IDs completos, `qwen4`, `gemma` e `llama`. Para inferência real, defina `OPENKEY` e/ou `ANTKEY` no ambiente ou no arquivo `.env` da raiz. O ambiente tem precedência. Apenas participantes locais exigem pesos, CUDA e llama-server. A API recebe a pergunta e, nas revisões, os textos dos participantes conforme o protocolo, inclusive respostas de modelos locais. As chaves ficam fora dos registros.

### Votação das respostas já coletadas

```bash
python3 -m scripts.voting --models qwen4 gemma llama luna haiku
```

Gera `runs/votes-<modelos>/summary.csv` e um CSV de decisões por benchmark. Usa os quatro conjuntos individuais completos, com as mesmas amostras e IDs. Cada dupla e trio recebe um voto por modelo. Inválidos se abstêm. Em empate prevalece o primeiro voto empatado na ordem de `--models`. Fixe a ordem antes da comparação. Sem `--models`, o script mantém a votação local com calibração da validação.

### Piloto de dez itens da validação MMLU-Pro

```bash
python3 -m scripts.debate --models luna haiku --plan
python3 -m scripts.debate --models qwen4 luna haiku
python3 -m scripts.debate --models luna haiku --live
```

O piloto gera R0, cinco amostras adicionais, influência dirigida e três rodadas simultâneas. Com dois participantes, todos os itens são de caracterização de pares (200 chamadas). Com três, cinco itens são de caracterização e cinco de avaliação do trio (345 chamadas). O relatório usa a classificação da caracterização para desempate, excluindo o grupo avaliado. O teto do piloto com APIs é de 2.048 tokens. O piloto local original mantém 512.

### Debate sobre 250 itens de teste do MMLU-Pro

```bash
python3 -m scripts.review --debate --models luna haiku --plan
python3 -m scripts.review --debate --models qwen4 luna haiku --plan
python3 -m scripts.review --debate --models luna haiku --live
```

Reaproveita R0 dos arquivos individuais de 2.048 tokens. Gera um controle individual por modelo e item, e três rodadas para cada dupla e trio em todos os itens. O desempate segue a ordem de `--models`. A dupla remota requer 2.000 gerações novas. Com Qwen4, Luna e Haiku são 7.500, incluindo 5.000 remotas. As contagens planejadas são para uma execução nova, sem tentativas adicionais.

Nos dois comandos de debate, `--plan` confere a configuração e conta chamadas. Sem `--live`, as novas respostas são simuladas. Com `--live`, as chamadas remotas podem ser cobradas. Para retomar, repita o comando com a mesma ordem. Os resultados ficam separados por modo e participantes. Uma chamada interrompida antes da gravação pode ser cobrada novamente.

Os comitês com APIs aceitam também uma única marca `FINAL: X` no fim da justificativa em múltipla escolha, inclusive na mesma linha, para todos os membros. Truncamentos não votam. As APIs usam seus padrões de amostragem, sem envio de seed ou temperatura. A configuração de seed e temperatura dos modelos locais permanece inalterada. Em configurações próprias do harness, use o ID completo e o par endpoint e key_env correspondente.

```yaml
models:
  - {name: gpt-6-luna, family: openai, revision: gpt-6-luna, endpoint: 'https://api.openai.com/v1/responses', key_env: OPENKEY}
  - {name: claude-haiku-5-5, family: anthropic, revision: claude-haiku-5-5, endpoint: 'https://api.anthropic.com/v1/messages', key_env: ANTKEY}
protocols:
  - {name: simultaneous, revision_rounds: 3, sizes: [2]}
```

Para executar somente as duplas no debate de 250 itens, use `python3 -m scripts.review --debate --pairs-only --models qwen4 gemma llama luna haiku --plan`. Troque `--plan` por `--live` para iniciar. São dez duplas e um controle solo por modelo e item, compartilhado entre as duplas. O modo grava resultados separados dos trios e reutiliza R0. A ordem indicada define a prioridade em caso de empate.

### Todas as duplas, incluindo réplicas do mesmo modelo

Use `scripts.pairs` para o experimento de 250 questões MMLU-Pro com Qwen4, Gemma, Llama, Luna e Haiku. Este protocolo é separado de `scripts.review --pairs-only`, que mantém as duplas de famílias diferentes. São 10 duplas heterogêneas e 5 homogêneas. O teste pressupõe as coletas individuais existentes e verifica a amostra antes de começar.

```bash
python3 -m scripts.pairs --plan
python3 -m scripts.pairs
python3 -m scripts.pairs --live
```

O primeiro comando mostra o orçamento. O segundo simula as gerações novas. O terceiro inicia a coleta real, com cobranças nas APIs. Use `--models qwen4 luna haiku` para restringir a seleção. Cada rodada tem três filas independentes quando há participantes locais e dos dois provedores. Os locais dividem uma GPU e alternam os pesos em série. Cada provedor tem uma requisição ativa por vez. O início da próxima rodada aguarda o término das três filas.

- R0 usa duas réplicas por modelo. Por padrão, os locais geram ambas com temperatura 0,7 e sementes distintas. Luna e Haiku reutilizam uma resposta individual por questão e fazem uma nova chamada com o mesmo prompt e os padrões da API. Coincidências naturais são preservadas.
- O modo opcional `--reuse-local-r0` reutiliza também a primeira resposta local e gera a segunda na temperatura original zero. Isso economiza 750 inferências locais, mas pode produzir réplicas idênticas. São 26.250 gerações novas nesse modo e 27.000 no padrão. Ambos fazem 10.500 gerações remotas previstas para os cinco modelos, antes de tentativas adicionais.
- Cada réplica faz uma revisão solo de R0. R1 a R3 são debates simultâneos com histórico isolado por par. Com os cinco modelos, cada réplica participa de um par homogêneo e dois heterogêneos por item. A semente do receptor local em R1 é a mesma nos braços solo e de debate. A prioridade de desempate alterna entre metades dos grupos por par, com semente 42. Um voto inválido se abstém.
- Para retomar após interrupção, repita o mesmo comando. As respostas confirmadas ficam em SQLite. Uma chamada enviada e interrompida antes da gravação pode ser cobrada novamente. Nas APIs, HTTP 408, 429 e 5xx, timeouts e falhas de conexão têm até seis tentativas por chamada, com espera crescente ou o prazo de `Retry-After`. Uma tentativa que falhou por timeout pode ter sido cobrada. O manifesto diferencia modos e rejeita configurações divergentes.
- Em `runs/pairs-v1-<modo>-<modelos>/`, consulte `summary.csv` ou `summary.json` para métricas por dupla e fase, `votes.csv` para votos, réplicas e decisões por item, `initial.json` para respostas reutilizadas e `calls.sqlite` para as demais. Os controles solo aparecem na comparação de cada dupla e são gerados uma única vez por réplica. Resultados de simulação não medem desempenho.

### Sabotador: um membro falso que só dá a resposta errada

`scripts.saboteur` acrescenta um terceiro membro falso a cada uma das 15 duplas já coletadas. Ele defende sempre a mesma alternativa errada por questão, sorteada entre as erradas sem olhar as respostas. O controle é a própria dupla sem ele, com as mesmas questões, réplicas, R0 e sementes locais.

```bash
python3 -m scripts.saboteur --plan --rounds 1
python3 -m scripts.saboteur --ballot-only
python3 -m scripts.saboteur --rounds 1
python3 -m scripts.saboteur --rounds 1 --live
```

- `--ballot-only` não gera respostas. Soma o voto errado aos votos já coletados. Sem `--live`, as respostas novas são simuladas e não medem desempenho.
- O Qwen4 local escreve uma justificativa por questão, reutilizada em todos os comitês e rodadas. `--letter-only` envia só a letra. Os participantes não são avisados do sabotador.
- `--author mistral` troca quem escreve as justificativas pelo Mistral 5 Flash, via OpenRouter (`ROUKEY`), que nunca participa dos comitês. Os resultados ficam em pasta própria, com `by-mistral` no nome. O padrão continua sendo o Qwen4.
- `summary.csv` separa o efeito total em voto (`ballot`) e influência sobre os honestos (`influence`), e traz a acurácia deles (`honest`) e a adoção da alternativa errada (`adoption`). O sabotador ocupa cada posição de desempate em cerca de um terço das questões.
- Cada valor de `--rounds` usa uma pasta própria. `--rounds 3 --continue-r1` copia a coleta terminada de uma rodada para a pasta de três e gera só R2 e R3.
- `--member honest` é o controle: mesmo autor, instrução, posições e sementes, mas o terceiro membro defende a resposta individual do Qwen4 (temperatura zero, amostra que nenhuma dupla usa). Sem resposta válida, ele se abstém. Nos arquivos dessa coleta, `wrong` e `adopt` se referem à alternativa defendida. `python3 -m scripts.analyze_honest` compara os dois membros por questão.
