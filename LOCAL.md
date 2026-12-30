# Inferência local para o piloto

A máquina tem um i9-12900KF, 46 GiB de RAM visíveis e uma GeForce RTX 5060 Ti. Os registros locais de hardware indicam o modelo de 16 GB. O ambiente isolado não acessou a GPU diretamente. Verifique a memória livre e o uso de CUDA no host antes de medir desempenho.

## Primeiro teste com Qwen4

No terminal do CachyOS, na raiz do projeto, execute como usuário comum com Python 3.11 ou superior.

```bash
python scripts/qwen4.py --install --serve
```

O comando verifica o acesso à GPU antes de chamar `sudo pacman -S --needed llama-cpp ggml-cuda curl`. Confira a transação antes de confirmar. O servidor precisa de uma versão com suporte a Qwen4. O script fixa a revisão do [Qwen4-35B-A3B UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M), baixa dois arquivos de aproximadamente 35,2 GB no total em data/ e verifica SHA-256. Os pesos excedem a VRAM. O teste usa CPU para os especialistas e a tabela de embeddings por camada, com CUDA para as camadas restantes. Verifique no server.log a alocação efetiva.

Após aquecer o servidor, a rotina envia seis solicitações em série e seis com concorrência dois. Grava benchmark.json, gpu.csv e server.log em runs/qwen4-*. O pico inclui a memória de outros aplicativos. O teste de geração curta mede o conjunto CPU/GPU e não estima sozinho o prazo de debates. Com `--serve`, o processo continua em `http://127.0.0.1:18084/v1/chat/completions`, modelo `qwen4`, até Ctrl+C. Omita essa opção para encerrar automaticamente. Após instalar, omita `--install` nas repetições.

## Execução futura com três modelos

1. Usar uma versão do [llama.cpp com CUDA](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) que suporte os três modelos. Começar com Llama-3.1-8B-Instruct, Qwen4-35B-A3B e Gemma-4-E4B-it em GGUF Q4_K_M, em modo texto. Verificar a disponibilidade e a licença de cada conversão. Registrar a versão do servidor, template, hash dos pesos e configuração de raciocínio por modelo. A comparação vale para essas versões quantizadas.
2. Manter os pesos no NVMe, em uma pasta exclusiva, e deixar apenas um modelo carregado por vez. Para o Qwen4, manter a configuração híbrida acima e um preset próprio. Para os modelos menores, usar o [roteador do llama-server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) no próprio computador. Começar com dois slots e 16.384 tokens de contexto total. Conferir no log a capacidade efetiva por slot e o descarregamento de camadas na GPU.
3. Medir uma e duas requisições concorrentes antes de testar quatro. Registrar tokens por segundo agregados, tempo de troca, pico de VRAM, chamadas concluídas por minuto e fração de respostas truncadas por modelo. Se faltar memória, reduzir para um slot e 8.192 tokens totais. Se houver truncamento, revisar os limites antes da coleta principal.

Com o servidor instalado e os arquivos GGUF disponíveis, a sequência sugerida no host é

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
llama-server --version
llama-server --models-dir "$HOME/models/icml" --models-max 1 \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 -np 2
```

Em outro terminal, consultar `curl http://127.0.0.1:8080/v1/models`. Copiar `examples/smoke.yaml` para `data/local.yaml`, usar `run_id: smoke_local`, `concurrency: 2` e manter o arquivo de questões gerado pelo importador. Para cada modelo, usar o ID listado pelo servidor em `name`, uma família distinta em `family`, a revisão e hash em `revision` e `http://127.0.0.1:8080/v1/chat/completions` em `endpoint`. A harness envia o campo model para selecionar o GGUF. Confirmar no log que a seleção e a troca funcionam.

```bash
python -m harness plan data/local.yaml
time python -m harness run data/local.yaml --live --batch-items 10
python -m harness report runs/smoke_local
```

O modo agrupado reúne as tarefas prontas de um mesmo modelo em várias questões. Com três famílias e três revisões simultâneas, dez itens em um lote geram 12 grupos de execução para 345 chamadas. Testar lotes de 25 a 100 itens no piloto. O tamanho do lote define quantas questões entram no planejamento em memória. A concorrência controla quantas chamadas são enviadas ao mesmo tempo. A troca de modelos não altera a ordem experimental das mensagens. A execução padrão sem agrupamento continua disponível para servidores independentes.

## Viabilidade até 07/01

Para oito dias corridos de coleta, admitindo 80% de disponibilidade, restam 552.960 segundos. Pelas [contagens do cronograma](TIMELINE.md), seis famílias exigem 0,319 chamada/s e oito exigem 0,706 chamada/s em média durante o funcionamento. Com 200 tokens de saída por chamada, seriam cerca de 64 ou 141 tokens de saída/s agregados, respectivamente, já incluindo no tempo a leitura dos prompts e a troca de modelos. São metas calculadas, não medições da placa.

Usar o tempo de parede de uma execução sem cache para projetar o prazo. A soma dos tempos individuais no relatório superestima a duração quando há concorrência. Medir também com seis famílias em uma pequena amostra antes de fixar o desenho. Se o ritmo ficar abaixo da meta, reduzir o volume conforme o cronograma ou avaliar outra GPU. Não extrapolar resultados de velocidade de uma única pergunta para toda a coleta.

## Retomar após desligamento

Com os dois arquivos GGUF já instalados, rode `python scripts/qwen4.py --serve-only` na raiz. O script confere os hashes, inicia o servidor local e mantém o processo ativo sem repetir a medição. O endpoint é `http://127.0.0.1:18084/v1/chat/completions`. O modelo é `qwen4`. Encerre com Ctrl+C.

### Medição de 17/12/2026

O relatório local `runs/qwen4-20261217-211701/benchmark.json` registrou seis requisições por condição com 47 tokens de entrada e 256 de saída cada. A vazão agregada foi 18,24 tokens/s em série e 21,88 tokens/s com duas requisições simultâneas. O pico total de VRAM foi 4.913 MiB. O teste usou especialistas na CPU, llama.cpp build 12977 e Qwen4 na revisão `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. Todas as respostas atingiram o limite de geração. Ainda precisamos medir latência e qualidade com questões e históricos de debate reais.

## Comparação de uso da GPU no Qwen4

Feche o servidor anterior com Ctrl+C se a porta 18084 estiver em uso. Deixe pelo menos 13 GiB de VRAM livres para as alternativas. Execute na raiz do projeto.

```bash
python scripts/qwen4.py --compare
```

O script verifica os pesos uma vez e reinicia o servidor entre perfis. Cada perfil recebe um aquecimento, seis chamadas em série e seis com concorrência dois. Mantém os prompts, sementes, limite de 256 tokens, contexto total de 8.192 tokens e tabela de embeddings por camada na CPU.

| Perfil | Alocação dos especialistas |
| --- | --- |
| baseline | Todos na CPU, como no primeiro teste |
| fixed | Primeiras 25 camadas na CPU, restantes na GPU |
| cache | Especialistas na CPU com cache de 8.192 MiB na GPU |

O script salva uma comparação parcial a cada perfil concluído em `runs/qwen4-<data>-<hora>/comparison.json`. As subpastas contêm os dados brutos de cada teste. O ganho compara tokens/s agregados contra baseline com a mesma concorrência. Verifique o pico total de VRAM e o log de cada servidor. O pico inclui outros programas. Em caso de ganho pequeno, repita a comparação antes de decidir. Valide o perfil escolhido em perguntas reais antes da coleta. Para servir uma configuração específica, use por exemplo `python scripts/qwen4.py --serve-only --profile fixed`. O perfil padrão permanece baseline.

### Resultado comparativo de 17/12/2026

**Perfil recomendado para o piloto local do Qwen4** — iniciar com `python scripts/qwen4.py --serve-only --profile cache` e usar `concurrency: 2` na harness. A opção explícita seleciona o cache de especialistas de 8 GiB.

| Perfil | Tokens/s com 1 chamada | Tokens/s agregados com 2 | Pico total de VRAM | Tempo para 6 chamadas com 2 simultâneas |
| --- | ---: | ---: | ---: | ---: |
| baseline | 24,75 | 31,22 | 4.466 MiB | 49,20 s |
| fixed | 33,55 | 44,45 | 12.444 MiB | 34,55 s |
| cache | 54,50 | 82,19 | 12.658 MiB | 18,69 s |

Fonte local em `runs/qwen4-20261217-215727/`. A revisão dos pesos foi a mesma nos três perfis. O ganho de 163,3% usa a referência desta execução. O pico do perfil cache deixou 3.653 MiB livres. Para uso interativo, uma chamada por vez teve latência média de 4,70 s contra 6,23 s com duas simultâneas.

As 36 chamadas medidas usaram prompts de contagem com 47 tokens e alcançaram o limite de 256 tokens. A repetição pode favorecer o cache de especialistas. Antes de estimar a duração da coleta, comparar os perfis em questões variadas e revisões com histórico, medindo tempo de parede, uso de VRAM, truncamento e extração da resposta final.

## Ajuste de cache e concorrência com MMLU-Pro

Na raiz, com o servidor anterior encerrado e as dependências básicas de requirements.txt, rode

```bash
python scripts/qwen4.py --tune
```

A primeira execução busca a divisão validation do MMLU-Pro pelo visualizador de datasets do Hugging Face. O script seleciona 28 questões por rodízio de área com semente 42 e grava a amostra em `data/mmlu-tune-validation.json`. As execuções seguintes reutilizam os mesmos itens. As questões de test ficam reservadas. Nenhum prompt de inferência é enviado a um servidor externo.

Os perfis são `8g-2`, `8g-4`, `9g-2`, `9g-4` e `10g-2`. O número antes de g indica GiB de cache e o último indica requisições simultâneas. Cada servidor começa com um aquecimento separado. Mantemos contexto nominal de 4.096 tokens por slot, temperatura zero, raciocínio estendido desativado, limite de 512 tokens de saída e a mesma ordem de questões. Este teste mede respostas individuais. O desempenho em debates com históricos maiores ainda precisa de validação.

O resumo em `runs/qwen4-<data>-<hora>/tuning.json` é atualizado após cada perfil. Cada subpasta inclui benchmark.json com respostas locais, server.log e gpu.csv. A referência é 8g-2 na mesma execução. Um perfil com memória insuficiente pode ser pulado e a comparação fica identificada como parcial. O comando não muda a configuração padrão.

A seleção exploratória prioriza respostas válidas por minuto entre perfis com 28 respostas válidas e pelo menos tantos acertos quanto a referência. Uma resposta válida termina normalmente e contém uma alternativa extraível. Verifique também os truncamentos, tempo médio, pico de memória e tokens/s. Repita o teste antes de fixar uma diferença pequena. Para servir o perfil escolhido, use por exemplo `python scripts/qwen4.py --serve-only --profile 8g-4` e defina a mesma concorrência no YAML.

### Resultado do MMLU-Pro em 17/12/2026

Para o piloto, usar `python scripts/qwen4.py --serve-only --profile 9g-2` com `concurrency: 2`. O perfil usa 9 GiB de cache de especialistas e raciocínio estendido desativado. Na validação, gerou os mesmos 28 textos da referência 8g-2 com 20,6% mais respostas válidas por minuto. O pico de VRAM total foi de 13.842 MiB.

| Perfil | Válidas de 28 | Acertos de 28 | Válidas/min |
| --- | ---: | ---: | ---: |
| 8g-2 | 28 | 25 | 15,75 |
| 8g-4 | 27 | 25 | 17,49 |
| 9g-2 | 28 | 25 | 18,99 |
| 9g-4 | 27 | 24 | 17,33 |
| 10g-2 | 28 | 24 | 20,11 |

O extrator inicial rejeitou 27 alternativas explícitas em negrito ou acompanhadas pelo texto da opção. A versão choice-v2 aceita esses formatos na linha final e confere se o texto informado corresponde à alternativa. As duas gerações interrompidas no limite de tokens permanecem inválidas. Reproduza a correção com `python -m scripts.tune_mmlu runs/qwen4-20261217-220800`. O arquivo tuning-rescored.json preserva o histórico de alterações sem sobrescrever os resultados originais. A escolha é exploratória e precisa de confirmação com históricos de debate.

## Llama e Gemma na mesma validação

Encerre o servidor da porta 18084 e rode `python -m scripts.pilot_models` na raiz. O comando baixa em sequência os pesos GGUF Q4_K_M de [Llama 3.1 8B Instruct](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) e [Gemma 4 E4B IT](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF), fixa a revisão e confere SHA-256. Para executar um só, acrescente `--model llama` ou `--model gemma`.

Cada servidor usa duas requisições concorrentes e solicita todas as camadas na GPU. O teste aplica a mesma amostra de 28 questões da validação do Qwen4. O resumo em `runs/pilot-models-*/summary.json` é atualizado após cada modelo. Confira o hash da amostra antes de comparar execuções. Esta etapa mede respostas individuais e ainda não executa o debate.

## Primeiro ensaio de debate na RTX 5060 Ti

As três execuções individuais usaram a mesma amostra de validação (SHA-256 da amostra iniciando em da0b20d0). O Qwen4 9g-2 acertou 25/28 com 28 respostas válidas. O Llama acertou 16/28 com 24 válidas, três truncadas e uma fora do formato. O Gemma acertou 18/28 com 23 válidas e cinco truncadas. Houve maioria correta em 19 itens, maioria errada em um e ausência de maioria em oito. Em 27 itens pelo menos um modelo acertou. Os registros locais são de qwen4-20261217-220800 e pilot-models-20261217-222127.

Encerre qualquer servidor na porta 18084. Na raiz, execute `python -m scripts.debate --live`. A execução usa os pesos instalados e gerencia automaticamente um servidor por vez. O comando sem --live simula o fluxo em pasta separada. O perfil do Qwen4 é 9g-2. Llama e Gemma usam dois slots cada. A harness troca os modelos em 12 grupos, com cinco questões para caracterização e cinco para avaliar o trio, 345 chamadas ao todo.

O ensaio usa o primeiro item de dez áreas distintas na ordem da amostra. Para reduzir truncamentos, o prompt brief-v2 solicita no máximo duas frases e 60 palavras de justificativa. Mantém o limite de 512 tokens. A temperatura de 0,7 permite variação nas cinco amostras adicionais. Compare as rodadas com a votação inicial desta mesma execução, pois o prompt e a temperatura mudaram desde a medição individual. Respostas interrompidas ficam inválidas e o relatório registra truncamentos por modelo. Repita o comando para retomar o cache. Consulte `runs/debate10-v2/report.json` e `results.jsonl`. Este ensaio só testa o fluxo técnico. Reserve questões novas para a coleta definitiva.

### Resultado do primeiro debate real em 17/12/2026

Foram concluídas 345 chamadas. A reanálise em `runs/debate10-v2/choice-v3/` preserva os arquivos originais. O extrator passou a aceitar a letra na linha imediatamente posterior a FINAL, recuperando 31 respostas do Llama. Restaram 16 respostas inválidas do Llama (seis truncadas), duas do Gemma e nenhuma do Qwen4, em 115 chamadas por modelo.

O trio acertou 5/5 na avaliação, empatado com o Qwen4 e o voto inicial com desempate. A maioria estrita correta ocorreu em 2, 5, 4 e 4 itens nas rodadas 0 a 3. O campo correct_majority_by_round exige mais da metade dos membros corretos, mesmo quando há votos inválidos. O desempate usou o ranking obtido nos cinco itens de caracterização. Todos os pares acertaram 3/5 nessa divisão. A influência teve no máximo uma observação elegível por taxa e direção. Estes resultados servem como diagnóstico da execução.

## Coleta individual de 250 questões de teste do MMLU-Pro

No host com CUDA, internet, curl, llama-server e porta 18084 livre, execute na raiz do projeto

```bash
python -m scripts.baseline
```

O comando lê a divisão test em páginas do Hugging Face, exclui enunciados normalizados da validação local e seleciona 250 questões por rodízio entre áreas, com semente 42. Em runs/mmlu-pro-test-250/sample.json ficam os itens, o gabarito e o hash dos campos usados da fonte. Preserve essa amostra para a comparação com os debates.

Qwen4 (9g-2), Llama e Gemma respondem individualmente em sequência, com dois slots por modelo. A configuração segue a avaliação individual de validação, com temperatura zero, limite de 512 tokens e semente 42 mais a posição a partir de zero. O extrator é o choice-v3. Respostas interrompidas ou sem alternativa válida contam como inválidas e entram no denominador da acurácia.

A nova execução usa até 2.048 tokens de saída para todos os modelos. Primeiro roda as 28 questões de validação e depois as mesmas 250 questões de teste. Os resultados ficam em `runs/mmlu-pro-validation-28-t2048/` e `runs/mmlu-pro-test-250-t2048/`. A coleta anterior de 512 tokens em `runs/mmlu-pro-test-250/` permanece intacta. O comando não altera o piloto de debate nem os testes de ajuste de hardware.

Cada subpasta de modelo recebe benchmark.json a cada par de respostas. Repita o comando após uma interrupção para retomar a coleta. O arquivo summary.json é atualizado ao concluir cada modelo. Confira que contém os três modelos com 250 respostas cada.

O download guarda as páginas validadas em `runs/mmlu-pro-test-250/pages/` e espera dois segundos entre páginas novas. Em caso de HTTP 429, o script respeita o prazo de Retry-After ou aguarda 60, 120, 240 e depois 300 segundos por tentativa, com até oito novas tentativas por página. Se a coleta for interrompida, repita o comando na mesma pasta. A leitura recomeça na primeira página ausente. As versões anteriores sem cache de páginas precisam baixar novamente qualquer parte que tenha ficado apenas na memória.

## Análises pareadas e revisão controlada

As análises usam as coletas já salvas, mantêm o extrator original e escrevem os diagnósticos em subpastas de runs. Reproduza na raiz do projeto.

```bash
python -m scripts.audit_baseline
python -m scripts.disagreements
python -m scripts.diversity
python -m scripts.voting
python -m scripts.format_audit
```

Em `runs/mmlu-pro-test-250-t2048/disagreements/`, cases.json reúne as 18 oportunidades de correção e as 11 perdas frente ao Qwen4. patterns.csv mostra a composição das maiorias. summary.json contém a análise de sensibilidade. As marcações em flags.csv indicam possíveis problemas de enunciado. O item 481 depende de uma tabela ausente. Os itens 9790 e 11697 têm caracteres de controle. Os três continuam na análise principal.

### Validação do formato

Execute `python -m scripts.review --live` no host com CUDA e a porta 18084 livre. São 84 chamadas para testar uma justificativa de até 60 palavras e uma linha FINAL com uma única letra. Em `runs/review-v2-validation-28-live/summary.json`, compare os campos correct, invalid_responses e truncated de strict com initial por modelo. O teste altera tanto a instrução de concisão quanto o formato. O limite de saída permanece em 2.048 tokens. A validação tem apenas 28 questões e serve para identificar falhas de execução e regressões.

### Revisão individual e debate

Para executar a fase longa, use `python -m scripts.review --debate --live`. As 750 respostas individuais já coletadas a 2.048 tokens formam a rodada zero. A nova instrução da validação se aplica a todas as revisões. Cada modelo revisa sua resposta sozinho uma vez para controle (750 chamadas). Depois, cada dupla e o trio fazem três rodadas simultâneas nas 250 questões (6.750 chamadas). Um modelo ocupa a GPU por vez. A ordem de exibição dos dois colegas alterna a cada questão do trio. Todos os participantes de uma rodada recebem somente o histórico da rodada anterior de seu grupo.

O servidor usa um único slot de 8.192 tokens no debate. Cada histórico individual inclui o voto registrado ou a marca de inválido. Textos acima de 1.500 bytes são representados pelos primeiros e últimos 750 bytes com uma indicação de corte. Nos registros iniciais, isso afeta 193 das 750 respostas. O procedimento testa trechos de justificativas com votos, o que limita a interpretação de efeitos sobre argumentos completos.

Em `runs/review-v2-test-250-live/summary.json`, initial representa a votação inicial, solo a votação das revisões independentes e r1, r2 e r3 as votações após cada rodada. Os ganhos e perdas são pareados contra initial, exceto em r1_vs_solo, que compara a primeira rodada com solo e é a comparação principal para investigar a contribuição dos colegas. A revisão individual controla uma rodada apenas. O desempate segue a ordem de validação Qwen4, Gemma e Llama. Votos inválidos são abstenções. O grupo erra se todos se abstiverem.

O arquivo calls.sqlite guarda as requisições e respostas para retomar com o mesmo comando. Para simular, omita --live. Os diretórios terminados em -sim usam respostas artificiais para verificar o fluxo e devem ser excluídos das análises de desempenho. As novas importações estão em [BENCHMARKS.md](BENCHMARKS.md).

### Registro experimental de 19/12/2026 · concisão e formato

Validação MMLU-Pro com as mesmas 28 questões, temperatura zero, 2.048 tokens de saída e dois slots. A instrução de 60 palavras também reforçou o formato FINAL. A comparação com o original mede as duas mudanças em conjunto.

| Modelo | Acertos original → 60 palavras | Inválidas original → 60 | Tokens de saída original → 60 |
| --- | --- | --- | --- |
| Qwen4 | 24 → 25 | 0 → 0 | 5.471 → 1.463 |
| Gemma | 19 → 17 | 0 → 0 | 9.686 → 2.036 |
| Llama | 12 → 10 | 4 → 1 | 7.467 → 3.689 |
| Total | 55 → 52 | 4 → 1 | 22.624 → 7.188 |

Houve cinco novos acertos e oito perdas. As quatro respostas antes inválidas do Llama ficaram válidas e erradas. A questão 3 truncou na nova execução. A economia de 68,2% em tokens veio acompanhada de três acertos a menos. O tamanho da amostra limita a interpretação.

A próxima validação muda somente o número de palavras solicitado de 60 para 200. O limite de palavras é uma instrução ao modelo. O teto de geração continua em 2.048 tokens. Execute no host com CUDA

```bash
python -m scripts.review --live --words 200
```

São 84 novas chamadas. O script grava em `runs/review-v2-200w-validation-28-live/` e gera `runs/prompt-comparison/through-200.csv`. Repita o comando para retomar. Use `python -m scripts.compare_prompts` para reler as medições. Compare por modelo os acertos, as inválidas, os truncamentos e o consumo. A hipótese é recuperar acertos do Gemma e do Llama mantendo a melhoria de formato. A rodada longa permanece separada.

### Resultado da validação de 200 palavras em 19/12/2026

As 84 chamadas reais terminaram. O Qwen4 acertou 24/28, o Gemma 19/28 e o Llama 12/28. Cada modelo igualou o próprio número de acertos do prompt original. Seis respostas passaram de erro para acerto e seis fizeram o caminho inverso. Houve duas inválidas do Llama, uma sem o campo final na questão 54 e uma truncada com repetição na questão 45.

| Métrica | Original | 60 palavras | 200 palavras |
| --- | ---: | ---: | ---: |
| Acertos individuais agregados | 55/84 | 52/84 | 55/84 |
| Inválidas | 4 | 1 | 2 |
| Tokens de saída | 22.624 | 7.188 | 13.481 |
| Maioria estrita correta | 20/28 | 18/28 | 21/28 |
| Voto com desempate por Qwen4, Gemma e Llama nessa ordem | 23/28 | 22/28 | 23/28 |
| Pelo menos um acerto | 25/28 | 25/28 | 25/28 |

A instrução de 200 palavras economizou 40,4% dos tokens de saída frente ao original. É a candidata para um piloto de revisão com e sem colegas. Estes dados medem respostas independentes em 28 questões. Ainda falta medir o efeito durante o debate. O comando de debate permanece em 60 palavras. Comparação em `runs/prompt-comparison/through-200.csv`.

## Especialistas em Llama 3.1 8B com PhantomWiki

O ambiente de treino fica em `.venv-train` (Python 3.12, versões em `requirements-train.txt`), separado do harness. O SWI-Prolog foi extraído do pacote oficial do Arch em `.tools/swi`, sem instalação no sistema. `.tools/llama.cpp` tem os conversores do tag b12977, o mesmo do `llama-server` local. A base de treino é `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, em `data/llama-3.1-8b-bnb-4bit`.

```bash
source .tools/env.sh
.venv-train/bin/pw-generate -od data/phantom/u50-s1 --seed 1 --question-depth 6 --num-family-trees 1 --max-family-tree-size 50 --max-family-tree-depth 20 --article-format json --question-format json
python3 -m scripts.specialists data/phantom/u50-s1
.venv-train/bin/python -m scripts.train_specialist data/phantom/u50-s1/specialists --domain A
.venv-train/bin/python -m scripts.train_specialist data/phantom/u50-s1/specialists --domain B
.venv-train/bin/python .tools/llama.cpp/convert_lora_to_gguf.py --base data/llama-3.1-8b-config --outfile runs/specialist-u50-s1-A/adapter.gguf runs/specialist-u50-s1-A/adapter
```

O treino usa cerca de 12 GB de VRAM (a cópia int8 do Unsloth fica desligada, porque estoura os 16 GB) e dá uns 2 s por passo.

O especialista A aprende família e amizade. O B aprende profissão, hobby e data de nascimento. `--domain AB` treina o controle que sabe tudo. O teste tem 293 perguntas diretas, com redação ausente do treino, e 420 cruzadas, que exigem um fato de cada lado. `report.json` traz a acurácia antes e depois. O acaso é 10%. `--max-steps 30 --eval-per-kind 16` faz um teste curto.
