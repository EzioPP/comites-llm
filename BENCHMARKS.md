# Preparação dos novos benchmarks

Na raiz, em um ambiente com internet e as dependências de `requirements-data.txt`, execute

```bash
python -m harness.benchmarks gsm_symbolic data/gsm.jsonl
python -m harness.benchmarks math data/math5-rational.jsonl
python -m harness.benchmarks gpqa_diamond data/gpqa.jsonl
```

Use uma conta com acesso ao GPQA no Hugging Face quando exigido. Para repetir a revisão da fonte, informe `--revision SHA` e um novo destino. O importador registra revisão, contagens, grupos e hash do JSONL no arquivo vizinho `.meta.json`. A semente padrão é 42. Na configuração da harness, use o nome passado no primeiro argumento como `dataset` e o caminho relativo ao YAML como `source`. Estes dados alimentam a harness geral. O comando `scripts.baseline` continua específico do MMLU-Pro.

| Fonte | Seleção padrão | Regra |
|---|---|---|
| [Apple GSM-Symbolic](https://huggingface.co/datasets/apple/GSM-Symbolic) | 250 de main/test | Rodízio entre grupos de original_id. Extrai o número após #### e mantém as variantes do mesmo problema na mesma partição. |
| [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) | 250 de test, sete áreas | Somente Level 5 com uma resposta racional explícita em `\boxed{}`. Rodízio entre áreas. |
| [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) | 198 de gpqa_diamond/train | Usa o nome da divisão publicado para o conjunto de avaliação. Embaralha as quatro alternativas por questão e recalcula a letra usando a posição da resposta correta. |

O resultado de MATH descreve o **subconjunto racional**. O corretor atual não verifica equivalência simbólica geral. O importador registra gabaritos incompatíveis em `stats.unsupported_gold` e preserva as soluções fora dos itens gerados. A normalização de milhares segue a escrita inglesa na importação. Peça aos modelos respostas sem separador de milhar.

A divisão entre caracterização e avaliação ocorre depois da importação, em `harness.plan.load`. Para reservar um piloto, use `--count N` em um arquivo separado e depois `--exclude piloto.jsonl` na próxima seleção do mesmo benchmark. Reduza a contagem conforme os grupos disponíveis. Um piloto de GSM-Symbolic com 100 problemas-base distintos pode esgotar os grupos. O programa recusa amostras insuficientes e destinos existentes.

## Exportações locais

Use arquivos da divisão indicada na tabela. O programa registra o hash da entrada local, mas a procedência e a divisão precisam ser verificadas por quem exporta. JSONL funciona com as dependências básicas, Parquet requer pyarrow e CSV foi testado para GPQA. Os campos de IDs de GSM-Symbolic precisam ser inteiros.

```bash
python -m harness.benchmarks gsm_symbolic data/gsm-pilot.jsonl --input data/apple-test.jsonl --count 10
python -m harness.benchmarks gpqa_diamond data/gpqa-pilot.jsonl --input data/gpqa_diamond.csv --count 10
python -m unittest tests.test_benchmarks
```

Os testes usam registros sintéticos. A integração remota e a cobertura efetiva dos gabaritos ainda requerem uma execução nas fontes completas.

## Avaliação individual dos três modelos

No host com CUDA e porta 18084 livre, execute na raiz do projeto

```bash
uv run --no-project --with-requirements requirements-data.txt python -m scripts.individual
```

O comando importa as amostras ausentes e valida os arquivos e hashes existentes. Se uma fonte falhar, as demais amostras disponíveis seguem para avaliação. O GPQA exige aceite das condições na página do conjunto e autenticação do Hugging Face no host. Use `--prepare-only` para apenas preparar os dados ou `--dataset gpqa_diamond` para rodar somente esse benchmark. Os outros identificadores são `gsm_symbolic` e `math`.

Usamos Qwen4, Llama e Gemma individualmente nas mesmas questões de cada benchmark, com semente 42 mais o índice, temperatura zero, até 2.048 tokens e a instrução original de justificativa breve. GSM-Symbolic e MATH pedem valor numérico exato e usam dois slots. GPQA pede uma letra e usa um slot de 8.192 tokens para acomodar enunciados longos. A coleta inclui respostas inválidas no denominador e salva a cada lote de uma ou duas chamadas. Repita o comando para retomar.

Os resultados ficam em `runs/individual-{gsm,math5-rational,gpqa}-t2048/`. Cada pasta contém a amostra, um benchmark.json por modelo e um summary.json agregado. Mantenha os itens e textos do GPQA privados. A coleta não executa debates nem repete o MMLU-Pro.

Na revisão GPQA `83022cefff930aea54f654c0b282e74b9eeda5c6`, duas das 198 questões repetem uma alternativa incorreta. O importador preserva as quatro posições e registra a contagem em `stats.repeated_distractors`. Se uma alternativa incorreta coincidir com o gabarito após normalização de espaços, a importação é interrompida.
