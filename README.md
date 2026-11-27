# Política de Estado com Sotaque de Governo

Dados e programas de replicação do artigo "Política de Estado com Sotaque de Governo: Como Muda o Discurso do Brasil na Assembleia Geral das Nações Unidas (1946-2026)".

## O estudo

O artigo analisa os 81 discursos com que o Brasil abriu o Debate Geral da Assembleia Geral das Nações Unidas entre 1946 e 2026. Ele mede quanto o vocabulário de cada discurso se afasta do vocabulário dos dez discursos anteriores. O tamanho dos textos é controlado por rarefação, e o afastamento é expresso em desvios-padrão.

Com essa medida, o estudo:
- identifica as rupturas;
- testa se o vocabulário de cada ruptura permaneceu nos governos seguintes;
- estima o efeito das trocas de governo, comparando pares de discursos e avaliando a significância por permutação;
- descreve a estrutura temática da série com modelos de tópicos e um dicionário de onze categorias.

## Conteúdo

| Arquivo | Descrição |
|---|---|
| `corpus_brasil_onu_1946_2026_COMPLETO.json` | Os 81 discursos, um por ano |
| `dicionario_tematico.md` | As onze categorias e os 140 termos do dicionário temático |
| `analise/` | Programas de análise |
| `executar_tudo.py` | Executa todos os programas na ordem correta |
| `requirements.txt` | Versões das bibliotecas usadas |

Cada registro do corpus traz:
- `ano`, `sessao` e `orador`;
- `fonte`;
- `texto`;
- `num_palavras` e `num_chars`.

Os textos de 1946 a 2011 vêm da coletânea *O Brasil nas Nações Unidas: 1946-2011*, da Fundação Alexandre de Gusmão. Os de 2012 a 2026 vêm de versões integrais dos pronunciamentos publicadas pelo governo brasileiro, pela ONU e pela imprensa.

## Execução

É preciso ter Python 3.12 ou mais recente. Os resultados foram obtidos com Python 3.14.3 e as versões indicadas em `requirements.txt`.

```bash
pip install -r requirements.txt
python executar_tudo.py
```

A execução completa leva de 30 a 60 minutos. As etapas aleatórias usam sementes fixas: a rarefação, a permutação e as estimações dos modelos de tópicos. Com as mesmas versões das bibliotecas, os resultados se repetem exatamente.

As saídas são gravadas em quatro pastas:
- `analise/`, as tabelas, nos arquivos `tabelaNN_*.csv`;
- `analise/_logs/`, a saída de texto de cada programa;
- `figuras_artigo/`, as figuras do artigo;
- `figuras/`, as figuras do material suplementar.

## Programas

| Ordem | Programa | Função |
|---|---|---|
| 1 | `analise_principal.py` | Prepara o corpus. Mede o afastamento do vocabulário e classifica as rupturas a partir de 1961. Testa os primeiros discursos de cada presidente e mede a posição das categorias do dicionário |
| 2 | `robustez_afastamento.py` | Recalcula a medida em 48 especificações alternativas e identifica as palavras que mais contribuem para cada ruptura |
| 3 | `passado_futuro.py` | Mede a distância de cada discurso aos discursos anteriores e aos seguintes |
| 4 | `efeito_governos.py` | Testa o efeito dos governos por permutação e mede as transições entre governos |
| 5 | `permanencia_rupturas.py` | Faz o teste de permanência do vocabulário das rupturas de 1985 e de 2019 |
| 6 | `topicos_trinta_estimacoes.py` | Estima os modelos com dois e três tópicos, trinta vezes cada |
| 7 | `figura_topicos.py` | Gera a figura dos tópicos por discurso |
| 8 | `selecao_numero_topicos.py` | Escolhe o número de tópicos |
| 9 | `robustez_topicos.py` | Avalia a estabilidade dos tópicos e a sensibilidade à lista de exclusão |
| 10 | `diagnostico_traducao.py` | Faz o diagnóstico de estilo que localiza os textos traduzidos |
| 11 | `presidentes_chanceleres.py` | Compara os discursos lidos por presidentes e por chanceleres |
| 12 | `discursos_extremos.py` | Separa, para leitura integral, os textos dos discursos com valores extremos |
| 13 | `figuras_artigo.py` | Gera as cinco figuras do artigo |

Há três módulos de apoio:
- `funcoes_corpus.py` faz a limpeza do texto e define os períodos, as camadas da lista de exclusão e o dicionário;
- `lista_exclusao.py` monta a lista de exclusão por classe gramatical;
- `medida_afastamento.py` faz a rarefação e calcula as distâncias de Jensen-Shannon e de cosseno.

Os programas 2 a 12 reaproveitam a preparação do corpus feita em `analise_principal.py`, executando o trecho anterior ao marcador `# 2. Vetorizacao TF-IDF unica`.

## Correspondência com o artigo

| Resultado | Origem |
|---|---|
| Figura 1 e classificação das rupturas | `tabela25_ruptura_datadriven.csv` |
| Robustez da medida | `tabela37_robustez_afastamento.csv` e `tabela38_robustez_afastamento_frequencia.csv` |
| Tabela 1 | `tabela60_retencao_vocabulario_rupturas.csv` |
| Figuras 2 e 3 | `tabela55_pares_governos.csv`, `tabela56_governos_por_defasagem.csv` e `_logs/efeito_governos.log` |
| Número de tópicos | `tabela49_lda_k_com_perplexidade.csv` |
| Tabela 2 e Figura 4 | `tabela63_dois_topicos_decada_30_estimacoes.csv`, `tabela65_dois_topicos_discurso_30_estimacoes.csv` e `_logs/topicos_trinta_estimacoes.log` |
| Figura 5 | `tabela64_concentracao_categorias_dois_topicos.csv` |
| Hierarquia de temas | `tabela26_h1_discurso_valores.csv`, `tabela27_h1_discurso_posthoc.csv` e `tabela57_amplitude_dicionario.csv` |
| Presidentes e chanceleres | `tabela45_tipo_orador.csv` e `tabela46_orador_por_discurso.csv` |
| Afastamento de estilo | `tabela43_diagnostico_traducao.csv` |

Os dados de cada figura do artigo também ficam em `figuras_artigo/dados_figuras/`.
