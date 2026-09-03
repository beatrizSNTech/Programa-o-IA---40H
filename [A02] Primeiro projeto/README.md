# A02 — Primeiro projeto de Machine Learning

Projeto didático de classificação: prever a probabilidade de cancelamento de um cliente (**churn**).

## Ordem recomendada para a aula

### 1. Conhecer os dados

Arquivo utilizado:

- `churn_data.csv` — base de clientes já preparada para uso em aula.

Colunas principais:

- `tempo_contrato` — tempo do contrato em meses;
- `valor_mensal` — valor mensal pago pelo cliente;
- `reclamacoes` — quantidade de reclamações;
- `nota_satisfacao` — nota de satisfação do cliente, de 1 a 5;
- `chamados_suporte` — quantidade de chamados de suporte;
- `cancelou` — resposta que o modelo deve aprender a prever (`0` ou `1`).

### 2. Treinar e avaliar o modelo

Arquivo: `A02-machine-learning-exercicio1.py`

Este é o arquivo principal da aula. Ele executa, nesta ordem:

1. leitura da base;
2. separação entre entradas (`X`) e resposta (`y`);
3. divisão entre treino e teste;
4. treinamento do Random Forest;
5. geração de previsões;
6. avaliação com métricas;
7. salvamento do modelo treinado.

Execute na pasta do projeto:

```bash
python A02-machine-learning-exercicio1.py
```

Arquivos gerados ou utilizados pelo treinamento:

- `modelo_churn_v1.pkl` — modelo treinado;
- `matriz_confusao_v2.png` — imagem da matriz de confusão.

### 3. Usar o modelo em uma aplicação

Arquivo: `interface.py`

É a interface principal e possui apenas duas opções:

- previsão individual;
- análise em lote por arquivo CSV.

Execute depois de treinar o modelo:

```bash
streamlit run interface.py
```

Para a análise em lote, o arquivo enviado deve conter as colunas:

```text
tempo_contrato,valor_mensal,reclamacoes,nota_satisfacao,chamados_suporte
```

## Arquivos complementares

- `analise_lote.py` — versão separada da análise em lote; pode ser usada como exercício extra ou ignorada na sequência principal.
- `dados_teste.py` — interface alternativa/experimental para demonstrações.
- `padronizador_v1.pkl` — artefato auxiliar já existente no projeto; não é necessário executar para usar a interface atual.
- `requirements.txt` — bibliotecas necessárias para instalar o ambiente.

## Instalação das dependências

```bash
pip install -r requirements.txt
```

## Sequência resumida

```text
churn_data.csv
        ↓
A02-machine-learning-exercicio1.py
        ↓
modelo_churn_v1.pkl
        ↓
interface.py
```

Para uma primeira aula, recomenda-se apresentar somente `churn_data.csv`, `A02-machine-learning-exercicio1.py` e `interface.py`. Os demais arquivos ficam como apoio ou extensão.
