import pandas as pd
import numpy as np

# Definindo a semente para que os resultados sejam reproduziveis
rng = np.random.default_rng(42)

# Gerando uma amostra maior para reduzir a variacao das metricas
n_registros = 2000

data = {
    'tempo_contrato': rng.integers(1, 49, n_registros),
    'valor_mensal': rng.uniform(50.0, 150.0, n_registros).round(2),
    'reclamacoes': np.minimum(rng.poisson(1.5, n_registros), 10),
}

df = pd.DataFrame(data)

# Em um caso real, os sinais aumentam o risco, mas nao determinam o resultado.
logit = (-2.4 + 0.55 * df['reclamacoes'] - 0.045 * df['tempo_contrato']
         + 0.006 * (df['valor_mensal'] - 100))
probabilidade_churn = 1 / (1 + np.exp(-logit))
df['cancelou'] = rng.binomial(1, probabilidade_churn)

# Salvando em CSV de forma profissional (sem o índice do pandas)
df.to_csv('churn_data.csv', index=False)
print("Arquivo 'churn_data.csv' gerado com sucesso!")