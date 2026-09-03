# EXERCICIO 1 - treinando IA com dados de clientes

#-------------ETAPA 1: IMPORTAR TODOS OS MÓDULOS NECESSÁRIOS-------------

import pandas as pd  # Ferramenta para criar e mexer em tabelas (Excel do Python)
import joblib

# Do Scikit-Learn (a caixa de ferramentas de IA), pegamos peças específicas:
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns


# #-------------ETAPA 2: CRIAR UM DICIONÁRIO COM DADOS BRUTOS PARA SEREM ANALISADOS-------------
# # Criando um dicionário (dados brutos)
# data = {
#     'tempo_contrato': [1,24,12,48,2,36,6,12,3,24], # Meses que o cliente está na empresa
#     'valor_mensal': [70,50,60,45,80,55,75,65,90,50], # Quanto ele paga
#     'reclamacoes': [3,0,1,0,4,1,2,0,5,0],            # Quantas vezes ligou reclamando
#     'cancelou': [1,0,0,0,1,0,1,0,1,0]                # O GABARITO: 1 = Cancelou, 0 = Ficou
# }

# # Transformando em Tabela (DataFrame) para o Pandas entender
# df = pd.DataFrame(data)



#-------------ETAPA 2.1: CRIAR UM DICIONÁRIO COM DADOS BRUTOS PARA SEREM ANALISADOS (SOMENTE DEPOIS QUE FINALIZAR A PRIMEIRA ETAPA)-------------
# Antes: Digitávamos um dicionário pequeno na mão.
# Agora: Lemos o arquivo CSV com os clientes já preparado para a aula.

try:
    print("Carregando arquivo 'churn_data.csv'...")
    df = pd.read_csv('churn_data.csv') # O comando que lê o arquivo e cria a tabela
    print(f"Sucesso! {len(df)} linhas importadas.")
    
except FileNotFoundError:
    print("ERRO: O arquivo 'churn_data.csv' não foi encontrado na pasta!")
    print("Dica: Verifique se o arquivo de dados está na mesma pasta deste script.")
    exit() # Para o programa se não tiver arquivo




#-------------ETAPA 3: REALIZAR O PRÉ-PROCESSAMENTO DE DADOS (PREPARANDO O TERRENO PARA O TREINAMENTO DA MÁQUINA)-------------
# 1. Separando as Perguntas (X) da Resposta (y)
# X = Tudo menos a coluna 'cancelou'. São as pistas que a IA vai olhar.
X = df.drop('cancelou', axis=1) 
# y = Apenas a coluna 'cancelou'. É o que queremos que ela aprenda a prever.
y = df['cancelou']

# 2. Dividindo o Simulado (Treino) da Prova Real (Teste)
# test_size=0.2: Guarda 20% dos dados num cofre para testar no final.
# random_state=42: Garante que o embaralhamento seja sempre o mesmo (para a aula dar certo para todos).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nDados divididos de forma estratificada!")




#-------------ETAPA 4: TREINAR O MODELO E REALIZAR PREVISÃO DE DADOS-------------
# Criando o Modelo
# n_estimators=100: Dizemos para criar 100 "árvores de decisão" que vão votar no resultado final.
modelo_churn = Pipeline([
    ('padronizador', StandardScaler()),
    ('classificador', RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1
    )),
])

# O comando FIT (Treinar/Ajustar)
# É aqui que a IA lê as perguntas (X_train) e as respostas (y_train) e aprende os padrões.
modelo_churn.fit(X_train, y_train)

# O comando PREDICT (Prever)
# A IA faz a "prova". Ela recebe as perguntas do teste (X_test) mas SEM as respostas.
previsoes = modelo_churn.predict(X_test)
probabilidades = modelo_churn.predict_proba(X_test)[:, 1]



#-------------ETAPA 5: AVALIAR O MODELO (É AQUI QUE SABEMOS SE A IA FOI BEM)-------------
print("\n--- Relatório de Performance ---")
# Compara o Gabarito Real (y_test) com o que a IA chutou (previsoes)
# Mostra Acurácia, Precisão e Recall.
print(classification_report(y_test, previsoes))
print(f"ROC AUC: {roc_auc_score(y_test, probabilidades):.3f}")

validacao = cross_val_score(
    modelo_churn,
    X_train,
    y_train,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='roc_auc',
)
print(f"ROC AUC na validacao cruzada: {validacao.mean():.3f} (+/- {validacao.std():.3f})")


# Gerando a matriz matemática (quantos acertos vs erros)
cm = confusion_matrix(y_test, previsoes)

# Desenhando o gráfico colorido
plt.figure(figsize=(6,4)) # Define o tamanho da imagem
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues') # annot=True escreve os números nos quadrados
plt.xlabel('Previsão da IA')        # Eixo X
plt.ylabel('Valor Real (Gabarito)') # Eixo Y
plt.title('Matriz de Confusão')     # Título
plt.tight_layout()
plt.savefig('matriz_confusao_v2.png', dpi=150)
plt.close()



#-------------ETAPA 6: DEPLOY (SALVANDO O TRABALHO)-------------
# Salvando o "Cérebro" treinado num arquivo
joblib.dump(modelo_churn, 'modelo_churn_v1.pkl')

print("Arquivos de inteligência exportados com sucesso!")
