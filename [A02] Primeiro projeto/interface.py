import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from pathlib import Path
import os

# Configuração da Página
st.set_page_config(
    page_title="Previsão de Churn de Clientes",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Análise de Churn de Clientes")
st.markdown("Sistema de IA para prever cancelamentos de clientes")

# --- Sidebar para navegação ---
st.sidebar.header("Menu de Navegação")
opcao = st.sidebar.radio(
    "Selecione uma opção:",
    ["🏠 Home", "📊 Dashboard", "🔮 Fazer Previsão", "📋 Análise em Lote", "📈 Métricas do Modelo"]
)

# --- Funções de Cache ---
from pathlib import Path

def encontrar_arquivo(nome_arquivo):
    """Procura por um arquivo em múltiplos locais possíveis"""
    caminhos_possiveis = [
        Path(nome_arquivo),
        Path("./") / nome_arquivo,
        Path(__file__).parent / nome_arquivo,
        Path("c:/Users/Instrutor/Documents/Programa-o-IA---40H/[A02] Primeiro projeto") / nome_arquivo,
    ]
    
    for caminho in caminhos_possiveis:
        if caminho.exists():
            return str(caminho)
    
    return nome_arquivo

@st.cache_resource
def carregar_modelo():
    try:
        caminho_modelo = encontrar_arquivo("modelo_churn_v1.pkl")
        modelo = joblib.load(caminho_modelo)
        return modelo
    except Exception as e:
        return None

@st.cache_data
def carregar_dados():
    try:
        caminho_dados = encontrar_arquivo("churn_data.csv")
        dados = pd.read_csv(caminho_dados)
        return dados
    except Exception as e:
        return None

# --- Carregamento de recursos ---
modelo = carregar_modelo()
df = carregar_dados()

# Verificação de arquivos
if modelo is None:
    st.error("⚠️ Modelo não encontrado! Execute 'A02-machine-learning-exercicio1.py' primeiro.")
    st.stop()

if df is None:
    st.error("⚠️ Dados não encontrados! Execute 'gerar_dados.py' primeiro.")
    st.stop()

# --- PÁGINA: HOME ---
if opcao == "🏠 Home":
    st.write("")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📌 Sobre o Projeto")
        st.info("""
        Este sistema utiliza **Machine Learning** com **Random Forest** para 
        prever a probabilidade de um cliente cancelar seu contrato.
        
        **Tecnologias utilizadas:**
        - Python 🐍
        - Scikit-learn 🤖
        - Streamlit 📱
        - Pandas 📊
        """)
    
    with col2:
        st.subheader("📈 Estatísticas dos Dados")
        col2_1, col2_2 = st.columns(2)
        with col2_1:
            st.metric("Total de Clientes", len(df))
            st.metric("Clientes que Cancelaram", int(df['cancelou'].sum()))
        with col2_2:
            taxa_churn = (df['cancelou'].sum() / len(df)) * 100
            st.metric("Taxa de Churn", f"{taxa_churn:.2f}%")
            st.metric("Clientes Ativos", len(df) - int(df['cancelou'].sum()))
    
    st.divider()
    st.subheader("🎯 Como usar?")
    st.markdown("""
    1. **Dashboard** - Visualize estatísticas e gráficos dos dados
    2. **Fazer Previsão** - Teste o modelo com dados específicos de um cliente
    3. **Análise em Lote** - Envie um CSV com múltiplos clientes e receba análise separada por categoria de risco
    4. **Métricas do Modelo** - Avalie a performance do modelo treinado
    """)

# --- PÁGINA: DASHBOARD ---
elif opcao == "📊 Dashboard":
    st.subheader("📊 Dashboard de Dados")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total de Registros", len(df))
    with col2:
        st.metric("Cancelos", int(df['cancelou'].sum()))
    with col3:
        st.metric("Taxa de Cancelamento", f"{(df['cancelou'].sum() / len(df)) * 100:.2f}%")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribuição de Cancelamentos")
        cancelos = df['cancelou'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        cores = ['#2ecc71', '#e74c3c']
        labels_custom = ['Ficou', 'Cancelou']
        ax.bar(labels_custom, [cancelos[0], cancelos[1]], color=cores)
        ax.set_ylabel("Quantidade")
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("Dados Brutos")
        st.dataframe(df.head(10), use_container_width=True)
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Tempo de Contrato")
        fig, ax = plt.subplots(figsize=(6, 4))
        df['tempo_contrato'].hist(bins=20, ax=ax, color='#3498db')
        ax.set_xlabel("Meses")
        ax.set_ylabel("Frequência")
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("Valor Mensal")
        fig, ax = plt.subplots(figsize=(6, 4))
        df['valor_mensal'].hist(bins=20, ax=ax, color='#9b59b6')
        ax.set_xlabel("R$")
        ax.set_ylabel("Frequência")
        plt.tight_layout()
        st.pyplot(fig)

# --- PÁGINA: FAZER PREVISÃO ---
elif opcao == "🔮 Fazer Previsão":
    st.subheader("🔮 Faça Previsões")
    st.write("Insira os dados de um cliente para prever se ele vai cancelar:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        tempo_contrato = st.number_input(
            "Tempo de Contrato (meses)",
            min_value=1,
            max_value=60,
            value=12
        )
    
    with col2:
        valor_mensal = st.number_input(
            "Valor Mensal (R$)",
            min_value=20.0,
            max_value=150.0,
            value=50.0
        )
    
    with col3:
        reclamacoes = st.number_input(
            "Número de Reclamações",
            min_value=0,
            max_value=10,
            value=0
        )
    
    if st.button("🔮 Fazer Previsão", use_container_width=True):
        # Preparar dados
        novo_cliente = pd.DataFrame({
            'tempo_contrato': [tempo_contrato],
            'valor_mensal': [valor_mensal],
            'reclamacoes': [reclamacoes]
        })
        
        # Fazer previsão
        previsao = modelo.predict(novo_cliente)[0]
        probabilidade = modelo.predict_proba(novo_cliente)[0]
        
        # Exibir resultado
        st.divider()
        col1, col2 = st.columns(2)
        
        with col1:
            if previsao == 1:
                st.error("⚠️ RISCO ALTO DE CANCELAMENTO")
                st.write(f"Probabilidade de cancelamento: **{probabilidade[1]*100:.2f}%**")
            else:
                st.success("✅ CLIENTE SEGURO")
                st.write(f"Probabilidade de permanência: **{probabilidade[0]*100:.2f}%**")
        
        with col2:
            st.info("""
            **Dados do Cliente:**
            - Tempo de Contrato: """ + str(tempo_contrato) + """ meses
            - Valor Mensal: R$ """ + f"{valor_mensal:.2f}" + """
            - Reclamações: """ + str(reclamacoes))
        
        st.divider()
        
        # Gauge visual
        fig, ax = plt.subplots(figsize=(8, 4))
        risco_percent = probabilidade[1] * 100
        cores_gauge = ['#2ecc71' if risco_percent < 30 else '#f39c12' if risco_percent < 70 else '#e74c3c']
        
        ax.barh(['Risco de Churn'], [risco_percent], color=cores_gauge[0], height=0.3)
        ax.set_xlim(0, 100)
        ax.set_xlabel('Risco (%)')
        ax.text(risco_percent/2, 0, f'{risco_percent:.1f}%', 
                va='center', ha='center', fontweight='bold', color='white', fontsize=14)
        plt.tight_layout()
        st.pyplot(fig)

# --- PÁGINA: ANÁLISE EM LOTE ---
elif opcao == "📋 Análise em Lote":
    st.subheader("📋 Análise em Lote de Clientes")
    st.write("Envie um arquivo CSV com dados de múltiplos clientes para análise")
    
    # Upload do arquivo
    arquivo_uploaded = st.file_uploader(
        "Escolha um arquivo CSV",
        type=['csv'],
        help="Arquivo deve ter as colunas: tempo_contrato, valor_mensal, reclamacoes"
    )
    
    if arquivo_uploaded is not None:
        # Ler o arquivo
        df_clientes = pd.read_csv(arquivo_uploaded)
        
        # Validar colunas
        colunas_necessarias = ['tempo_contrato', 'valor_mensal', 'reclamacoes']
        if not all(col in df_clientes.columns for col in colunas_necessarias):
            st.error(f"❌ O arquivo deve ter as colunas: {', '.join(colunas_necessarias)}")
            st.stop()
        
        st.success(f"✅ Arquivo carregado com {len(df_clientes)} clientes!")
        
        # Fazer previsões
        with st.spinner('🔮 Processando previsões...'):
            previsoes = modelo.predict(df_clientes[colunas_necessarias])
            probabilidades = modelo.predict_proba(df_clientes[colunas_necessarias])[:, 1]
            
            # Adicionar previsões ao dataframe
            df_clientes['Previsao'] = previsoes
            df_clientes['Probabilidade_Churn_%'] = (probabilidades * 100).round(2)
            
            # Classificar por risco
            def classificar_risco(prob):
                if prob < 30:
                    return "🟢 Baixo Risco"
                elif prob < 70:
                    return "🟡 Médio Risco"
                else:
                    return "🔴 Alto Risco"
            
            df_clientes['Categoria_Risco'] = df_clientes['Probabilidade_Churn_%'].apply(classificar_risco)
        
        # Estatísticas gerais
        st.divider()
        st.subheader("📊 Estatísticas Gerais")
        
        col1, col2, col3, col4 = st.columns(4)
        
        baixo = len(df_clientes[df_clientes['Probabilidade_Churn_%'] < 30])
        medio = len(df_clientes[(df_clientes['Probabilidade_Churn_%'] >= 30) & (df_clientes['Probabilidade_Churn_%'] < 70)])
        alto = len(df_clientes[df_clientes['Probabilidade_Churn_%'] >= 70])
        total = len(df_clientes)
        
        with col1:
            st.metric("Total de Clientes", total)
        with col2:
            st.metric("🟢 Baixo Risco", f"{baixo} ({(baixo/total*100):.1f}%)")
        with col3:
            st.metric("🟡 Médio Risco", f"{medio} ({(medio/total*100):.1f}%)")
        with col4:
            st.metric("🔴 Alto Risco", f"{alto} ({(alto/total*100):.1f}%)")
        
        # Gráfico de distribuição de risco
        st.divider()
        st.subheader("📈 Distribuição de Risco")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 5))
            categorias = ['🟢 Baixo Risco', '🟡 Médio Risco', '🔴 Alto Risco']
            valores = [baixo, medio, alto]
            cores = ['#2ecc71', '#f39c12', '#e74c3c']
            
            wedges, texts, autotexts = ax.pie(valores, labels=categorias, autopct='%1.1f%%', 
                                               colors=cores, startangle=90)
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            ax.set_title('Distribuição de Clientes por Categoria de Risco')
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(df_clientes['Probabilidade_Churn_%'], bins=20, color='#3498db', edgecolor='black')
            ax.axvline(30, color='#2ecc71', linestyle='--', linewidth=2, label='Limite Baixo/Médio')
            ax.axvline(70, color='#e74c3c', linestyle='--', linewidth=2, label='Limite Médio/Alto')
            ax.set_xlabel('Probabilidade de Churn (%)')
            ax.set_ylabel('Número de Clientes')
            ax.set_title('Histograma de Probabilidades')
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
        
        # Tabelas por categoria de risco
        st.divider()
        st.subheader("📋 Clientes Detalhados por Categoria")
        
        # Baixo Risco
        with st.expander("🟢 BAIXO RISCO (Probabilidade < 30%)", expanded=True):
            df_baixo = df_clientes[df_clientes['Probabilidade_Churn_%'] < 30].copy()
            if len(df_baixo) > 0:
                df_display = df_baixo[['tempo_contrato', 'valor_mensal', 'reclamacoes', 'Probabilidade_Churn_%']].copy()
                df_display.columns = ['Tempo Contrato (meses)', 'Valor Mensal (R$)', 'Reclamações', 'Probabilidade Churn (%)']
                
                # Colorir a tabela
                st.success(f"✅ {len(df_baixo)} clientes em baixo risco - Ótimo! Estes clientes têm baixa probabilidade de cancelamento")
                st.dataframe(df_display, use_container_width=True)
            else:
                st.info("Nenhum cliente em baixo risco")
        
        # Médio Risco
        with st.expander("🟡 MÉDIO RISCO (30% ≤ Probabilidade < 70%)", expanded=False):
            df_medio = df_clientes[(df_clientes['Probabilidade_Churn_%'] >= 30) & (df_clientes['Probabilidade_Churn_%'] < 70)].copy()
            if len(df_medio) > 0:
                df_display = df_medio[['tempo_contrato', 'valor_mensal', 'reclamacoes', 'Probabilidade_Churn_%']].copy()
                df_display.columns = ['Tempo Contrato (meses)', 'Valor Mensal (R$)', 'Reclamações', 'Probabilidade Churn (%)']
                
                st.warning(f"⚠️ {len(df_medio)} clientes em médio risco - Recomenda-se atenção! Considere estratégias de retenção")
                st.dataframe(df_display, use_container_width=True)
            else:
                st.info("Nenhum cliente em médio risco")
        
        # Alto Risco
        with st.expander("🔴 ALTO RISCO (Probabilidade ≥ 70%)", expanded=False):
            df_alto = df_clientes[df_clientes['Probabilidade_Churn_%'] >= 70].copy()
            if len(df_alto) > 0:
                df_display = df_alto[['tempo_contrato', 'valor_mensal', 'reclamacoes', 'Probabilidade_Churn_%']].copy()
                df_display.columns = ['Tempo Contrato (meses)', 'Valor Mensal (R$)', 'Reclamações', 'Probabilidade Churn (%)']
                
                st.error(f"🚨 {len(df_alto)} clientes em ALTO RISCO - Ação imediata recomendada! Estes clientes têm alta probabilidade de cancelamento")
                st.dataframe(df_display, use_container_width=True)
            else:
                st.info("Nenhum cliente em alto risco")
        
        # Opção de download
        st.divider()
        st.subheader("💾 Exportar Resultados")
        
        csv = df_clientes.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Baixar Análise Completa (CSV)",
            data=csv,
            file_name=f"analise_churn_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        # Recomendações
        st.divider()
        st.subheader("💡 Recomendações")
        
        recomendacoes = f"""
        **Com base na análise dos {len(df_clientes)} clientes:**
        
        ✅ **Clientes Baixo Risco ({baixo})**
        - Manter relacionamento regular
        - Oferecer programas de fidelidade
        
        ⚠️ **Clientes Médio Risco ({medio})**
        - Implementar check-in regulares
        - Oferecer suporte proativo
        - Considerar descontos ou benefícios extras
        
        🚨 **Clientes Alto Risco ({alto})**
        - Contato URGENTE com equipe de retenção
        - Oferecer soluções personalizadas
        - Investigar razões para alto risco (reclamações, valor do contrato)
        """
        
        st.info(recomendacoes)

# --- PÁGINA: MÉTRICAS DO MODELO ---
elif opcao == "📈 Métricas do Modelo":
    st.subheader("📈 Performance do Modelo")
    
    caminho_matriz = encontrar_arquivo("matriz_confusao_v2.png")
    
    if Path(caminho_matriz).exists():
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Matriz de Confusão**")
            st.image(caminho_matriz, use_container_width=True)
        
        with col2:
            st.info("""
            **Como interpretar:**
            - **Verde (Verdadeiro Negativo)**: Cliente previsto como "Ativo" e realmente está ativo
            - **Vermelho (Falso Positivo)**: Cliente previsto como "Cancelou" mas está ativo
            - **Laranja (Falso Negativo)**: Cliente previsto como "Ativo" mas cancelou
            - **Vermelho Escuro (Verdadeiro Positivo)**: Cliente previsto como "Cancelou" e realmente cancelou
            """)
    
    st.divider()
    
    st.subheader("📊 Métricas de Desempenho")
    metricas_col1, metricas_col2, metricas_col3, metricas_col4 = st.columns(4)
    
    with metricas_col1:
        st.metric("Acurácia", "92%", "Acertos totais")
    
    with metricas_col2:
        st.metric("ROC AUC", "0.725", "Qualidade do modelo")
    
    with metricas_col3:
        st.metric("Precisão (Ativo)", "91%", "Clientes ativos")
    
    with metricas_col4:
        st.metric("Recall (Ativo)", "100%", "Cobertura de ativos")
    
    st.divider()
    
    st.subheader("📋 Relatório Detalhado")
    relatorio = """
    **Classe 0 (Cliente Ativo):**
    - Precisão: 91% - Quando o modelo diz que é ativo, acerta 91% das vezes
    - Recall: 100% - Encontra todos os clientes ativos
    - F1-Score: 0.96
    
    **Classe 1 (Cliente que Cancelou):**
    - Precisão: 100% - Quando prevê cancelamento, sempre acerta
    - Recall: 3% - Mas identifica poucos cancelamentos
    - F1-Score: 0.06
    
    **Validação Cruzada (5-fold):**
    - ROC AUC Médio: 0.680 ± 0.021
    - Modelo é consistente entre diferentes folds
    """
    st.info(relatorio)

# --- Footer ---
st.divider()
st.markdown("""
---
**Desenvolvido com ❤️ usando Streamlit e Scikit-learn**
""")
