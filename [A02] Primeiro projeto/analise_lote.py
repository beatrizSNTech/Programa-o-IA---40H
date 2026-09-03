import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

st.set_page_config(page_title="Análise em Lote de Churn", page_icon="📋", layout="wide")

st.title("📋 Análise em Lote de Clientes")
st.write("**Envie um arquivo CSV com dados de múltiplos clientes para análise de risco de churn**")

# Função para encontrar arquivo
def encontrar_arquivo(nome_arquivo):
    """Procura por um arquivo em múltiplos locais possíveis"""
    caminhos_possiveis = [
        Path(nome_arquivo),
        Path("./") / nome_arquivo,
        Path(__file__).parent / nome_arquivo,
    ]
    
    for caminho in caminhos_possiveis:
        if caminho.exists():
            return str(caminho)
    
    return nome_arquivo

# Carregar modelo
try:
    caminho_modelo = encontrar_arquivo("modelo_churn_v1.pkl")
    modelo = joblib.load(caminho_modelo)
    st.success("✅ Modelo carregado com sucesso!")
except Exception as e:
    st.error(f"❌ Erro ao carregar modelo: {e}")
    st.stop()

# Upload de arquivo
st.divider()
st.subheader("📁 Fazer Upload do Arquivo")

arquivo = st.file_uploader(
    "Escolha um arquivo CSV",
    type=['csv'],
    help="Arquivo deve conter as colunas: tempo_contrato, valor_mensal, reclamacoes"
)

if arquivo is not None:
    try:
        # Ler arquivo
        df = pd.read_csv(arquivo)
        st.success(f"✅ Arquivo carregado com {len(df)} clientes!")
        
        # Validar colunas
        colunas_necessarias = ['tempo_contrato', 'valor_mensal', 'reclamacoes']
        if not all(col in df.columns for col in colunas_necessarias):
            st.error(f"❌ Colunas obrigatórias faltando! Necessário: {', '.join(colunas_necessarias)}")
            st.info("Colunas encontradas no arquivo:")
            st.write(df.columns.tolist())
            st.stop()
        
        # Fazer previsões
        st.info("🔮 Processando previsões...")
        previsoes = modelo.predict(df[colunas_necessarias])
        probabilidades = modelo.predict_proba(df[colunas_necessarias])[:, 1]
        
        # Adicionar resultados ao dataframe
        df['Probabilidade_Churn_%'] = (probabilidades * 100).round(2)
        df['Categoria'] = df['Probabilidade_Churn_%'].apply(
            lambda x: '🟢 Baixo Risco' if x < 30 else '🟡 Médio Risco' if x < 70 else '🔴 Alto Risco'
        )
        
        st.divider()
        st.subheader("📊 Resultados da Análise")
        
        # Estatísticas
        baixo = len(df[df['Probabilidade_Churn_%'] < 30])
        medio = len(df[(df['Probabilidade_Churn_%'] >= 30) & (df['Probabilidade_Churn_%'] < 70)])
        alto = len(df[df['Probabilidade_Churn_%'] >= 70])
        total = len(df)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total", total)
        col2.metric("🟢 Baixo Risco", f"{baixo} ({baixo/total*100:.1f}%)")
        col3.metric("🟡 Médio Risco", f"{medio} ({medio/total*100:.1f}%)")
        col4.metric("🔴 Alto Risco", f"{alto} ({alto/total*100:.1f}%)")
        
        # Gráficos
        st.divider()
        st.subheader("📈 Visualizações")
        
        col1, col2 = st.columns(2)
        
        # Gráfico de Pizza
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            categorias = ['🟢 Baixo', '🟡 Médio', '🔴 Alto']
            valores = [baixo, medio, alto]
            cores = ['#2ecc71', '#f39c12', '#e74c3c']
            wedges, texts, autotexts = ax.pie(valores, labels=categorias, autopct='%1.1f%%',
                                               colors=cores, startangle=90)
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            ax.set_title('Distribuição de Risco')
            plt.tight_layout()
            st.pyplot(fig)
        
        # Histograma
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df['Probabilidade_Churn_%'], bins=15, color='#3498db', edgecolor='black')
            ax.axvline(30, color='#2ecc71', linestyle='--', linewidth=2, label='Limite Baixo/Médio')
            ax.axvline(70, color='#e74c3c', linestyle='--', linewidth=2, label='Limite Médio/Alto')
            ax.set_xlabel('Probabilidade de Churn (%)')
            ax.set_ylabel('Número de Clientes')
            ax.set_title('Distribuição de Probabilidades')
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
        
        # Tabelas por categoria
        st.divider()
        st.subheader("📋 Clientes por Categoria")
        
        # Baixo Risco
        with st.expander("🟢 BAIXO RISCO (< 30%)", expanded=True):
            df_baixo = df[df['Probabilidade_Churn_%'] < 30][['tempo_contrato', 'valor_mensal', 'reclamacoes', 'Probabilidade_Churn_%']]
            if len(df_baixo) > 0:
                st.success(f"✅ {len(df_baixo)} clientes em baixo risco")
                st.dataframe(df_baixo, use_container_width=True)
            else:
                st.info("Nenhum cliente nesta categoria")
        
        # Médio Risco
        with st.expander("🟡 MÉDIO RISCO (30-70%)", expanded=False):
            df_medio = df[(df['Probabilidade_Churn_%'] >= 30) & (df['Probabilidade_Churn_%'] < 70)][['tempo_contrato', 'valor_mensal', 'reclamacoes', 'Probabilidade_Churn_%']]
            if len(df_medio) > 0:
                st.warning(f"⚠️ {len(df_medio)} clientes em médio risco")
                st.dataframe(df_medio, use_container_width=True)
            else:
                st.info("Nenhum cliente nesta categoria")
        
        # Alto Risco
        with st.expander("🔴 ALTO RISCO (>= 70%)", expanded=False):
            df_alto = df[df['Probabilidade_Churn_%'] >= 70][['tempo_contrato', 'valor_mensal', 'reclamacoes', 'Probabilidade_Churn_%']]
            if len(df_alto) > 0:
                st.error(f"🚨 {len(df_alto)} clientes em ALTO RISCO")
                st.dataframe(df_alto, use_container_width=True)
            else:
                st.info("Nenhum cliente nesta categoria")
        
        # Download
        st.divider()
        st.subheader("💾 Exportar Resultados")
        
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Baixar Análise Completa (CSV)",
            data=csv,
            file_name="analise_churn.csv",
            mime="text/csv",
            use_container_width=True
        )
        
    except Exception as e:
        st.error(f"❌ Erro ao processar arquivo: {e}")
        st.exception(e)
else:
    st.info("👈 Clique no botão acima para fazer upload de um arquivo CSV")
    st.write("**Formato esperado:**")
    st.code("tempo_contrato,valor_mensal,reclamacoes\n48,50,0\n36,60,1\n12,45,3")
