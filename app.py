import streamlit as st
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import matplotlib.pyplot as plt
import pandas as pd

# Configurazioni NLTK
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('punkt_tab')

def process_text(text, language):
    """Pulisce il testo e filtra le stop words in base alla lingua scelta."""
    words = word_tokenize(text)
    # Filtro: solo caratteri alfabetici e minuscolo
    words = [word.lower() for word in words if word.isalpha()]
    
    # Caricamento dinamico delle stop words in base alla scelta dell'utente
    stop_words = set(stopwords.words(language))
    words = [word for word in words if word not in stop_words]
    return words

def get_frequencies(words, top_n):
    """Calcola la distribuzione di frequenza."""
    freq_dist = nltk.FreqDist(words)
    return freq_dist.most_common(top_n)

def plot_data(most_common):
    """Genera il grafico a barre con etichette a 90°."""
    words, counts = zip(*most_common)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(words, counts, color='forestgreen')
    plt.xticks(rotation=90)
    ax.set_xlabel('Parole')
    ax.set_ylabel('Frequenza')
    ax.set_title(f'Top {len(words)} parole più frequenti')
    return fig

def main():
    st.set_page_config(page_title="Analizzatore Multilingua", layout="centered")
    download_nltk_data()

    st.title("📊 Analisi Frequenze Testuali")

    # --- SIDEBAR: CONTROLLI GRAFICI ---
    st.sidebar.header("Impostazioni")
    
    # 1. Scelta della lingua
    lingue_disponibili = {
        'Inglese': 'english',
        'Italiano': 'italian',
        'Spagnolo': 'spanish',
        'Francese': 'french',
        'Tedesco': 'german'
    }
    lingua_selezionata = st.sidebar.selectbox(
        "Seleziona la lingua del testo:",
        options=list(lingue_disponibili.keys())
    )
    lang_code = lingue_disponibili[lingua_selezionata]

    # 2. Numero di parole
    num_words = st.sidebar.slider("Parole da mostrare", 5, 50, 20)

    # --- CARICAMENTO FILE ---
    uploaded_file = st.file_uploader("Carica un file .txt", type="txt")

    if uploaded_file:
        text_content = uploaded_file.getvalue().decode("utf-8")
        
        with st.spinner(f'Analisi in corso ({lingua_selezionata})...'):
            # Passiamo la lingua scelta alla funzione di elaborazione
            processed_words = process_text(text_content, lang_code)
            common_data = get_frequencies(processed_words, num_words)

        if common_data:
            # Visualizzazione Grafico
            st.subheader(f"Grafico delle Frequenze ({lingua_selezionata})")
            fig = plot_data(common_data)
            st.pyplot(fig)

            st.divider()

            # Visualizzazione Tabella
            st.subheader("Dettaglio Frequenze")
            df_freq = pd.DataFrame(common_data, columns=['Parola', 'Conteggio'])
            st.dataframe(df_freq, use_container_width=True)
            
        else:
            st.error("Risultati insufficienti per questa lingua. Prova a cambiare file o lingua.")

if __name__ == "__main__":
    main()