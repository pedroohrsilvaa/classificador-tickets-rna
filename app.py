import joblib
import torch
import streamlit as st
from src.modelo import TicketMLP

st.set_page_config(page_title="Classificador de Tickets - RNA", page_icon="🎫")

@st.cache_resource
def carregar_artefatos():
    prep = joblib.load("modelo/preprocessadores.pkl")
    checkpoint = torch.load("modelo/mlp_tickets.pth", map_location="cpu", weights_only=True)

    modelo = TicketMLP(
        input_dim=checkpoint["input_dim"],
        num_categorias=checkpoint["num_categorias"],
        num_urgencias=checkpoint["num_urgencias"]
    )
    modelo.load_state_dict(checkpoint["state_dict"])
    modelo.eval()
    return modelo, prep["vetorizador"], prep["le_cat"], prep["le_urg"]

st.title("Classificador Automático de Tickets de Suporte")
st.markdown("Protótipo acadêmico utilizando **Vetorização TF-IDF** e **Rede Neural Artificial (MLP)**.")

try:
    modelo, vetorizador, le_cat, le_urg = carregar_artefatos()
except FileNotFoundError:
    st.error("Modelo não encontrado. Execute primeiro: `python -m src.treinar`")
    st.stop()

texto_ticket = st.text_area(
    "Descreva o problema técnico do chamado:",
    placeholder="Ex: O sistema de vendas travou e não consigo emitir notas fiscais para os clientes.",
    height=120
)

if st.button("Classificar Ticket", type="primary"):
    if not texto_ticket.strip():
        st.warning("Digite a descrição de um chamado antes de classificar.")
    else:
        # Vetorizar e converter para tensor
        vetor = vetorizador.transform([texto_ticket]).toarray()
        tensor_entrada = torch.tensor(vetor, dtype=torch.float32)

        with torch.no_grad():
            logits_cat, logits_urg = modelo(tensor_entrada)
            probs_cat = torch.softmax(logits_cat, dim=1)[0]
            probs_urg = torch.softmax(logits_urg, dim=1)[0]

        idx_cat = torch.argmax(probs_cat).item()
        idx_urg = torch.argmax(probs_urg).item()

        categoria_predita = le_cat.inverse_transform([idx_cat])[0]
        urgencia_predita = le_urg.inverse_transform([idx_urg])[0]

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.metric("Categoria Prevista", categoria_predita, f"{probs_cat[idx_cat]*100:.1f}% de confiança")
        with col2:
            st.metric("Nível de Urgência", urgencia_predita, f"{probs_urg[idx_urg]*100:.1f}% de confiança")

        # Mostrar distribuição de probabilidades
        with st.expander("Ver distribuição completa de probabilidades"):
            st.write("**Categorias:**", {c: f"{p*100:.1f}%" for c, p in zip(le_cat.classes_, probs_cat)})
            st.write("**Urgências:**", {u: f"{p*100:.1f}%" for u, p in zip(le_urg.classes_, probs_urg)})