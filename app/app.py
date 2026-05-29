import os
import sys

# Correctif anti-crash Windows (OpenMP) — AVANT tout import lourd
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import streamlit as st
from PIL import Image

# Permet d'importer le package src/ depuis app/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import (charger_mlp, predire_fraude,
                       charger_cnn, classer_image,
                       charger_seq2seq, traduire)
from styles import inject_css

# ----------------------------------------------------------
st.set_page_config(page_title="Deep Learning — EMSI", page_icon="🧠",
                   layout="wide", initial_sidebar_state="expanded")
inject_css(st)


# ----------------------------------------------------------
#  Chargement des modèles (mis en cache : une seule fois)
# ----------------------------------------------------------
@st.cache_resource
def _load_mlp():
    return charger_mlp()

@st.cache_resource
def _load_cnn():
    return charger_cnn()

@st.cache_resource
def _load_seq2seq():
    return charger_seq2seq()


# ----------------------------------------------------------
#  Barre latérale
# ----------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧠 Deep Learning")
    st.markdown("**Projet EMSI** — 3 familles de réseaux")
    st.markdown("---")
    st.markdown("- **MLP** · données tabulaires\n"
                "- **CNN** · images\n"
                "- **Seq2Seq** · texte")
    st.markdown("---")
    st.caption("Exécution sur CPU · PyTorch")


# ----------------------------------------------------------
#  En-tête héro
# ----------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>Démonstrateur Deep Learning</h1>
    <p>Trois modèles entraînés — détection de fraude, classification d'images,
    et traduction automatique — réunis dans une seule interface.</p>
</div>
""", unsafe_allow_html=True)

tab_mlp, tab_cnn, tab_seq = st.tabs(
    ["💳  Partie I — MLP", "🖼️  Partie II — CNN", "🌐  Partie III — Seq2Seq"])


# ============================================================
#  ONGLET 1 — MLP (fraude bancaire)
# ============================================================
with tab_mlp:
    st.markdown('<span class="badge">MLP · données tabulaires</span>', unsafe_allow_html=True)
    st.markdown("### Détection de transactions frauduleuses")
    st.markdown("Le modèle reçoit les 30 caractéristiques d'une transaction "
                "et estime la probabilité qu'elle soit frauduleuse.")

    try:
        mlp_model, mlp_scaler = _load_mlp()
        mlp_ok = True
    except Exception as e:
        mlp_ok = False
        st.error(f"Impossible de charger le MLP : {e}")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Entrée de la transaction")
        st.caption("Saisis les 30 valeurs (Time, V1…V28, Amount) séparées par des virgules, "
                   "ou utilise l'exemple pré-rempli.")
        exemple = ("0, -1.36, -0.07, 2.54, 1.38, -0.34, 0.46, 0.24, 0.10, 0.36, "
                   "0.09, -0.55, -0.62, -0.99, -0.31, 1.47, -0.47, 0.21, 0.03, 0.40, "
                   "0.25, -0.02, 0.28, -0.11, 0.07, 0.13, -0.19, 0.13, -0.02, 149.62")
        txt = st.text_area("Valeurs (30 nombres)", value=exemple, height=100)
        go_mlp = st.button("Analyser la transaction", key="btn_mlp")
        st.markdown('</div>', unsafe_allow_html=True)

        if go_mlp and mlp_ok:
            try:
                valeurs = [float(v.strip()) for v in txt.replace("\n", ",").split(",") if v.strip()]
                if len(valeurs) != 30:
                    st.warning(f"Il faut exactement 30 valeurs (tu en as saisi {len(valeurs)}).")
                else:
                    probas, classes = predire_fraude(mlp_model, mlp_scaler, [valeurs])
                    p = float(probas[0])
                    if classes[0] == 1:
                        st.markdown(f'<div class="result result-warn">⚠️ FRAUDE probable '
                                    f'— probabilité {p:.1%}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="result result-ok">✅ Transaction normale '
                                    f'— probabilité de fraude {p:.1%}</div>', unsafe_allow_html=True)
            except ValueError:
                st.warning("Saisie invalide : entre uniquement des nombres séparés par des virgules.")
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Performance (test)")
        st.metric("Recall (fraudes)", "0.99")
        st.metric("Precision", "1.00")
        st.metric("F1-score", "0.99")
        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
#  ONGLET 2 — CNN (images)
# ============================================================
with tab_cnn:
    st.markdown('<span class="badge">CNN · LeNet-5 · images</span>', unsafe_allow_html=True)
    st.markdown("### Classification d'images de vêtements")
    st.markdown("Charge une image ; le réseau la convertit en niveaux de gris 28×28 "
                "et prédit la catégorie parmi 10 classes Fashion-MNIST.")

    try:
        cnn_model = _load_cnn()
        cnn_ok = True
    except Exception as e:
        cnn_ok = False
        st.error(f"Impossible de charger le CNN : {e}")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Image à classer")
        fichier = st.file_uploader("Dépose une image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        go_cnn = st.button("Classer l'image", key="btn_cnn")
        st.markdown('</div>', unsafe_allow_html=True)

        if fichier is not None:
            image = Image.open(fichier)
            st.image(image, caption="Image fournie", width=180)
            if go_cnn and cnn_ok:
                pred, conf, _ = classer_image(cnn_model, image)
                st.markdown(f'<div class="result result-info">🖼️ Catégorie prédite : '
                            f'<b>{pred}</b> — confiance {conf:.0%}</div>', unsafe_allow_html=True)
        elif go_cnn:
            st.warning("Dépose d'abord une image.")
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Performance (test)")
        st.metric("Accuracy", "89.1 %")
        st.metric("Architecture", "LeNet-5")
        st.metric("Classes", "10")
        st.markdown('</div>', unsafe_allow_html=True)
        st.caption("Astuce : une vraie photo de vêtement sur fond clair "
                   "donne de meilleurs résultats.")


# ============================================================
#  ONGLET 3 — Seq2Seq (traduction)
# ============================================================
with tab_seq:
    st.markdown('<span class="badge">Seq2Seq · GRU · traduction</span>', unsafe_allow_html=True)
    st.markdown("### Traduction automatique Anglais → Français")
    st.markdown("Tape une phrase en anglais ; le modèle encodeur-décodeur la traduit, "
                "avec décodage glouton ou beam search.")

    try:
        seq_model, src_vocab, tgt_vocab, inv_tgt = _load_seq2seq()
        seq_ok = True
    except Exception as e:
        seq_ok = False
        st.error(f"Impossible de charger le Seq2Seq : {e}")

    st.markdown('<div class="card">', unsafe_allow_html=True)
    phrase = st.text_input("Phrase anglaise", value="the weather is nice .")
    methode_label = st.radio("Méthode de décodage", ["Glouton", "Beam search (k=3)"],
                             horizontal=True)
    go_seq = st.button("Traduire", key="btn_seq")
    st.markdown('</div>', unsafe_allow_html=True)

    if go_seq and seq_ok:
        methode = "glouton" if methode_label.startswith("Glouton") else "beam"
        traduction = traduire(seq_model, src_vocab, inv_tgt, phrase, methode=methode, beam=3)
        st.markdown(f'<div class="result result-info">🌐 <b>{traduction}</b></div>',
                    unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Perplexité", "25.0")
    col2.metric("BLEU (beam)", "0.14")
    col3.metric("Modèle", "GRU 2 couches")


# ----------------------------------------------------------
st.markdown("---")
st.caption("Projet Deep Learning — EMSI · MLP · CNN · Seq2Seq · Interface Streamlit")