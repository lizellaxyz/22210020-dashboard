import streamlit as st
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

# Konfigurasi halaman
st.set_page_config(
    page_title="Analisis Sentimen Politik Uang",
    page_icon="icon.png",
    layout="wide"
)

# CSS untuk latar putih pada elemen tabel, gambar, grafik, dan border radius
st.markdown("""
<style>
    /* Background utama - hitam kebiruan dengan semburat oranye */
    .stApp {
        background: linear-gradient(135deg, #0b0b1a 0%, #1a1a3e 50%, #2d1b2e 100%);
    }

    /* ========== SIDEBAR (Navigasi) dengan aksen oranye ========== */
    @media (min-width: 768px) {
        section[data-testid="stSidebar"] {
            left: auto !important;
            right: 0 !important;
            width: 280px !important;
            background: rgba(10, 10, 20, 0.92) !important;
            backdrop-filter: blur(12px);
            border-left: 2px solid #FF8C42 !important;
            border-right: none !important;
        }
        .main > div {
            padding-right: 300px;
        }
    }
    @media (max-width: 768px) {
        section[data-testid="stSidebar"] {
            position: relative;
            width: 100% !important;
            left: 0 !important;
            right: 0 !important;
            background: rgba(10, 10, 20, 0.95) !important;
            border-left: none;
            border-bottom: 2px solid #FF8C42 !important;
            margin-bottom: 1rem;
        }
        .main > div {
            padding-right: 0 !important;
        }
        .stRadio > div {
            flex-direction: row !important;
            flex-wrap: wrap;
            justify-content: center;
            gap: 1rem;
        }
        .main-title {
            font-size: 1.8rem !important;
        }
    }

    /* ========== RADIO BUTTON (menu navigasi) ========== */
    .stRadio > div {
        flex-direction: column;
        gap: 0.8rem;
    }
    .stRadio label span:first-child {
        display: none;
    }
    .stRadio label {
        color: #F0F0F0 !important;
        font-size: 1rem;
        padding: 0.5rem 0.8rem;
        transition: 0.2s;
        font-weight: 500;
    }
    .stRadio label:hover {
        color: #FF8C42 !important;
        background: rgba(255, 140, 66, 0.1);
        border-radius: 0px;
    }
    .stRadio [aria-checked="true"] {
        background: rgba(255, 140, 66, 0.15) !important;
        border-left: 3px solid #FF8C42 !important;
        color: #FF8C42 !important;
    }

    /* ========== JUDUL UTAMA (tanpa outline lengkung, warna putih) ========== */
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #FFFFFF;  /* putih bersih */
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #FF8C42;  /* oranye terang untuk subjudul */
        margin-bottom: 2rem;
    }

    /* ========== METRIC CARDS (tanpa border-radius, latar putih transparan) ========== */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background: rgba(255,255,255,0.85);
        backdrop-filter: blur(4px);
        border-radius: 0px;      /* TIDAK MELENGKUNG */
        padding: 1.2rem;
        box-shadow: 0 8px 20px rgba(0,0,0,0.05);
        transition: transform 0.2s;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.5);
    }
    .metric-card:hover {
        transform: translateY(-5px);
        background: white;
    }
    .metric-card h3 {
        font-size: 0.9rem;
        color: #4a5568;
        margin-bottom: 0.5rem;
    }
    .metric-card .value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #1a365d;
    }
    .metric-card .sub {
        font-size: 0.7rem;
        color: #718096;
    }

    /* ========== WHITE CARD (container putih untuk gambar/tabel) ========== */
    .white-card {
        background: linear-gradient(135deg, #FFF8E7 0%, #FFEFD6 50%, #FFE4C4 100%);
        border-radius: 0px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }

    /* ========== TABEL STREAMLIT ========== */
    .stDataFrame {
        background-color: white;
        border-radius: 0px;
        overflow: hidden;
    }

    /* ========== GAMBAR ========== */
    .image-rounded {
        border-radius: 0px;
        overflow: hidden;
        background-color: white;
        padding: 0.5rem;
    }

    /* ========== PLOTLY CHART ========== */
    .stPlotlyChart {
        background-color: white;
        border-radius: 0px;
        padding: 0.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# Load data dan gambar
@st.cache_resource
def load_data_and_images():
    df = pd.read_csv("dataset_preprocessed.csv")
    conf_img = Image.open("confusion_matrix.png")
    roc_img = Image.open("roc_curve_final.png")
    pie_img = Image.open("label_pie_chart.png")
    return df, conf_img, roc_img, pie_img

df, conf_img, roc_img, pie_img = load_data_and_images()

total_data = len(df)
pro_count = (df['label'] == 0).sum()
anti_count = (df['label'] == 1).sum()
pro_pct = pro_count / total_data * 100
anti_pct = anti_count / total_data * 100

# Metrik dari artikel (hardcoded)
svm_metrics = {"Akurasi": 77.59, "Precision": 85.71, "Recall": 43.90, "F1": 0.5806, "AUC": 0.8410}
nb_metrics = {"Akurasi": 79.31, "Precision": 70.73, "Recall": 70.73, "F1": 0.7073, "AUC": 0.8387}
nb_ci = "[0.5909 - 0.8156]"
svm_ci = "[0.4286 - 0.7222]"
p_value = 0.8326

# Sidebar navigasi
st.markdown("---")
with st.sidebar:
    st.markdown("<h2 style='text-align:left;'>Welcome !</h2>", unsafe_allow_html=True)
    st.markdown('<div class="subtitle">| Selamat datang di Dashboard – Perbandingan SVM dan Naïve Bayes</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<h2 style='text-align:center;'>Navigasi</h2>", unsafe_allow_html=True)
    menu = st.radio("", ["Beranda", "Tentang"], label_visibility="collapsed")

def add_metric_card(title, value, unit="", delta=None):
    delta_html = f'<div class="sub">{delta}</div>' if delta else ""
    return f"""
    <div class="metric-card">
        <h3>{title}</h3>
        <div class="value">{value}{unit}</div>
        {delta_html}
    </div>
    """

# ======================= BERANDA =======================
if menu == "Beranda":
    st.markdown('<div class="main-title">Analisis Sentimen Politik Uang</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Perbandingan SVM vs Naïve Bayes</div>', unsafe_allow_html=True)

    # Grid metrik (sudah putih)
    st.markdown(f"""
    <div class="metric-grid">
        {add_metric_card("Pro Money Politics",  f"{pro_pct:.1f}%")}
        {add_metric_card("Anti Money Politics", f"{anti_pct:.1f}%")}
    """, unsafe_allow_html=True)

    st.markdown("---")
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Distribusi Sentimen")
        # Bungkus gambar dengan div white-card
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        st.image(pie_img, use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col_right:
        st.subheader("Perbandingan Performa")
        metrics_compare = pd.DataFrame({
            'Metrik': ['Akurasi', 'Precision', 'Recall', 'F1-Score'],
            'SVM (%)': [svm_metrics['Akurasi'], svm_metrics['Precision'], svm_metrics['Recall'], svm_metrics['F1']*100],
            'Naïve Bayes (%)': [nb_metrics['Akurasi'], nb_metrics['Precision'], nb_metrics['Recall'], nb_metrics['F1']*100]
        })
        # Plotly dengan background putih
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        fig_bar = px.bar(metrics_compare.melt(id_vars='Metrik', var_name='Model', value_name='Nilai'),
                         x='Metrik', y='Nilai', color='Model', barmode='group',
                         color_discrete_map={'SVM (%)':"#ff0000", 'Naïve Bayes (%)':"#0099ff"})
        fig_bar.update_layout(yaxis_title='Nilai (%)', template='plotly_white', height=400,
                             paper_bgcolor='gray', plot_bgcolor='white')
        st.plotly_chart(fig_bar, use_container_width=True)


    with st.expander("Lihat Sampel Data"):
        # Tabel dengan background putih dan border radius
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        st.dataframe(df[['clean_text','label']].head(10).rename(columns={'clean_text':'Teks', 'label':'Label (0=Pro,1=Anti)'}), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.subheader("Confusion Matrix (SVM dan Naïve Bayes)")
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.image(conf_img, use_column_width=True, caption="Confusion Matrix: Kiri = SVM, Kanan = Naïve Bayes")
    st.markdown('</div>', unsafe_allow_html=True)

    st.subheader("ROC Curve (SVM vs Naïve Bayes)")
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.image(roc_img, use_column_width=True, caption=f"ROC: SVM AUC={svm_metrics['AUC']} | NB AUC={nb_metrics['AUC']}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.info(f"""
    **Uji Statistik:**  
    - Paired t-test pada 10-fold cross-validation menghasilkan p-value = {p_value} → tidak ada perbedaan signifikan.  
    - Bootstrap 95% Confidence Interval untuk F1-score:  
      &nbsp;&nbsp; Naïve Bayes: {nb_ci}  
      &nbsp;&nbsp; SVM: {svm_ci}  
    - Naïve Bayes memiliki interval yang lebih sempit (lebih stabil).
    """)

# ======================= TENTANG =======================
else:
    st.markdown('<div class="main-title">Tentang Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Metodologi & Hasil Penelitian</div>', unsafe_allow_html=True)

    col_desc, col_info = st.columns([2,1])
    with col_desc:
        st.markdown("""
        **Dashboard ini** menyajikan perbandingan **SVM** dan **Naïve Bayes** untuk analisis sentimen politik uang pada Pemilu 2024.

        **Sumber Data:**
        - 1.280 tweet (X) kata kunci "politik uang" (Jan 2023 - Mei 2025).
        - Preprocessing & pelabelan manual (Cohen's Kappa = 0.9493).
        - 384 tweet digunakan, 64.3% Pro, 35.7% Anti.

        **Metode:**
        - TF-IDF, SMOTE, hyperparameter tuning (GridSearchCV), 10-fold CV.
        - Evaluasi: confusion matrix, ROC-AUC, paired t-test, bootstrap CI.

        **Hasil Utama:**
        - Naïve Bayes (α=0.1): Akurasi 79.31%, Recall 70.73%, F1 0.7073.
        - SVM (C=1, RBF): Akurasi 77.59%, Precision 85.71%, Recall 43.90%, F1 0.5806.
        - Perbedaan tidak signifikan (p=0.8326), NB lebih stabil (Bootstrap CI lebih sempit).
        """)
    with col_info:
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        st.image(pie_img, use_column_width=True, caption="Distribusi Label")
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown("<center style='font-size:12px; color:#718096;'>Dashboard Analisis Sentimen Politik Uang Pemilu 2024 | Olgraciella Elizabeth Manitik 22210020</center>", unsafe_allow_html=True)