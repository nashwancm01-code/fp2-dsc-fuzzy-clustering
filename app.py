import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# 1. KONFIGURASI HALAMAN STREAMLIT
st.set_page_config(
    page_title="FCM Clustering - UCI Heart Disease",
    layout="wide"
)

# 2. ALGORITMA FUZZY C-MEANS (FROM SCRATCH)
class FuzzyCMeans:
    def __init__(self, c=3, m=2.0, tolerance=0.01, max_iter=100, seed=42):
        self.c = c                  # Jumlah cluster (c)
        self.m = m                  # Fuzzy weight / fuzziness (m')
        self.tolerance = tolerance  # Batas error berhenti
        self.max_iter = max_iter    # Batas maksimum iterasi agar tidak infinite loop
        self.seed = seed            # Random seed agar hasil bisa direproduksi

        self.u = None               # Matriks keanggotaan U (ukuran c x n)
        self.v = None               # Pusat cluster / centroid v (ukuran c x 2)
        self.error_history = []     # Menyimpan nilai error tiap iterasi

    def _init_u(self, n_dat):
        """Langkah 1: Inisialisasi matriks U secara acak (tiap kolom berjumlah 1)."""
        np.random.seed(self.seed)
        u = np.random.rand(self.c, n_dat)
        # Normalisasi tiap kolom supaya total keanggotaan 1 data di semua cluster = 1
        for k in range(n_dat):
            col_sum = sum(u[i][k] for i in range(self.c))
            for i in range(self.c):
                u[i][k] = u[i][k] / col_sum
        return u

    def _power_matrix(self, u):
        """Memangkatkan setiap elemen matriks U dengan bobot m' (seperti fungsi power() di PPT)."""
        return [[val ** self.m for val in row] for row in u]

    def _calculate_centers(self, u, dat):
        """Langkah 2: Menghitung vektor pusat cluster (v)."""
        n_dat = len(dat)
        n_dim = len(dat[0])
        u_pow = self._power_matrix(u)

        v = [[0.0 for _ in range(n_dim)] for _ in range(self.c)]
        for i in range(self.c):
            den = sum(u_pow[i][k] for k in range(n_dat))  # Penyebut: sum(u_ik ^ m')
            for j in range(n_dim):
                num = sum(u_pow[i][k] * dat[k][j] for k in range(n_dat))  # Pembilang
                v[i][j] = num / den if den != 0 else 0.0
        return v

    def _calculate_distances(self, dat, v):
        """Langkah 3a: Menghitung jarak Euclidean (d) tiap data ke tiap centroid."""
        n_dat = len(dat)
        n_dim = len(dat[0])
        d = [[0.0 for _ in range(n_dat)] for _ in range(self.c)]

        for i in range(self.c):
            for k in range(n_dat):
                sq_sum = 0.0
                for j in range(n_dim):
                    sq_sum += (dat[k][j] - v[i][j]) ** 2
                d[i][k] = math.sqrt(sq_sum)
        return d

    def _update_u(self, d, n_dat):
        """Langkah 3b: Memperbarui matriks keanggotaan U berdasarkan jarak d."""
        u_new = [[0.0 for _ in range(n_dat)] for _ in range(self.c)]
        exponent = 2.0 / (self.m - 1.0)

        for k in range(n_dat):
            # Cek jika ada data yang tepat berada di titik centroid (jarak = 0)
            zero_idx = [i for i in range(self.c) if d[i][k] == 0]
            if zero_idx:
                for i in range(self.c):
                    u_new[i][k] = 1.0 if i == zero_idx[0] else 0.0
            else:
                for i in range(self.c):
                    denom_sum = 0.0
                    for j in range(self.c):
                        denom_sum += (d[i][k] / d[j][k]) ** exponent
                    u_new[i][k] = 1.0 / denom_sum
        return u_new

    def _calculate_error(self, u_new, u_old):
        """Langkah 4: Menghitung selisih terbesar ||U(r+1) - U(r)||."""
        max_diff = 0.0
        for i in range(len(u_new)):
            for k in range(len(u_new[0])):
                diff = abs(u_new[i][k] - u_old[i][k])
                if diff > max_diff:
                    max_diff = diff
        return max_diff

    def fit(self, data_2d):
        """Menjalankan seluruh siklus iterasi FCM sampai konvergen."""
        n_dat = len(data_2d)
        self.u = self._init_u(n_dat)
        self.error_history = []

        for _ in range(self.max_iter):
            u_last = [row[:] for row in self.u]           # Simpan U sebelumnya
            self.v = self._calculate_centers(self.u, data_2d)
            d = self._calculate_distances(data_2d, self.v)
            self.u = self._update_u(d, n_dat)

            err = self._calculate_error(self.u, u_last)
            self.error_history.append(err)

            if err <= self.tolerance:
                break

        # Urutkan label cluster berdasarkan posisi sumbu X centroid agar rapi & konsisten
        order = sorted(range(self.c), key=lambda idx: self.v[idx][0])
        self.v = [self.v[i] for i in order]
        self.u = [self.u[i] for i in order]

        # Tentukan label cluster dominan (nilai keanggotaan tertinggi) untuk plotting
        labels = []
        for k in range(n_dat):
            col = [self.u[i][k] for i in range(self.c)]
            labels.append(col.index(max(col)))

        return np.array(labels), np.array(self.v), np.array(self.u)


# 3. FUNGSI LOAD DATASET UCI HEART DISEASE
COLUMNS = [
    "Age", "Sex", "CP", "Trestbps", "Chol", "FBS", "RestECG",
    "Thalach", "Exang", "OldPeak", "Slope", "CA", "Thal", "Target"
]

@st.cache_data
def load_uci_heart_disease():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    df = pd.read_csv(url, names=COLUMNS, na_values="?")
    return df


# 4. ANTARMUKA PENGGUNA (STREAMLIT UI)
st.title("Fuzzy C-Means (FCM) Clustering")

# --- SIDEBAR KONTROL ---
with st.sidebar:
    st.header("Pengaturan Parameter")

    data_source = st.radio("Sumber Dataset", ["Otomatis (UCI Repository)", "Upload CSV / DATA Sendiri"])
    uploaded_file = None
    if data_source == "Upload CSV / DATA Sendiri":
        uploaded_file = st.file_uploader("Upload file .csv / .data", type=["csv", "data"])

    st.divider()
    st.subheader("Parameter FCM")
    c_val = st.slider("Jumlah Cluster (c)", min_value=2, max_value=6, value=3)
    m_val = st.slider("Fuzzy Weight (m')", min_value=1.1, max_value=5.0, value=2.0, step=0.1)
    tol_val = st.select_slider(
        "Toleransi Error (ε)",
        options=[0.1, 0.05, 0.01, 0.005, 0.001, 0.0001],
        value=0.01
    )
    max_iter_val = st.number_input("Maksimum Iterasi", min_value=10, max_value=500, value=100, step=10)
    seed_val = st.number_input("Random Seed", min_value=0, max_value=999, value=42)

    st.divider()
    use_norm = st.checkbox(
        "Normalisasi Min-Max (0 - 1)",
        value=False,
        help="Matikan opsi ini agar tampilan dan pembagian cluster sama persis dengan contoh di slide/screenshot dosen."
    )

# --- LOAD DATA ---
try:
    if data_source == "Otomatis (UCI Repository)":
        df = load_uci_heart_disease()
    elif uploaded_file is not None:
        df = pd.read_csv(uploaded_file, na_values="?")
        # Jika baris pertama ternyata angka (tidak ada header), baca ulang pakai COLUMNS
        if all(col.replace(".", "", 1).isdigit() for col in df.columns):
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, names=COLUMNS, na_values="?")
    else:
        st.info("Silakan upload file `.csv` atau `.data` di sidebar, atau pilih sumber **Otomatis (UCI Repository)**.")
        st.stop()
except Exception as e:
    st.error(f"Gagal memuat dataset: {e}")
    st.stop()

# Pilih 2 fitur numerik untuk clustering 2D
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
default_x = numeric_cols.index("Thalach") if "Thalach" in numeric_cols else 0
default_y = numeric_cols.index("OldPeak") if "OldPeak" in numeric_cols else min(1, len(numeric_cols) - 1)

col_f1, col_f2 = st.columns(2)
with col_f1:
    feat_x = st.selectbox("Pilih Fitur Sumbu X", numeric_cols, index=default_x)
with col_f2:
    feat_y = st.selectbox("Pilih Fitur Sumbu Y", numeric_cols, index=default_y)

# Bersihkan missing value khusus pada 2 fitur terpilih
clean_df = df[[feat_x, feat_y]].dropna().reset_index(drop=True)
raw_data = clean_df.values.tolist()

# Opsional: Normalisasi manual jika dicentang
if use_norm:
    x_vals = [row[0] for row in raw_data]
    y_vals = [row[1] for row in raw_data]
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    process_data = [
        [
            (row[0] - x_min) / (x_max - x_min) if x_max != x_min else 0.0,
            (row[1] - y_min) / (y_max - y_min) if y_max != y_min else 0.0
        ]
        for row in raw_data
    ]
else:
    process_data = raw_data

# --- JALANKAN FCM ---
fcm = FuzzyCMeans(c=c_val, m=m_val, tolerance=tol_val, max_iter=max_iter_val, seed=seed_val)
labels, centroids, u_matrix = fcm.fit(process_data)

# Jika dinormalisasi, kembalikan koordinat centroid ke skala asli untuk plotting
if use_norm:
    plot_centroids = np.array([
        [c[0] * (x_max - x_min) + x_min, c[1] * (y_max - y_min) + y_min]
        for c in centroids
    ])
else:
    plot_centroids = centroids

# --- RINGKASAN METRIK ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Data Valid", f"{len(clean_df)} pasien")
m2.metric("Jumlah Cluster (c)", c_val)
m3.metric("Konvergen di Iterasi", len(fcm.error_history))
m4.metric("Error Terakhir", f"{fcm.error_history[-1]:.5f}")

# --- TABS KONTEN ---
tab1, tab2, tab3 = st.tabs(["📊 Visualisasi Cluster", "📋 Matriks Keanggotaan (U) & Centroid", "🗂️ Dataset"])

with tab1:
    # Palet warna agar konsisten dengan contoh (merah, oranye, hijau, dst.)
    palette = ["#E61919", "#F5A623", "#1A8A24", "#1F77B4", "#9467BD", "#17BECF"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot Kiri: Data Mentah
    axes[0].scatter(clean_df[feat_x], clean_df[feat_y], color="#1f77b4", s=28, alpha=0.85)
    axes[0].set_title("Data", fontsize=13, fontweight="bold")
    axes[0].set_xlabel(feat_x)
    axes[0].set_ylabel(feat_y)
    axes[0].grid(True, linestyle="-", alpha=0.4)

    # Plot Kanan: Hasil FCM Clustering
    for i in range(c_val):
        pts = clean_df[labels == i]
        color = palette[i % len(palette)]
        axes[1].scatter(
            pts[feat_x], pts[feat_y],
            color=color, label=f"Cluster {i}", s=28, alpha=0.85
        )
        # Tanda X sebagai pusat cluster (centroid)
        axes[1].scatter(
            plot_centroids[i, 0], plot_centroids[i, 1],
            color=color, marker="X", s=140, edgecolors="black", linewidths=1.2
        )

    axes[1].set_title("FCM Clustering", fontsize=13, fontweight="bold")
    axes[1].set_xlabel(feat_x)
    axes[1].set_ylabel(feat_y)
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle="-", alpha=0.4)

    plt.tight_layout()
    st.pyplot(fig)

    # Grafik Konvergensi Error
    with st.expander("Lihat Grafik Konvergensi Error per Iterasi"):
        fig_err, ax_err = plt.subplots(figsize=(8, 3))
        ax_err.plot(range(1, len(fcm.error_history) + 1), fcm.error_history, marker="o", markersize=4, color="#E61919")
        ax_err.axhline(y=tol_val, color="gray", linestyle="--", label=f"Toleransi ({tol_val})")
        ax_err.set_title("Perubahan Error ||U(r+1) - U(r)|| tiap Iterasi")
        ax_err.set_xlabel("Iterasi ke-")
        ax_err.set_ylabel("Error")
        ax_err.legend()
        ax_err.grid(True, alpha=0.4)
        st.pyplot(fig_err)

with tab2:
    st.subheader("Pusat Cluster (Centroid $v$)")
    centroid_df = pd.DataFrame(plot_centroids, columns=[feat_x, feat_y])
    centroid_df.insert(0, "Cluster", [f"Cluster {i}" for i in range(c_val)])
    centroid_df["Jumlah Anggota Dominan"] = [int(np.sum(labels == i)) for i in range(c_val)]
    st.dataframe(centroid_df, use_container_width=True, hide_index=True)

    st.subheader("Derajat Keanggotaan Tiap Data (Matriks $U^T$)")
    st.caption("Setiap baris menunjukkan probabilitas/derajat keanggotaan satu pasien terhadap masing-masing cluster (total per baris = 1.0).")
    u_df = clean_df.copy()
    for i in range(c_val):
        u_df[f"μ Cluster {i}"] = np.round(u_matrix[i], 4)
    u_df["Cluster Dominan"] = [f"Cluster {lbl}" for lbl in labels]
    st.dataframe(u_df, use_container_width=True)

with tab3:
    st.subheader("📖 Kamus Fitur Dataset UCI Heart Disease")
    st.caption("Fitur bertipe **Kontinu** paling cocok digunakan untuk Fuzzy C-Means karena sebaran angkanya luas.")

    kamus_data = [
        {"Fitur": "Age", "Arti": "Usia pasien", "Tipe": "Kontinu", "Keterangan Nilai / Kode": "Dalam tahun"},
        {"Fitur": "Trestbps", "Arti": "Tekanan darah istirahat", "Tipe": "Kontinu", "Keterangan Nilai / Kode": "Dalam mm Hg"},
        {"Fitur": "Chol", "Arti": "Kadar kolesterol serum", "Tipe": "Kontinu", "Keterangan Nilai / Kode": "Dalam mg/dl"},
        {"Fitur": "Thalach", "Arti": "Detak jantung maksimum", "Tipe": "Kontinu", "Keterangan Nilai / Kode": "Detak per menit (bpm)"},
        {"Fitur": "OldPeak", "Arti": "Depresi ST akibat olahraga", "Tipe": "Kontinu", "Keterangan Nilai / Kode": "Nilai EKG (skala 0 – 6.2)"},
        {"Fitur": "Sex", "Arti": "Jenis kelamin", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "1 = Laki-laki, 0 = Perempuan"},
        {"Fitur": "CP", "Arti": "Tipe nyeri dada (Chest Pain)", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "1–4 (tingkatan tipe nyeri)"},
        {"Fitur": "FBS", "Arti": "Gula darah puasa > 120 mg/dl", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "1 = Ya, 0 = Tidak"},
        {"Fitur": "RestECG", "Arti": "Hasil EKG saat istirahat", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "0 = Normal, 1–2 = Ada kelainan"},
        {"Fitur": "Exang", "Arti": "Nyeri dada saat olahraga", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "1 = Ya, 0 = Tidak"},
        {"Fitur": "Slope", "Arti": "Kemiringan segmen ST", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "1 = Naik, 2 = Datar, 3 = Turun"},
        {"Fitur": "CA", "Arti": "Jumlah pembuluh darah utama", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "0 – 3"},
        {"Fitur": "Thal", "Arti": "Kondisi Thalassemia", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "3 = Normal, 6 = Cacat tetap, 7 = Reversibel"},
        {"Fitur": "Target", "Arti": "Diagnosis penyakit jantung", "Tipe": "Kategorikal", "Keterangan Nilai / Kode": "0 = Sehat, 1–4 = Ada indikasi"},
    ]
    st.dataframe(pd.DataFrame(kamus_data), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🗂️ Preview Dataset Mentah")
    st.dataframe(df, use_container_width=True)
