import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error,
    confusion_matrix, classification_report, ConfusionMatrixDisplay,
)

sns.set_style("whitegrid")
FILE_DEFAULT = ["data.xlsx", "data.csv"]  # kalau ada di folder yang sama, dibaca otomatis

st.set_page_config(page_title="Klasifikasi KNN", layout="wide")
st.title("Klasifikasi KNN: Data Latih, Validasi, dan Uji")
st.caption("Upload data apa saja (Excel/CSV), pilih kolom target dan fitur, lalu model KNN dibuat otomatis.")


# ================================================================ HELPER
def buat_preprocessor(fitur_numerik, fitur_kategori):
    return ColumnTransformer([
        ("num", StandardScaler(), fitur_numerik),
        ("cat", OneHotEncoder(handle_unknown="ignore"), fitur_kategori),
    ])


def skor(y_true, y_pred, mode):
    if mode == "binary":
        return {
            "Akurasi": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
        }
    return {
        "Akurasi": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


@st.cache_data(show_spinner="Membaca file...")
def baca_file(isi, nama, sheet):
    import io
    buf = io.BytesIO(isi)
    if nama.lower().endswith(".csv"):
        return pd.read_csv(buf)
    return pd.read_excel(buf, sheet_name=sheet)


@st.cache_data(show_spinner="Mencari nilai K terbaik...")
def cari_k(X_train, y_train, X_val, y_val, num, cat, mode, k_max):
    hasil = []
    for k in range(1, min(k_max, len(X_train) - 1) + 1, 2):
        m = Pipeline([("prep", buat_preprocessor(num, cat)),
                      ("knn", KNeighborsClassifier(n_neighbors=k))])
        m.fit(X_train, y_train)
        s_val = skor(y_val, m.predict(X_val), mode)
        hasil.append({"K": k,
                      "Acc_Latih": accuracy_score(y_train, m.predict(X_train)),
                      "Acc_Val": s_val["Akurasi"], "F1_Val": s_val["F1"]})
    return pd.DataFrame(hasil)


@st.cache_data(show_spinner="Tuning metrik jarak & bobot...")
def tuning(best_k, X_train, y_train, X_val, y_val, num, cat, mode):
    baris = []
    for metrik in ["euclidean", "manhattan"]:
        for bobot in ["uniform", "distance"]:
            m = Pipeline([("prep", buat_preprocessor(num, cat)),
                          ("knn", KNeighborsClassifier(n_neighbors=best_k, metric=metrik, weights=bobot))])
            m.fit(X_train, y_train)
            s = skor(y_val, m.predict(X_val), mode)
            baris.append({"Metrik Jarak": metrik, "Bobot": bobot,
                          "Akurasi Val": s["Akurasi"], "F1 Val": s["F1"]})
    return pd.DataFrame(baris).sort_values("F1 Val", ascending=False).reset_index(drop=True)


# ================================================================ 1. DATA
st.sidebar.header("1. Data")
file = st.sidebar.file_uploader("Upload Excel atau CSV", type=["xlsx", "xls", "csv"])

isi, nama_file = None, None
if file is not None:
    isi, nama_file = file.getvalue(), file.name
else:
    for f in FILE_DEFAULT:
        if os.path.exists(f):
            with open(f, "rb") as fh:
                isi, nama_file = fh.read(), f
            st.sidebar.success(f"Memakai file bawaan: {f}")
            break

if isi is None:
    st.info(
        "Upload file data lewat sidebar. Format: baris pertama = nama kolom, "
        "ada 1 kolom label/kelas yang mau diprediksi, dan sisanya fitur (angka atau teks)."
    )
    st.stop()

sheet = 0
if not nama_file.lower().endswith(".csv"):
    try:
        import io
        daftar_sheet = pd.ExcelFile(io.BytesIO(isi)).sheet_names
    except Exception as e:
        st.error(f"File tidak bisa dibaca: {e}")
        st.stop()
    if len(daftar_sheet) > 1:
        sheet = st.sidebar.selectbox("Sheet", daftar_sheet)
    else:
        sheet = daftar_sheet[0]

try:
    df_asli = baca_file(isi, nama_file, sheet)
except Exception as e:
    st.error(f"File tidak bisa dibaca: {e}")
    st.stop()

if df_asli.shape[1] < 2:
    st.error("Data butuh minimal 2 kolom (1 target + 1 fitur).")
    st.stop()

# ================================================================ 2. PILIH TARGET & FITUR
st.sidebar.header("2. Kolom")
target = st.sidebar.selectbox("Kolom target (kelas yang diprediksi)", df_asli.columns,
                              index=len(df_asli.columns) - 1)
kandidat_fitur = [c for c in df_asli.columns if c != target]
fitur = st.sidebar.multiselect("Kolom fitur", kandidat_fitur, default=kandidat_fitur,
                               help="Hapus kolom yang tidak relevan, misalnya nomor urut atau ID.")
if not fitur:
    st.warning("Pilih minimal 1 kolom fitur di sidebar.")
    st.stop()

df = df_asli[fitur + [target]].dropna()
dibuang = len(df_asli) - len(df)
if dibuang:
    st.sidebar.warning(f"{dibuang} baris dibuang karena ada sel kosong.")

if df[target].nunique() > 20:
    st.error(
        f"Kolom '{target}' punya {df[target].nunique()} nilai unik, terlalu banyak untuk kelas. "
        "KNN di sini untuk klasifikasi (kelas/kategori). Pilih kolom target lain."
    )
    st.stop()
if df[target].nunique() < 2:
    st.error(f"Kolom '{target}' hanya punya 1 kelas. Butuh minimal 2 kelas.")
    st.stop()

y_str = df[target].astype(str)
hitung = y_str.value_counts()
if hitung.min() < 3:
    st.error(
        "Ada kelas dengan kurang dari 3 data: "
        + ", ".join(f"{k} ({v})" for k, v in hitung[hitung < 3].items())
        + ". Tambah datanya atau pilih kolom target lain."
    )
    st.stop()

# ---- encode target
kelas_unik = sorted(y_str.unique())
if len(kelas_unik) == 2:
    mode = "binary"
    positif = st.sidebar.selectbox("Kelas positif (untuk Precision/Recall/F1)", kelas_unik,
                                   index=len(kelas_unik) - 1)
    negatif = [k for k in kelas_unik if k != positif][0]
    nama_kelas = [negatif, positif]
    y = (y_str == positif).astype(int)
else:
    mode = "weighted"
    nama_kelas = kelas_unik
    y = y_str.map({k: i for i, k in enumerate(kelas_unik)})

X = df[fitur]
fitur_numerik = X.select_dtypes(include="number").columns.tolist()
fitur_kategori = X.select_dtypes(exclude="number").columns.tolist()

# ================================================================ 3. PEMBAGIAN DATA
st.sidebar.header("3. Pembagian data")
pct_uji = st.sidebar.slider("Data uji (%)", 10, 40, 20, 5)
pct_val = st.sidebar.slider("Data validasi (%)", 5, 30, 10, 5)
if pct_uji + pct_val > 60:
    st.sidebar.error("Uji + validasi maksimal 60%.")
    st.stop()
pct_latih = 100 - pct_uji - pct_val
st.sidebar.caption(f"Data latih otomatis: {pct_latih}%")
seed = int(st.sidebar.number_input("Random state", 0, 9999, 42))
k_max = st.sidebar.slider("K maksimum yang dicoba", 5, 51, 31, 2)


def bagi(X_, y_, ukuran, strat):
    try:
        return train_test_split(X_, y_, test_size=ukuran, random_state=seed,
                                stratify=y_ if strat else None)
    except ValueError:
        return train_test_split(X_, y_, test_size=ukuran, random_state=seed)


X_train, X_temp, y_train, y_temp = bagi(X, y, (pct_uji + pct_val) / 100, True)
X_test, X_val, y_test, y_val = bagi(X_temp, y_temp, pct_val / (pct_uji + pct_val), True)

if len(X_val) < 1 or len(X_test) < 1:
    st.error("Data terlalu sedikit untuk dibagi jadi latih, uji, dan validasi.")
    st.stop()

# ================================================================ 4. TUNING & MODEL
df_k = cari_k(X_train, y_train, X_val, y_val, fitur_numerik, fitur_kategori, mode, k_max)
best_k = int(df_k.loc[df_k["F1_Val"].idxmax(), "K"])
df_cfg = tuning(best_k, X_train, y_train, X_val, y_val, fitur_numerik, fitur_kategori, mode)
best_metrik, best_bobot = df_cfg.loc[0, "Metrik Jarak"], df_cfg.loc[0, "Bobot"]

model = Pipeline([
    ("prep", buat_preprocessor(fitur_numerik, fitur_kategori)),
    ("knn", KNeighborsClassifier(n_neighbors=best_k, metric=best_metrik, weights=best_bobot)),
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
s_uji = skor(y_test, y_pred, mode)

# ================================================================ RINGKASAN
st.subheader(f"Target: {target}  ({len(nama_kelas)} kelas)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah data dipakai", len(df))
c2.metric("K terbaik", best_k)
c3.metric("Metrik / bobot", f"{best_metrik} / {best_bobot}")
c4.metric("Akurasi data uji", f"{s_uji['Akurasi']:.2%}")

tab_data, tab_eda, tab_latih, tab_eval, tab_baru = st.tabs(
    ["Data", "Eksplorasi (EDA)", "Pelatihan & Tuning", "Evaluasi", "Prediksi Data Baru"]
)

# ---------------------------------------------------------------- TAB DATA
with tab_data:
    st.write(f"File: **{nama_file}**  |  Ukuran asli: **{df_asli.shape[0]} baris x {df_asli.shape[1]} kolom**")
    st.dataframe(df_asli.head(20))
    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Tipe data & missing value**")
        st.dataframe(pd.DataFrame({"Tipe": df_asli.dtypes.astype(str), "Missing": df_asli.isna().sum()}))
    with cb:
        st.markdown("**Ringkasan**")
        st.write(f"Data duplikat: **{df_asli.duplicated().sum()}**")
        st.write(f"Fitur numerik: {fitur_numerik if fitur_numerik else '-'}")
        st.write(f"Fitur kategori (di-one-hot): {fitur_kategori if fitur_kategori else '-'}")
    if fitur_numerik:
        st.markdown("**Statistik deskriptif (fitur numerik)**")
        st.dataframe(df[fitur_numerik].describe())

# ---------------------------------------------------------------- TAB EDA
with tab_eda:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    urut = y_str.value_counts().index
    sns.countplot(x=y_str, order=urut, hue=y_str, hue_order=urut, palette="Set2", legend=False, ax=ax)
    ax.set_title(f"Distribusi kelas: {target}")
    ax.set_xlabel("")
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    st.pyplot(fig)
    plt.close(fig)
    st.write("Persentase kelas:", (y_str.value_counts(normalize=True) * 100).round(2).to_dict())

    if fitur_numerik:
        st.markdown("**Fitur numerik per kelas**")
        pilih_num = st.multiselect("Pilih kolom numerik", fitur_numerik, default=fitur_numerik[:4])
        if pilih_num:
            fig, axes = plt.subplots(1, len(pilih_num), figsize=(4.5 * len(pilih_num), 4))
            axes = np.atleast_1d(axes)
            for ax, col in zip(axes, pilih_num):
                sns.boxplot(x=y_str, y=df[col], hue=y_str, palette="Set2", legend=False, ax=ax)
                ax.set_title(col)
                ax.set_xlabel("")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    if fitur_kategori:
        st.markdown("**Fitur kategori per kelas**")
        pilih_kat = st.multiselect("Pilih kolom kategori", fitur_kategori, default=fitur_kategori[:4])
        if pilih_kat:
            n = len(pilih_kat)
            baris = (n + 3) // 4
            fig, axes = plt.subplots(baris, min(n, 4), figsize=(4.5 * min(n, 4), 4 * baris))
            axes = np.atleast_1d(axes).ravel()
            for ax, col in zip(axes, pilih_kat):
                sns.countplot(x=df[col].astype(str), hue=y_str, palette="Set2", ax=ax)
                ax.set_title(col)
                ax.set_xlabel("")
                ax.tick_params(axis="x", rotation=45)
                ax.legend(title=target, fontsize=8)
            for ax in axes[n:]:
                ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# ---------------------------------------------------------------- TAB PELATIHAN
with tab_latih:
    st.subheader("Pembagian data")
    total = len(df)
    st.dataframe(pd.DataFrame({
        "Data": ["Latih", "Uji", "Validasi"],
        "Jumlah": [len(X_train), len(X_test), len(X_val)],
        "Persen": [f"{len(d) / total * 100:.1f}%" for d in (X_train, X_test, X_val)],
    }), hide_index=True)

    st.subheader("Pencarian nilai K terbaik")
    st.success(f"K terbaik (F1 validasi tertinggi): **{best_k}**")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(df_k["K"], df_k["Acc_Latih"], marker="o", label="Akurasi Latih")
    axes[0].plot(df_k["K"], df_k["Acc_Val"], marker="s", label="Akurasi Validasi")
    axes[0].set_title("Akurasi vs Nilai K")
    axes[0].set_xlabel("K")
    axes[0].legend()
    axes[1].plot(df_k["K"], df_k["F1_Val"], marker="o", color="green")
    axes[1].axvline(best_k, color="red", linestyle="--", label=f"K terbaik = {best_k}")
    axes[1].set_title("F1-Score Validasi vs Nilai K")
    axes[1].set_xlabel("K")
    axes[1].legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(df_k.round(4), hide_index=True)

    st.subheader("Tuning tambahan: metrik jarak & pembobotan")
    st.dataframe(df_cfg.round(4), hide_index=True)
    st.info(f"Konfigurasi terpilih: K = {best_k}, metrik = {best_metrik}, bobot = {best_bobot}")

# ---------------------------------------------------------------- TAB EVALUASI
with tab_eval:
    st.subheader("Evaluasi pada data uji")
    nama_rata = "kelas positif: " + nama_kelas[1] if mode == "binary" else "rata-rata tertimbang (weighted) semua kelas"
    tabel = pd.DataFrame({"Metrik": list(s_uji.keys()), "Hasil": list(s_uji.values())})
    tabel["Hasil (%)"] = [f"{v * 100:.1f}%" for v in tabel["Hasil"]]
    tabel["Hasil"] = tabel["Hasil"].round(4)
    if mode == "binary":
        extra = pd.DataFrame({
            "Metrik": ["MAE", "MSE"],
            "Hasil": [round(mean_absolute_error(y_test, y_pred), 4), round(mean_squared_error(y_test, y_pred), 4)],
            "Hasil (%)": ["-", "-"],
        })
        tabel = pd.concat([tabel, extra], ignore_index=True)
    st.dataframe(tabel, hide_index=True)
    st.caption(f"Precision, Recall, F1 dihitung dengan {nama_rata}.")

    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Confusion matrix**")
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(nama_kelas))))
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(cm, display_labels=nama_kelas).plot(
            ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(f"Confusion Matrix (K={best_k}) - Data Uji")
        ax.grid(False)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        st.pyplot(fig)
        plt.close(fig)
        if mode == "binary":
            TN, FP, FN, TP = cm.ravel()
            st.write(f"TP = {TP}, TN = {TN}, FP = {FP}, FN = {FN}")
    with cb:
        st.markdown("**Laporan klasifikasi**")
        rep = classification_report(y_test, y_pred, labels=list(range(len(nama_kelas))),
                                    target_names=nama_kelas, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(rep).T.round(3))

    st.subheader("Ringkasan latih, validasi, dan uji")
    ringkas = []
    for nama, Xs, ys in [("Latih", X_train, y_train), ("Validasi", X_val, y_val), ("Uji", X_test, y_test)]:
        ringkas.append({"Data": nama, **skor(ys, model.predict(Xs), mode)})
    st.dataframe(pd.DataFrame(ringkas).round(4), hide_index=True)

    st.subheader("Unduh hasil prediksi data uji")
    hasil_uji = X_test.copy()
    hasil_uji[f"{target}_Asli"] = [nama_kelas[i] for i in y_test]
    hasil_uji[f"{target}_Prediksi"] = [nama_kelas[i] for i in y_pred]
    hasil_uji["Prob_Prediksi"] = model.predict_proba(X_test).max(axis=1).round(4)
    hasil_uji["Benar"] = np.where(y_test.values == y_pred, "Ya", "Tidak")
    st.dataframe(hasil_uji.head(20))
    st.download_button(
        f"Unduh semua ({len(hasil_uji)} baris, CSV)",
        hasil_uji.to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_prediksi_data_uji.csv", mime="text/csv",
    )

    st.subheader("Perbandingan dengan baseline")
    baseline = y_test.value_counts(normalize=True).max()
    b1, b2 = st.columns(2)
    b1.metric("Akurasi baseline (tebak kelas mayoritas)", f"{baseline:.4f}")
    b2.metric("Akurasi model KNN", f"{s_uji['Akurasi']:.4f}", delta=f"{s_uji['Akurasi'] - baseline:+.4f}")

# ---------------------------------------------------------------- TAB PREDIKSI BARU
with tab_baru:
    st.subheader("Prediksi data baru")
    st.caption("Isi nilai tiap fitur, lalu klik Prediksi. Pilihan diambil dari isi datamu.")

    with st.form("form_prediksi"):
        input_data = {}
        kolom_form = st.columns(3)
        for i, col in enumerate(X.columns):
            with kolom_form[i % 3]:
                if col in fitur_numerik:
                    lo, hi, med = float(X[col].min()), float(X[col].max()), float(X[col].median())
                    if lo == hi:
                        hi = lo + 1.0
                    if pd.api.types.is_integer_dtype(X[col]):
                        input_data[col] = st.number_input(col, int(lo), int(hi), int(med))
                    else:
                        input_data[col] = st.number_input(col, lo, hi, med)
                else:
                    pilihan = sorted(X[col].astype(str).unique().tolist())
                    input_data[col] = st.selectbox(col, pilihan)
        kirim = st.form_submit_button("Prediksi")

    if kirim:
        data_baru = pd.DataFrame([input_data])
        pred = int(model.predict(data_baru)[0])
        proba = model.predict_proba(data_baru)[0]
        st.success(f"Prediksi: {nama_kelas[pred]}")

        fig, ax = plt.subplots(figsize=(6, 0.6 + 0.5 * len(nama_kelas)))
        ax.barh(nama_kelas, proba, color=sns.color_palette("Set2", len(nama_kelas)))
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probabilitas")
        for i, v in enumerate(proba):
            ax.text(min(v + 0.02, 0.88), i, f"{v:.0%}", va="center")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        hasil_satu = data_baru.copy()
        hasil_satu["Prediksi"] = nama_kelas[pred]
        for nm, p in zip(nama_kelas, proba):
            hasil_satu[f"Prob_{nm}"] = round(float(p), 4)
        st.download_button(
            "Unduh hasil prediksi ini (CSV)",
            hasil_satu.to_csv(index=False).encode("utf-8-sig"),
            file_name="prediksi_data_baru.csv", mime="text/csv",
        )