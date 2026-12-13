import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="UAS ML Kelp01 — VARK & Prediksi IPK",
    page_icon="🎓",
    layout="wide",
)

@st.cache_resource
def load_models():
    clf = joblib.load("Model_klasifikasi.joblib")
    reg = joblib.load("Model_regresi.joblib")
    return clf, reg

clf_model, reg_model = load_models()

VARK_SCENARIOS = [
    ("1. Ketika mempelajari topik baru yang cukup kompleks, saya paling terbantu jika...", {
        "V": "melihat diagram, bagan, peta konsep, atau ilustrasi hubungan antarbagian.",
        "A": "mendengar penjelasan dan dapat berdiskusi atau bertanya secara lisan.",
        "R": "membaca uraian tertulis, definisi, atau catatan yang terstruktur.",
        "K": "mencoba contoh, simulasi, praktik, atau melihat penerapan nyata.",
    }),
    ("2. Saat harus memahami prosedur penggunaan suatu perangkat atau aplikasi, saya cenderung...", {
        "V": "mengikuti gambar langkah demi langkah atau tangkapan layar.",
        "A": "meminta seseorang menjelaskan langkah-langkahnya secara lisan.",
        "R": "membaca petunjuk tertulis dan daftar langkah.",
        "K": "langsung mencoba sambil memperbaiki kesalahan yang muncul.",
    }),
    ("3. Untuk mengingat materi menjelang ujian, saya biasanya lebih suka...", {
        "V": "membuat peta konsep, skema, warna, atau diagram.",
        "A": "menjelaskan materi dengan suara keras atau berdiskusi dengan teman.",
        "R": "menulis ulang ringkasan, membuat daftar, atau membaca catatan.",
        "K": "berlatih soal, mencoba contoh, atau menghubungkan materi dengan pengalaman.",
    }),
    ("4. Ketika dosen menjelaskan konsep abstrak, saya lebih mudah memahami bila...", {
        "V": "ada visualisasi yang menunjukkan hubungan antar konsep.",
        "A": "penjelasan disampaikan dengan contoh verbal dan tanya jawab.",
        "R": "tersedia teks atau rumusan tertulis yang dapat saya baca kembali.",
        "K": "ada demonstrasi, studi kasus, atau aktivitas langsung.",
    }),
    ("5. Saat menerima tugas baru, saya biasanya ingin terlebih dahulu...", {
        "V": "melihat contoh hasil akhir atau struktur visual tugas.",
        "A": "mendengarkan penjelasan dosen tentang apa yang harus dilakukan.",
        "R": "membaca instruksi dan rubrik secara rinci.",
        "K": "mencoba bagian awal tugas untuk memahami apa yang diminta.",
    }),
    ("6. Jika saya tersesat di tempat yang belum dikenal, saya lebih memilih...", {
        "V": "melihat peta atau petunjuk arah visual.",
        "A": "bertanya kepada orang lain dan mendengarkan arahannya.",
        "R": "membaca nama jalan, papan petunjuk, atau instruksi tertulis.",
        "K": "berjalan mencoba rute sambil menyesuaikan arah.",
    }),
    ("7. Saat mempelajari data atau hasil penelitian, saya paling terbantu oleh...", {
        "V": "grafik, diagram, dan visualisasi pola.",
        "A": "penjelasan lisan tentang makna hasil.",
        "R": "tabel, uraian tertulis, dan penjelasan metodologis.",
        "K": "contoh penerapan data pada kasus nyata.",
    }),
    ("8. Jika harus menjelaskan ide kepada teman, saya cenderung...", {
        "V": "menggambar skema atau menunjukkan visual.",
        "A": "menjelaskannya melalui percakapan.",
        "R": "menuliskan poin-poin atau memberi bacaan singkat.",
        "K": "menunjukkan bagaimana ide tersebut bekerja melalui contoh atau demonstrasi.",
    }),
    ("9. Dalam kelas daring, saya paling tertarik ketika materi menyediakan...", {
        "V": "infografik, diagram, atau video dengan visual yang jelas.",
        "A": "rekaman audio, diskusi sinkron, atau penjelasan verbal.",
        "R": "modul teks, transkrip, dan catatan yang lengkap.",
        "K": "simulasi, kuis interaktif, latihan, atau aktivitas berbasis kasus.",
    }),
    ("10. Ketika menghadapi masalah yang belum pernah saya temui, saya biasanya...", {
        "V": "membuat sketsa atau memetakan masalah secara visual.",
        "A": "membicarakan masalah dengan orang lain untuk memperoleh ide.",
        "R": "menuliskan fakta, alternatif, dan langkah pemecahan.",
        "K": "mencoba beberapa solusi dan belajar dari hasil percobaan.",
    }),
    ("11. Saat memilih sumber belajar tambahan, saya lebih tertarik pada...", {
        "V": "video animasi, diagram interaktif, atau infografik.",
        "A": "podcast, rekaman kuliah, atau diskusi kelompok.",
        "R": "artikel, buku, modul, atau catatan tertulis.",
        "K": "tutorial praktik, proyek, eksperimen, atau studi kasus.",
    }),
    ("12. Ketika ingin memastikan saya benar-benar memahami suatu konsep, saya...", {
        "V": "dapat menggambarkan hubungan konsep tersebut dalam bentuk visual.",
        "A": "dapat menjelaskannya secara lisan dengan kata-kata saya sendiri.",
        "R": "dapat menuliskan definisi dan penjelasannya secara runtut.",
        "K": "dapat menerapkannya untuk menyelesaikan masalah atau tugas nyata.",
    }),
    ("13. Jika harus belajar mandiri dari materi yang panjang, saya cenderung...", {
        "V": "mencari bagian visual terlebih dahulu untuk memahami gambaran besar.",
        "A": "mendengarkan penjelasan terkait sebelum atau sambil belajar.",
        "R": "membaca dan membuat catatan secara sistematis.",
        "K": "mencari latihan atau contoh penerapan setelah memahami pokok materi.",
    }),
    ("14. Ketika menerima umpan balik atas tugas, saya lebih terbantu bila...", {
        "V": "ditunjukkan bagian mana yang perlu diperbaiki secara visual atau dengan markup.",
        "A": "dibicarakan secara langsung sehingga saya dapat bertanya.",
        "R": "diberikan komentar tertulis yang rinci.",
        "K": "diberi kesempatan mencoba revisi dan melihat dampaknya.",
    }),
    ("15. Dalam kerja kelompok, saya biasanya berkontribusi paling baik ketika...", {
        "V": "menyusun bagan, desain, atau struktur visual.",
        "A": "berdiskusi, mempresentasikan, atau mengoordinasikan secara lisan.",
        "R": "menulis dokumen, rangkuman, atau notulen.",
        "K": "mengerjakan prototipe, praktik, atau implementasi.",
    }),
    ("16. Jika harus memilih satu cara untuk mempelajari sesuatu yang benar-benar baru, saya akan memprioritaskan...", {
        "V": "melihat representasi visual tentang bagaimana hal itu bekerja.",
        "A": "mendengar seseorang menjelaskannya dan berdialog.",
        "R": "membaca penjelasan tertulis yang lengkap.",
        "K": "mengalami atau mencoba secara langsung.",
    }),
]

CATEGORY_DESC = {
    "Visual": "Preferensi belajar melalui representasi visual seperti diagram, grafik, bagan, peta konsep, dan tata letak spasial.",
    "Aural": "Preferensi belajar melalui pendengaran, diskusi lisan, ceramah, tanya jawab, dan penjelasan verbal.",
    "Read/Write": "Preferensi belajar melalui teks tertulis, membaca modul/artikel, membuat daftar, dan menulis ringkasan.",
    "Kinesthetic": "Preferensi belajar melalui praktik langsung, simulasi, studi kasus nyata, dan pengalaman mencoba.",
    "Seri": "Memiliki skor tertinggi yang seimbang (seri) pada lebih dari satu modalitas VARK.",
}

def render_vark_inputs(prefix: str) -> pd.DataFrame:
    st.info("Pilih satu atau lebih opsi yang paling sesuai untuk setiap skenario (Framework **VARK**). Tidak ada data identitas pribadi yang diminta.")
    features = {}
    for idx, (question, opts) in enumerate(VARK_SCENARIOS, start=1):
        opt_labels = [f"[{mod}] {text}" for mod, text in opts.items()]
        selected = st.multiselect(question, opt_labels, key=f"{prefix}_q{idx}")
        selected_mods = {s.split("]")[0].replace("[", "") for s in selected}
        for mod in ["V", "A", "R", "K"]:
            features[f"Q{idx}_{mod}"] = 1 if mod in selected_mods else 0
    return pd.DataFrame([features])

st.title("🎓 Aplikasi Prediksi Preferensi Belajar (VARK) & IPK")
st.caption("Proyek UAS Pembelajaran Mesin — Kelompok Kelp01 | Universitas Atma Jaya Yogyakarta")

tab1, tab2 = st.tabs(["📊 Tab Klasifikasi (Gaya Belajar VARK)", "📈 Tab Regresi (Prediksi IPK)"])

with tab1:
    st.subheader("Klasifikasi Preferensi Belajar (Framework VARK)")
    X_input_clf = render_vark_inputs("clf")
    if st.button("Prediksi Gaya Belajar", type="primary", key="btn_clf"):
        if X_input_clf.sum().sum() == 0:
            st.warning("Silakan pilih minimal satu opsi pada kuesioner di atas terlebih dahulu.")
        else:
            pred_label = clf_model.predict(X_input_clf)[0]
            st.success(f"**Kategori Prediksi (Framework VARK):** `{pred_label}`")
            st.write(CATEGORY_DESC.get(pred_label, ""))
            st.caption("Catatan: Prediksi dihasilkan oleh model terlatih (`Model_klasifikasi.joblib`) berdasarkan 64 indikator biner VARK.")

with tab2:
    st.subheader("Prediksi IPK Numerik (Framework VARK)")
    X_input_reg = render_vark_inputs("reg")
    if st.button("Prediksi IPK", type="primary", key="btn_reg"):
        if X_input_reg.sum().sum() == 0:
            st.warning("Silakan pilih minimal satu opsi pada kuesioner di atas terlebih dahulu.")
        else:
            pred_ipk = float(reg_model.predict(X_input_reg)[0])
            if pred_ipk < 0.0 or pred_ipk > 4.0:
                st.error(f"Nilai prediksi di luar rentang IPK valid (0.00–4.00): {pred_ipk:.2f}")
            else:
                st.success(f"**Prediksi IPK:** `{pred_ipk:.2f}` (skala 0.00 – 4.00)")
            st.warning(
                "**Disclaimer:** Nilai ini merupakan hasil estimasi model regresi (`Model_regresi.joblib`) dari pola jawaban VARK, "
                "**bukan nilai IPK resmi mahasiswa** dan bukan jaminan capaian akademik."
            )
