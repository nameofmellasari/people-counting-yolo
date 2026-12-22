import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import zipfile

# Konfigurasi halaman
st.set_page_config(
    page_title="People Counting YOLOv8n",
    page_icon="👥",
    layout="centered"
)

st.title("👥 People Counting YOLOv8n")
st.write(
    "Aplikasi deteksi dan penghitungan jumlah orang "
    "untuk mendukung verifikasi presensi ruang kelas PTIK UNS."
)

# Lokasi model
BASE_DIR = Path(__file__).parent
ZIP_PATH = BASE_DIR / "best_model.zip"
MODEL_PATH = BASE_DIR / "best.pt"

# Ekstrak model dari ZIP jika belum tersedia
if not MODEL_PATH.exists():
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extract("best.pt", BASE_DIR)
    else:
        st.error("File best_model.zip tidak ditemukan di repository.")
        st.stop()

# Memuat model satu kali
@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

st.success("Model YOLOv8n berhasil dimuat!")

st.divider()

# Pengaturan deteksi
confidence = st.slider(
    "Tingkat Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

uploaded_file = st.file_uploader(
    "Unggah foto ruang kelas",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Foto yang diunggah")
    st.image(image, use_container_width=True)

    if st.button("🔍 Deteksi dan Hitung Orang", type="primary"):
        with st.spinner("Sedang mendeteksi orang..."):
            results = model.predict(
                source=image,
                conf=confidence,
                imgsz=640,
                verbose=False
            )

            result = results[0]
            jumlah_orang = len(result.boxes)

            annotated_image = result.plot()
            annotated_image = annotated_image[:, :, ::-1]

        st.divider()
        st.subheader("Hasil Deteksi")

        st.metric(
            label="Jumlah Orang Terdeteksi",
            value=jumlah_orang
        )

        st.image(
            annotated_image,
            caption="Hasil deteksi YOLOv8n",
            use_container_width=True
        )

        st.info(
            "Hasil merupakan jumlah orang yang terdeteksi "
            "oleh model pada foto, bukan identifikasi individu "
            "atau bukti kehadiran mahasiswa."
        )

st.divider()
st.caption("People Counting | YOLOv8n | PTIK UNS")
