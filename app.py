
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
from io import BytesIO
import zipfile
import pandas as pd

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="People Counting YOLOv8n",
    page_icon="👥",
    layout="wide"
)

st.title("👥 People Counting YOLOv8n")
st.write(
    "Sistem Deteksi dan Penghitungan Orang "
    "untuk Mendukung Verifikasi Presensi PTIK UNS"
)

st.divider()

# =========================
# MEMUAT MODEL
# =========================
BASE_DIR = Path(__file__).parent
ZIP_PATH = BASE_DIR / "best_model.zip"
MODEL_PATH = BASE_DIR / "best.pt"

if not MODEL_PATH.exists():
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extract("best.pt", BASE_DIR)
    else:
        st.error("File best_model.zip tidak ditemukan.")
        st.stop()

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

try:
    model = load_model()
    st.success("Model YOLOv8n berhasil dimuat!")
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# =========================
# INPUT FOTO
# =========================
st.subheader("1. Unggah Foto Ruang Kelas")

uploaded_file = st.file_uploader(
    "Pilih foto yang akan dideteksi",
    type=["jpg", "jpeg", "png"]
)

# =========================
# PENGATURAN
# =========================
st.subheader("2. Pengaturan Deteksi")

confidence = st.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("3. Foto Input")
    st.image(image, use_container_width=True)

    if st.button("🔍 Deteksi dan Hitung Orang", type="primary"):

        with st.spinner("Model sedang melakukan deteksi..."):

            results = model.predict(
                source=image,
                conf=confidence,
                imgsz=640,
                verbose=False
            )

            result = results[0]

            # Jumlah orang terdeteksi
            jumlah_orang = len(result.boxes)

            # Waktu inferensi dalam milidetik
            waktu_inferensi = result.speed["inference"]

            # Confidence setiap objek
            confidence_list = (
                result.boxes.conf.cpu().tolist()
                if jumlah_orang > 0 else []
            )

            # Gambar hasil deteksi
            annotated_image = result.plot()
            annotated_image = annotated_image[:, :, ::-1]

            hasil_gambar = Image.fromarray(annotated_image)

            # Siapkan gambar untuk download
            buffer = BytesIO()
            hasil_gambar.save(buffer, format="JPEG")
            gambar_bytes = buffer.getvalue()

        # =========================
        # HASIL DETEKSI
        # =========================
        st.divider()
        st.subheader("4. Hasil Deteksi")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Jumlah Orang Terdeteksi",
                jumlah_orang
            )

        with col2:
            st.metric(
                "Waktu Inferensi",
                f"{waktu_inferensi:.2f} ms"
            )

        st.subheader("Foto dengan Bounding Box")
        st.image(
            hasil_gambar,
            caption="Hasil deteksi menggunakan YOLOv8n",
            use_container_width=True
        )

        # =========================
        # CONFIDENCE
        # =========================
        st.subheader("5. Detail Confidence Deteksi")

        if jumlah_orang > 0:

            data = []

            for i, nilai in enumerate(confidence_list):
                data.append({
                    "Objek": f"Orang {i + 1}",
                    "Kelas": "Person",
                    "Confidence": f"{nilai * 100:.2f}%"
                })

            st.dataframe(
                pd.DataFrame(data),
                use_container_width=True,
                hide_index=True
            )

            rata_rata = sum(confidence_list) / jumlah_orang

            st.write(
                f"**Rata-rata confidence:** "
                f"{rata_rata * 100:.2f}%"
            )

        else:
            st.warning("Tidak ada orang yang terdeteksi.")

        # =========================
        # DOWNLOAD
        # =========================
        st.subheader("6. Unduh Hasil Deteksi")

        st.download_button(
            label="⬇️ Download Gambar Hasil Deteksi",
            data=gambar_bytes,
            file_name="hasil_deteksi_yolov8n.jpg",
            mime="image/jpeg"
        )

        st.info(
            "Hasil penghitungan merupakan jumlah orang "
            "yang terdeteksi pada gambar. Sistem tidak "
            "melakukan identifikasi identitas individu "
            "atau memastikan kehadiran mahasiswa."
        )

st.divider()

st.caption(
    "People Counting YOLOv8n | "
    "PTIK UNS | Sistem Deteksi dan Penghitungan Orang"
)
