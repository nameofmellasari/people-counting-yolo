
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
from io import BytesIO
import zipfile

# =====================================
# 1. KONFIGURASI HALAMAN
# =====================================

st.set_page_config(
    page_title="People Counting YOLOv8n",
    page_icon="👥",
    layout="wide"
)

st.title("👥 People Counting YOLOv8n")

st.markdown(
    """
    **Sistem Deteksi dan Penghitungan Orang**

    Mendukung verifikasi presensi ruang kelas
    Pendidikan Teknik Informatika dan Komputer (PTIK) UNS.
    """
)

st.divider()

# =====================================
# 2. MEMUAT MODEL YOLOv8n
# =====================================

BASE_DIR = Path(__file__).parent
ZIP_PATH = BASE_DIR / "best_model.zip"
MODEL_PATH = BASE_DIR / "best.pt"

if not MODEL_PATH.exists():

    if ZIP_PATH.exists():

        try:
            with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
                if "best.pt" not in zip_ref.namelist():
                    st.error(
                        "File best.pt tidak ditemukan di dalam ZIP."
                    )
                    st.stop()

                zip_ref.extract("best.pt", BASE_DIR)

        except Exception as e:
            st.error(f"Gagal mengekstrak model: {e}")
            st.stop()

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


# =====================================
# 3. UPLOAD FOTO
# =====================================

st.subheader("1. Unggah Foto Ruang Kelas")

uploaded_file = st.file_uploader(
    "Pilih foto untuk dilakukan deteksi orang",
    type=["jpg", "jpeg", "png"]
)


# =====================================
# 4. PENGATURAN DETEKSI
# =====================================

st.subheader("2. Pengaturan Deteksi")

confidence = st.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05,
    help="Semakin tinggi threshold, semakin ketat seleksi deteksi."
)


# =====================================
# 5. PROSES DETEKSI
# =====================================

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

    except Exception:
        st.error("File gambar tidak dapat dibaca.")
        st.stop()

    st.subheader("3. Foto Input")

    st.image(
        image,
        caption="Foto ruang kelas yang diunggah",
        use_container_width=True
    )

    if st.button(
        "🔍 Deteksi dan Hitung Orang",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Model sedang melakukan deteksi..."):

            try:
                results = model.predict(
                    source=image,
                    conf=confidence,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]

                # Jumlah objek yang terdeteksi
                jumlah_orang = len(result.boxes)

                # Confidence setiap objek
                if jumlah_orang > 0:
                    confidence_list = (
                        result.boxes.conf.cpu().tolist()
                    )
                else:
                    confidence_list = []

                # Waktu inferensi
                waktu_inferensi = result.speed["inference"]

                # Gambar dengan bounding box
                annotated_image = result.plot()

                # Konversi BGR menjadi RGB
                annotated_image = annotated_image[:, :, ::-1]

                hasil_gambar = Image.fromarray(
                    annotated_image
                )

                # Persiapkan gambar untuk diunduh
                buffer = BytesIO()

                hasil_gambar.save(
                    buffer,
                    format="JPEG"
                )

                gambar_bytes = buffer.getvalue()

            except Exception as e:
                st.error(f"Terjadi kesalahan saat deteksi: {e}")
                st.stop()

        # =====================================
        # 6. HASIL PENGHITUNGAN
        # =====================================

        st.divider()
        st.subheader("4. Hasil Penghitungan")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Jumlah Orang Terdeteksi",
                value=jumlah_orang
            )

        with col2:
            st.metric(
                label="Waktu Inferensi",
                value=f"{waktu_inferensi:.2f} ms"
            )

        # =====================================
        # 7. HASIL BOUNDING BOX
        # =====================================

        st.subheader("5. Visualisasi Hasil Deteksi")

        st.image(
            hasil_gambar,
            caption="Hasil deteksi menggunakan YOLOv8n",
            use_container_width=True
        )

        # =====================================
        # 8. DETAIL CONFIDENCE
        # =====================================

        st.subheader("6. Detail Confidence Deteksi")

        if jumlah_orang > 0:

            st.markdown(
                "| Objek | Kelas | Confidence |"
            )

            st.markdown(
                "|:---|:---|---:|"
            )

            for i, nilai in enumerate(confidence_list):

                st.markdown(
                    f"| Orang {i + 1} | Person | "
                    f"{nilai * 100:.2f}% |"
                )

            rata_rata = (
                sum(confidence_list) / jumlah_orang
            )

            st.metric(
                "Rata-rata Confidence",
                f"{rata_rata * 100:.2f}%"
            )

        else:

            st.warning(
                "Tidak ada orang yang terdeteksi pada gambar."
            )

        # =====================================
        # 9. DOWNLOAD HASIL
        # =====================================

        st.subheader("7. Unduh Hasil Deteksi")

        st.download_button(
            label="⬇️ Download Gambar Hasil Deteksi",
            data=gambar_bytes,
            file_name="hasil_deteksi_yolov8n.jpg",
            mime="image/jpeg",
            use_container_width=True
        )

        # =====================================
        # 10. INFORMASI
        # =====================================

        st.info(
            """
            **Informasi:**

            - Sistem menghitung jumlah orang yang terdeteksi.
            - Confidence menunjukkan tingkat keyakinan prediksi model.
            - Waktu inferensi menunjukkan waktu proses prediksi gambar.
            - Sistem tidak melakukan identifikasi identitas individu
              atau memastikan kehadiran mahasiswa.
            """
        )


# =====================================
# 11. FOOTER
# =====================================

st.divider()

st.caption(
    "People Counting YOLOv8n | PTIK UNS | 2026"
)
