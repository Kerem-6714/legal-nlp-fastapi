import streamlit as st
import requests
import os

# Sayfa Genişlik ve Başlık Ayarları
st.set_page_config(
    page_title="Yerel Hukuk Asistanı",
    page_icon="⚖️",
    layout="wide"
)

# API Bağlantı Adresi (FastAPI Sunucumuz)
API_URL = "http://localhost:8000/v1/analyze-pdf"

st.title("⚖️ Yapay Zeka Destekli Yerel Hukuk Asistanı")
st.markdown("---")

# Sayfayı Sol ve Sağ olmak üzere iki sütuna ayırıyoruz
sol_sutun, sag_sutun = st.columns([1, 2])

with sol_sutun:
    st.subheader("📁 Belge Yükleme Paneli")
    st.write("Analiz edilmesini istediğiniz dijital PDF sözleşmesini buraya bırakın.")
    
    # PDF Sürükle Bırak Alanı
    yuklenen_dosya = st.file_uploader("Bir PDF dosyası seçin", type=["pdf"])
    
    if yuklenen_dosya:
        st.success(f"✓ {yuklenen_dosya.name} başarıyla yüklendi!")

with sag_sutun:
    st.subheader("💬 Sözleşme Analiz ve Soru-Cevap")
    
    # Kullanıcının sorusunu alacağımız metin kutusu
    kullanici_sorusu = st.text_input(
        "Sözleşme ile ilgili neyi merak ediyorsunuz?",
        placeholder="Örn: Sözleşme zamanında bitmezse cezası ne kadardır?"
    )
    
    # Analiz Et Butonu
    if st.button("Sözleşmeyi Analiz Et 🚀"):
        if not yuklenen_dosya:
            st.warning("Lütfen önce sol taraftan bir PDF dosyası yükleyin!")
        elif not kullanici_sorusu.strip():
            st.warning("Lütfen sözleşmeye sormak istediğiniz soruyu yazın!")
        else:
            with st.spinner("Arka planda Llama3 dokümanı okuyor ve analiz ediyor..."):
                try:
                    # Streamlit'e yüklenen dosyayı FastAPI'nin anlayacağı formata çeviriyoruz
                    files = {"dosya": (yuklenen_dosya.name, yuklenen_dosya.getvalue(), "application/pdf")}
                    data = {"soru": kullanici_sorusu}
                    
                    # FastAPI sunucumuza POST isteği atıyoruz
                    cevap = requests.post(API_URL, data=data, files=files)
                    
                    if cevap.status_code == 200:
                        sonuc = cevap.json()
                        
                        st.markdown("### 🤖 Yapay Zeka Analiz Sonucu")
                        st.info(sonuc["analiz_sonucu"])
                        
                        # Referans alınan maddeleri şık bir açılır kutuda (expander) gösteriyoruz
                        with st.expander("🔍 Referans Alınan Sözleşme Maddeleri"):
                            st.write(sonuc["referans_alınan_maddeler"])
                    else:
                        hata_detayi = cevap.json().get("detail", "Bilinmeyen bir hata.")
                        st.error(f"API Hatası ({cevap.status_code}): {hata_detayi}")
                        
                except requests.exceptions.ConnectionError:
                    st.error("Hata: FastAPI sunucusu (main.py) çalışmıyor! Lütfen önce onu başlatın.")
                except Exception as e:
                    st.error(f"Beklenmeyen bir hata oluştu: {str(e)}")