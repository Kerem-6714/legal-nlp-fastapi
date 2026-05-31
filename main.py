from fastapi import FastAPI, HTTPException, UploadFile, File, Form
import shutil
import os
from rag_pipeline import tam_rag_sistemi, pdf_metne_cevir

app = FastAPI(
    title="Açık Kaynak Hukuk NLP API",
    description="Sözleşme analizi ve hukuki soru-cevap yapan yerel RAG API altyapısı.",
    version="1.2.0"
)

@app.get("/")
def ana_sayfa():
    return {"mesaj": "Hukuk NLP API Aktif!", "dokumantasyon": "/docs"}

# GÜNCELLENMİŞ PDF ANALİZ ENDPOINT'İ
@app.post("/v1/analyze-pdf")
async def pdf_analiz_yap(
    soru: str = Form(...),              # Kullanıcının sorusu form verisi olarak gelir
    dosya: UploadFile = File(...)       # Yüklenecek PDF dosyası
):
    # Dosya uzantısı kontrolü
    if not dosya.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Lütfen sadece PDF dosyası yükleyin.")
        
    # Geçici bir dosya yolu oluşturup yüklenen PDF'i yerelde saklıyoruz
    gecici_pdf_yolu = f"gecici_{dosya.filename}"
    with open(gecici_pdf_yolu, "wb") as buffer:
        shutil.copyfileobj(dosya.file, buffer)
        
    try:
        # 1. Adım: PDF'i düz metne çevir
        dokuman_metni = pdf_metne_cevir(gecici_pdf_yolu)
        
        # GÜVENLİK KONTROLÜ: Eğer PDF boşsa veya taranmış resimse hata dön
        if not dokuman_metni or not dokuman_metni.strip():
            raise HTTPException(
                status_code=400, 
                detail="Yüklediğiniz PDF'ten metin okunamadı. Lütfen taranmış resim olmayan, yazıların seçilebildiği dijital bir PDF belgesi yükleyin."
            )
        
        print(f"PDF Başarıyla Okundu ({len(dokuman_metni)} karakter). RAG motoruna gönderiliyor...")
        
        # 2. Adım: Mevcut RAG sistemimizi bu metinle çalıştır
        final_yanit, kullanilan_referans = tam_rag_sistemi(
            dokuman=dokuman_metni, 
            kullanici_sorusu=soru
        )
        
        return {
            "dosya_adi": dosya.filename,
            "analiz_sonucu": final_yanit,
            "referans_alınan_maddeler": kullanilan_referans,
            "status": "success"
        }
        
    except HTTPException as he:
        # FastAPI'nin kendi fırlattığı hataları doğrudan aktar
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF işlenirken beklenmeyen bir hata oluştu: {str(e)}")
        
    finally:
        # Sunucuda çöp birikmemesi için geçici PDF dosyasını her halükarda temizle
        if os.path.exists(gecici_pdf_yolu):
            os.remove(gecici_pdf_yolu)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)