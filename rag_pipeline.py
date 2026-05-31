import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
import os

def pdf_metne_cevir(pdf_yolu):
    # PDF dosyasını okuyup içindeki metni çıkaran fonksiyon
    loader = PyPDFLoader(pdf_yolu)
    sayfalar = loader.load()
    
    tam_metin = ""
    for sayfa in sayfalar:
        tam_metin += sayfa.page_content + "\n"
        
    return tam_metin

def tam_rag_sistemi(dokuman, kullanici_sorusu):
    print("1. Adım: Doküman parçalanıyor...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
    parcalar = text_splitter.create_documents([dokuman])
    
    print("2. Adım: Embedding modeli yükleniyor ve Vektör DB kuruluyor...")
    embedding_modeli = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # Yerelde geçici bir bellek üstünde DB oluşturuyoruz
    vektor_db = Chroma.from_documents(parcalar, embedding_modeli)
    
    print("3. Adım: Soru ile ilgili hukuk maddeleri aranıyor...")
    en_yakın_maddeler = vektor_db.similarity_search(kullanici_sorusu, k=4)
    
    # Bulunan maddeleri tek bir metin haline getiriyoruz (Buna 'Context' denir)
    bulunan_baglam = "\n".join([doc.page_content for doc in en_yakın_maddeler])
    
    print("4. Adım: Bilgiler Llama3'e gönderiliyor ve analiz üretiliyor...\n")
    
    # RAG Sisteminin kalbi: Prompt Engineering
    sistem_talimati = (
        "Sen profesyonel bir hukuk danışmanısın. Sana aşağıda 'BAĞLAM' başlığı altında "
        "bir sözleşmeden alınmış maddeler verilecek. Sadece ve sadece bu maddelere dayanarak "
        "kullanıcının sorusunu yanıtla. Eğer sorunun cevabı bu maddelerde yoksa, uydurma, "
        "bilmediğini ve sözleşmede bu konudan bahsedilmediğini belirt. Yanıtını maddeler halinde ve hukuki dille yaz."
    )
    
    gonderilecek_mesaj = f"BAĞLAM:\n{bulunan_baglam}\n\nSORU:\n{kullanici_sorusu}"
    
    mesajlar = [
        {'role': 'system', 'content': sistem_talimati},
        {'role': 'user', 'content': gonderilecek_mesaj}
    ]
    
    # Ollama çağrısı
    yanit = ollama.chat(model='llama3', messages=mesajlar)
    return yanit['message']['content'], bulunan_baglam

if __name__ == "__main__":
    # Test için kullanacağımız örnek sözleşme metni
    sozlesme = """
    MADDE 8 - CEZAİ ŞART
    8.1. Yüklenici işi zamanında teslim etmezse, gecikilen her gün için toplam sözleşme bedelinin %0.5'i (yüzde sıfır noktası beş) oranında gecikme cezası ödemeyi kabul eder.
    8.2. Bu ceza, hiçbir ihbara gerek kalmaksızın İşveren tarafından Yüklenici'nin hakedişinden kesilir.
    MADDE 9 - SÖZLEŞMENİN FESHİ
    9.1. Taraflardan biri yükümlülüklerini ihlal ederse, diğer taraf 15 gün önceden yazılı ihbarda bulunarak sözleşmeyi tek taraflar olarak feshedebilir.
    """
    
    soru = "İş teslimi gecikirse ne kadar para cezası ödenir?"
    
    final_yanit, kullanılan_referans = tam_rag_sistemi(sozlesme, soru)
    
    print("=================== LLAMA3 HUKUKİ ANALİZİ ===================")
    print(final_yanit)
    print("=============================================================\n")
    print("👉 Modelin Analiz Yaparken Referans Aldığı Orijinal Maddeler:")
    print(kullanılan_referans)