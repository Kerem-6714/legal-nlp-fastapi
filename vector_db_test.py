from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def vektor_veri_tabani_testi():
    # 1. Adım: Örnek Hukuk Metni ve Parçalama
    ornek_hukuk_metni = """
    MADDE 5 - TARAFLARIN YÜKÜMLÜLÜKLERİ
    5.1. Yüklenici, işbu sözleşme kapsamındaki hizmetleri basiretli bir tacir gibi yerine getirmekle yükümlüdür. 
    Hizmetlerin aksaması durumunda, doğacak tüm zararlardan münhasıran Yüklenici sorumlu olacaktır.
    5.2. İşveren, Yüklenici'nin talep ettiği bilgi ve belgeleri zamanında sağlamayı kabul eder.
    MADDE 6 - GİZLİLİK VE VERİ KORUMASI
    6.1. Taraflar, işbu sözleşme süresince ve sözleşmenin sona ermesinden itibaren 5 (beş) yıl boyunca, 
    birbirleri hakkında edindikleri hiçbir ticari sırrı veya kişisel veriyi szükség halinde dahi üçüncü kişilerle paylaşamazlar. 
    6.2. İhlal durumunda, ihlal eden taraf diğer tarafın uğradığı tüm doğrudan ve dolayli zararları 
    tazmin etmekle mükelleftir. Bu yükümlülük KVKK mevzuatına tabidir.
    """
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=30)
    parcalar = text_splitter.create_documents([ornek_hukuk_metni])
    
    print(f"{len(parcalar)} adet metin parçası oluşturuldu.")
    print("Embedding modeli Hugging Face üzerinden yükleniyor... (İlk seferde biraz sürebilir)")
    
    # 2. Adım: Çok dilli (Türkçe destekli) hafif bir embedding modeli seçiyoruz
    embedding_modeli = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    print("Parçalar Vektör Veri Tabanına (ChromaDB) kaydediliyor...")
    # 3. Adım: Sanal bir ChromaDB oluşturup verileri gömüyoruz
    vektor_veri_tabani = Chroma.from_documents(parcalar, embedding_modeli)
    print("Kayıt işlemi başarılı!\n")
    
    # 4. Adım: Test Arama (Simülasyon)
    soru = "Gizlilik ihlal edilirse ne olur, cezası nedir?"
    print(f"Soru: '{soru}' için veri tabanında anlamsal arama yapılıyor...")
    
    # Veri tabanında soruya en yakın en alakalı 2 parçayı getir diyoruz
    en_yakin_parcalar = vektor_veri_tabani.similarity_search(soru, k=2)
    
    print("\n--- Bulunan En Alakalı Hukuk Maddeleri ---")
    for i, doc in enumerate(en_yakin_parcalar):
        print(f"[{i+1}. Eşleşme]: {doc.page_content.strip()}")
    print("------------------------------------------")

if __name__ == "__main__":
    vektor_veri_tabani_testi();