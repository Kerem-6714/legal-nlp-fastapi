from langchain_text_splitters import RecursiveCharacterTextSplitter

def metin_parçalama_testi():
    # Örnek bir uzun hukuk metni (Gerçek bir sözleşmeden alınma)
    ornek_hukuk_metni = """
    MADDE 5 - TARAFLARIN YÜKÜMLÜLÜKLERİ
    5.1. Yüklenici, işbu sözleşme kapsamındaki hizmetleri basiretli bir tacir gibi yerine getirmekle yükümlüdür. 
    Hizmetlerin aksaması durumunda, doğacak tüm zararlardan münhasıran Yüklenici sorumlu olacaktır.
    5.2. İşveren, Yüklenici'nin talep ettiği bilgi ve belgeleri zamanında sağlamayı kabul eder.
    MADDE 6 - GİZLİLİK VE VERİ KORUMASI
    6.1. Taraflar, işbu sözleşme süresince ve sözleşmenin sona ermesinden itibaren 5 (beş) yıl boyunca, 
    birbirleri hakkında edindikleri hiçbir ticari sırrı veya kişisel veriyi üçüncü kişilerle paylaşamazlar. 
    6.2. İhlal durumunda, ihlal eden taraf diğer tarafın uğradığı tüm doğrudan ve dolaylı zararları 
    tazmin etmekle mükelleftir. Bu yükümlülük KVKK mevzuatına tabidir.
    """
    
    print("Metin parçalama işlemi başlıyor...\n")
    
    # NLP için en ideal parçalayıcılardan biri: RecursiveCharacterTextSplitter
    # Önce paragraflara (\n\n), sonra cümlelere (\n, .), en son kelimelere bakar.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,     # Her bir parçanın maksimum karakter sınırı
        chunk_overlap=30,   # Parçaların birbiriyle kesişme noktası (Bağlam kaybolmasın diye)
        separators=["\n\n", "\n", " ", ""]
    )
    
    # Metni parçalara bölüyoruz
    parcalar = text_splitter.create_documents([ornek_hukuk_metni])
    
    # Sonuçları ekrana yazdıralım
    for i, parca in enumerate(parcalar):
        print(f"--- PARÇA {i+1} ---")
        print(parca.page_content.strip())
        print("-" * 20 + "\n")

if __name__ == "__main__":
    metin_parçalama_testi()