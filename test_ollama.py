import ollama

def hukuki_danisman_test():
    print("Ollama ile bağlantı kuruluyor... (Llama3 çağrılıyor)")
    
    # Modele göndereceğimiz mesaj geçmişi (System prompt + Kullanıcı sorusu)
    mesajlar = [
        {
            'role': 'system',
            'content': 'Sen deneyimli bir hukukçusun. Sana verilen metinleri veya soruları hukuki terminolojiye uygun, net, analitik ve objektif bir şekilde yanıtlamalısın. Türkçe dil bilgisi kurallarına çok dikkat et.'
        },
        {
            'role': 'user',
            'content': 'Bir sözleşmede "Mücbir Sebep" (Force Majeure) maddesi neden önemlidir? Kısaca açıklar mısın?'
        }
    ]
    
    try:
        # Ollama API'ına istek atıyoruz
        yanit = ollama.chat(model='llama3', messages=mesajlar)
        
        print("\n--- Modelin Hukuki Analizi --- \n")
        print(yanit['message']['content'])
        print("\n-------------------------------")
        
    except Exception as e:
        print(f"Bir hata oluştu! Ollama'nın arka planda çalıştığından emin ol. Hata: {e}")

if __name__ == "__main__":
    hukuki_danisman_test()