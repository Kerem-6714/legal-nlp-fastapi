# ⚖️ Yerel Hukuk NLP & Sözleşme Analiz API altyapısı (RAG)

Bu proje, hukuk dökümanlarını (PDF veya metin) yerel bir vektör veri tabanına işleyen, ardından **Ollama (Llama3)** ve **LangChain** kullanarak belgeler üzerinden akıllı soru-cevap ve analiz gerçekleştiren açık kaynaklı bir **FastAPI** arka plan (backend) servisidir.

Proje, verilerinizi tamamen kendi yerel bilgisayarınızda (on-premise) işlediği için **hukuki gizlilik ve KVKK süreçlerine %100 uyumludur.**

## 🚀 Özellikler
* **PDF Yükleme Desteği:** Dijital sözleşme ve hukuk metinlerini doğrudan API'a yükleyebilme.
* **Akıllı RAG (Retrieval-Augmented Generation):** Soruyla ilgili hukuk maddelerini vektör veri tabanından cımbızla çekip modele besleme.
* **Sıfır Halüsinasyon Politikası:** Model, sadece kendisine verilen hukuk metni bağlamında cevap üretir; bilmediği bilgiye uydurma yanıt vermez.
* **Modern API Dokümantasyonu:** Swagger UI üzerinden görsel test imkanı (`/docs`).

## 🛠️ Teknolojiler
* **Framework:** FastAPI
* **LLM Engine:** Ollama (Llama3:8b)
* **Embedding Model:** Sentence-Transformers (`all-MiniLM-L6-v2`)
* **Vector DB:** ChromaDB
* **Orchestration:** LangChain / PyPDF

---

## 💻 Kurulum ve Çalıştırma

### 1. Gereksinimler
Bilgisayarınızda **Ollama**'nın kurulu olması ve `llama3` modelinin çekilmiş olması gerekmektedir:
```bash
ollama run llama3