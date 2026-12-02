# 🍽️ RNN ile Restoran Yorumlarında Duygu Analizi
 
Bu proje, İngilizce restoran yorumlarını **olumlu (positive)** veya **olumsuz (negative)** olarak sınıflandıran basit bir RNN (Recurrent Neural Network) modelidir. Word2Vec, Embedding ve SimpleRNN kavramlarını uygulamalı olarak öğrenmek amacıyla hazırlanmıştır.
 
## 📌 Proje Akışı
 
1. Gerekli kütüphanelerin içe aktarılması
2. Restoran yorumları veri setinin oluşturulması
3. Metin ön işleme: tokenization, padding, label encoding, train/test split
4. Word2Vec ile kelime vektörlerinin oluşturulması
5. RNN modelinin kurulması
6. Modelin derlenmesi ve eğitilmesi
7. Test seti üzerinde değerlendirme
8. Yeni bir cümle ile kullanıcı testi
## 📊 Veri Seti
 
Veri seti ChatGPT yardımıyla oluşturulmuştur ve doğrudan kodun içinde yer alır.
 
| Özellik | Değer |
|---|---|
| Toplam yorum | 100 |
| Olumlu | 50 |
| Olumsuz | 50 |
| Dil | İngilizce |
| Eğitim / test | %80 / %20 |
 
Örnekler:
 
| Yorum | Etiket |
|---|---|
| The staff was very friendly and helpful. | positive |
| The pizza was cold and soggy. | negative |
 
## ⚙️ Ön İşleme
 
- **Tokenization:** Keras `Tokenizer` ile kelimeler sayısal indekslere çevrilir.
- **Padding:** Tüm diziler en uzun yorumun uzunluğuna (11) tamamlanır.
- **Label encoding:** `negative = 0`, `positive = 1`
- **Embedding:** Veri seti üzerinde Gensim ile 50 boyutlu bir Word2Vec modeli eğitilir.
## 🧠 Model Mimarisi
 
| Katman | Açıklama |
|---|---|
| Embedding | 50 boyutlu, Word2Vec matrisi ile, `trainable=False` |
| SimpleRNN | 50 birim, yalnızca son çıktıyı döndürür |
| Dense | 1 nöron, `sigmoid` aktivasyonu |
 
**Eğitim ayarları:** `adam` optimizer, `binary_crossentropy` kayıp fonksiyonu, 10 epoch, batch size 2.
 
## 🚀 Kurulum ve Çalıştırma
 
Depoyu klonlayın:
 
```bash
git clone https://github.com/KULLANICI_ADI/REPO_ADI.git
cd REPO_ADI
```
 
Gerekli kütüphaneleri kurun:
 
```bash
pip install numpy pandas scikit-learn gensim tensorflow keras_preprocessing
```
 
Projeyi çalıştırın:
 
```bash
python main.py
```
 
## 🧪 Örnek Kullanım
 
```python
new_sentence = "The food was absolutely fantastic and the service was top-notch!"
result = classify_sentence(new_sentence)
print(result)  # çıktı: "positive" veya "negative"
```
 
## ⚠️ Sınırlılıklar
 
- Veri seti çok küçüktür (100 yorum), bu nedenle model genelleme yapmakta zorlanabilir.
- Test seti yalnızca 20 yorumdan oluşur; doğruluk değeri çalıştırmadan çalıştırmaya değişebilir.
- Eğitim sırasında görülmeyen kelimeler yok sayılır.
- Model yalnızca İngilizce yorumlar içindir.
## 🔧 Geliştirme Fikirleri
 
- Word2Vec öncesinde Tokenizer ile aynı ön işlemeyi uygulamak (küçük harf, noktalama temizliği)
- Daha büyük bir veri seti veya önceden eğitilmiş embedding kullanmak
- `SimpleRNN` yerine `LSTM` veya `GRU` denemek
- `train_test_split` içinde `stratify=y` kullanmak
## 🛠️ Kullanılan Teknolojiler
 
Python · TensorFlow / Keras · Gensim · scikit-learn · pandas · NumPy
