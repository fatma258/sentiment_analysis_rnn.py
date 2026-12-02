"""
Amaç: 
    -RNN kullanarak duygu analizi gerçekleştirmek.
    -sınıflandırma problemi: restoran yorumları veri seti oluşturalım, etiket : positive ( olumlu ),negative(olumsuz)

Adımlar: 
    1.gerekli kütüphanelerin içeri aktarılması 
    2.restoran yorumları veri seti oluşturma ( chat gpt ile)
    3.metin ön işleme ( prepocessing ):tokenization , padding , label encoding( etiket kodlama),train test split
    4.embeddingİ: word2vec ile sayısal vektörler oluşturma
    5.rnn modeli oluşturma( embedding + simpleRNN + dense layer)
    6.rnn modelinin derlenmesi ve eğitimi 
    7.test seti üzzerinden modelin değerlendirilmesi
    8.user test 


Kurulumlar : 
pip install numpy pandas scikit-learn gensim tensorflow keras_preprocessing
"""

import numpy as np
import pandas as pd 

import tensorflow as tf 
from tensorflow.keras.models import Sequential #base model
from tensorflow.keras.layers import Dense, SimpleRNN, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer #tokenlaştırma

from keras.preprocessing.sequence import pad_sequences #padding
from gensim.models import Word2Vec #word2vec embedding

from sklearn.model_selection import train_test_split #train test split
from sklearn.preprocessing import LabelEncoder #label encoding


#2.veri seti oluşturma 
reviews_data = {
    "text": [
        "The food was amazing, everything was fresh and delicious.",
        "The staff was very friendly and helpful.",
        "I loved the atmosphere of this restaurant.",
        "The pizza was perfectly cooked and tasted great.",
        "The service was excellent and very fast.",
        "The food was delicious and the portions were generous.",
        "This is one of the best restaurants I have ever visited.",
        "The desserts were absolutely wonderful.",
        "The restaurant was clean and beautifully decorated.",
        "The waiter was polite and professional.",
        "I really enjoyed the fresh ingredients.",
        "The prices were reasonable for the quality.",
        "The pasta was perfectly seasoned and delicious.",
        "Everything was excellent from start to finish.",
        "The burgers were juicy and full of flavor.",
        "I had a wonderful dining experience.",
        "The staff made us feel very welcome.",
        "The food arrived hot and tasted fantastic.",
        "The restaurant has a lovely atmosphere.",
        "I would definitely recommend this place.",
        "The chicken was tender and perfectly cooked.",
        "The menu has many delicious options.",
        "The coffee was rich and flavorful.",
        "The service exceeded my expectations.",
        "The food quality was outstanding.",
        "The restaurant was comfortable and relaxing.",
        "The seafood was incredibly fresh.",
        "The portions were large and satisfying.",
        "The staff were attentive throughout our visit.",
        "I will definitely come back again.",
        "The breakfast was fresh and delicious.",
        "The soup was warm and full of flavor.",
        "The restaurant offers great value for money.",
        "The desserts were fresh and beautifully presented.",
        "The waiter was quick and very attentive.",
        "The food was better than I expected.",
        "Everything tasted homemade and fresh.",
        "The dining experience was fantastic.",
        "The steak was cooked exactly as requested.",
        "The restaurant was spotless and welcoming.",
        "The drinks were refreshing and delicious.",
        "The service was friendly and efficient.",
        "I enjoyed every bite of my meal.",
        "The food presentation was beautiful.",
        "This restaurant never disappoints me.",
        "The ingredients were fresh and high quality.",
        "The atmosphere was perfect for dinner.",
        "The staff were kind and respectful.",
        "The menu was creative and interesting.",
        "I had an excellent experience here.",
        "The food was terrible and completely tasteless.",
        "The staff were rude and unprofessional.",
        "Our order arrived very late.",
        "The restaurant was dirty and unpleasant.",
        "The pizza was cold and soggy.",
        "The prices were too expensive for the quality.",
        "I was very disappointed with the food.",
        "The waiter ignored us for almost an hour.",
        "The meat was overcooked and dry.",
        "The portions were extremely small.",
        "The restaurant was noisy and uncomfortable.",
        "The food tasted old and stale.",
        "The service was incredibly slow.",
        "I will never visit this restaurant again.",
        "The table was dirty when we arrived.",
        "The soup was cold and tasteless.",
        "The staff were unfriendly and impatient.",
        "The food was not worth the money.",
        "My order was completely wrong.",
        "The restaurant had a very unpleasant smell.",
        "The chicken was raw inside.",
        "The menu was limited and overpriced.",
        "The coffee tasted bitter and burnt.",
        "We waited too long for our food.",
        "The dessert was dry and flavorless.",
        "The restaurant was poorly maintained.",
        "The waiter was disrespectful to customers.",
        "The food quality was extremely poor.",
        "The drinks were warm and unpleasant.",
        "I had a very disappointing experience.",
        "The pasta was overcooked and mushy.",
        "The tables were sticky and dirty.",
        "The service was awful and disorganized.",
        "The food arrived cold and late.",
        "The restaurant was overcrowded and noisy.",
        "The burger was dry and tasteless.",
        "The staff forgot our order.",
        "The prices were ridiculous.",
        "The ingredients did not taste fresh.",
        "The atmosphere was boring and uncomfortable.",
        "The food was too salty to eat.",
        "The waiter was extremely inattentive.",
        "I regret choosing this restaurant.",
        "The fish smelled bad and tasted awful.",
        "The restaurant was not clean at all.",
        "The portions were disappointing.",
        "The service was rude and slow.",
        "The food was poorly prepared.",
        "Nothing about this restaurant impressed me.",
        "This was one of the worst dining experiences."
    ],

    "labels": [
         #50 positive
        *["positive"] * 50,
        #50 negative
        *["negative"] * 50
]
}

print(len(reviews_data["text"])) #100
print(len(reviews_data["labels"])) #100

#dataframe eçevir
df = pd.DataFrame(reviews_data)
print(df.head())

# metin ön işleme
#tokenization
tokenizer = Tokenizer() #kelimeleri sayısal indekslere çevirir.
tokenizer.fit_on_texts(df["text"]) #kelime sözlüğünü oluşturur.
text_sequences = tokenizer.texts_to_sequences(df["text"]) #yorumlaru sayı dizisine çevirir.
word_index = tokenizer.word_index
print(word_index)
#padding 
"""
max padding uzunluğu = 3
    -test seti üzerinden modelin değerlendirilmesi
        -test seti üzeerinden 
        -modelin değerlendirilmesi 
    -user test
        -user test 0 
"""
max_sequence_len = max(len(seq) for seq in text_sequences)
print(max_sequence_len) 
X = pad_sequences(text_sequences, maxlen=max_sequence_len) #padding işlemi
print(f"giriş verisininin boyutu: {X.shape}") #giriş verisinin boyutu


label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["labels"]) #positive = 1 , negative = 0

#train test split 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#embedding
sentences = [text.split() for text in df["text"]]

#word2vec modeli eğit
embedding_dim = 50
word2vec_model = Word2Vec(sentences, vector_size=embedding_dim, window=5, min_count=1)

#embedding matrisi 
embedding_matrix = np.zeros((len(word_index) + 1, embedding_dim))
for word, idx in word_index.items():
    if word in word2vec_model.wv:
        embedding_matrix[idx] = word2vec_model.wv[word]

print(f"embedding matris : {embedding_matrix}")

#5.rnn modeli oluşturma 
model = Sequential()

#modele embedding katmanı eklenmesi 
model.add(Embedding(input_dim=len(word_index) + 1, #toplam kelime sayısı +1 (yani sıfır değeri)
                    output_dim=embedding_dim, #embedding boyutu(50)
                    weights=[embedding_matrix], #önceden eğitilmiş word2vec embedding matrisini kullan
                    input_length=max_sequence_len,
                    trainable=False))#embedding ağırlıkları sabit kalacak 

#rnn katmanı: units = gizli katman sayısı, return_sequences = sadece son çıktıyı return eder.
model.add(SimpleRNN(units=50, return_sequences=False)) #64 gizli katman sayısı

#output katmanı: 
model.add(Dense(1, activation='sigmoid')) #binary classification için sigmoid aktivasyon fonksiyonu

#compile derleme
model.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"])

#training
model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=2,
    validation_data = (X_test, y_test)

)
#7. test veri seti ile değerlendirme 
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Test Loss: {test_loss} ")
print(f"Test Accuracy: {test_acc} ")


#8.user test 
def classify_sentence(sentence):
    """
    yeni cümle alınır, işleme sokulur ve model sınıflandırmaya çalışır.

    """
    seq = tokenizer.texts_to_sequences([sentence])
    padded_seq = pad_sequences(seq, maxlen=max_sequence_len)

    prediction = model.predict(padded_seq)
    predicted_class = (prediction > 0.5).astype(int)

    label = "positive" if predicted_class[0][0] == 1 else "negative"
    return label

new_sentence = "The food was absolutely fantastic and the service was top-notch!"
result = classify_sentence(new_sentence)
print(result)