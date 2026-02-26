import numpy as np

"""

YAPAY SİNİR AĞI (ANN) - SIFIRDAN NUMPY İLE

Bu kod, bir sinir ağının temel matematiksel işleyişini gösterir.
Sadece numpy kullanılmıştır. 

AKIŞ:
1. Aktivasyon Fonksiyonları  → Nöronların "ateşleme" fonksiyonları
2. Parametre Başlatma       → W (ağırlık) ve b (bias) oluşturma
3. Forward Propagation      → İleri yayılım (tahmin yapma)
4. Loss Hesaplama           → Hatayı ölçme
5. Backward Propagation     → Geri yayılım (gradyan hesaplama)
6. Parametre Güncelleme     → W ve b'yi düzeltme
7. Eğitim Döngüsü           → Hepsini birleştir

"""

# 1. Aktivasyon Fonksiyonlari

#Aktivasyon fonksiyonlari, noronlarin cikislarini belirler.

def sigmoid(z):
    """
    Sigmoid: σ(z) = 1 / (1 + e^(-z))
    
    - Çıktı: 0 ile 1 arası (olasılık gibi)
    - Kullanım: Binary classification çıkış katmanı
    """
    z = np.clip(z, -500, 500)  
    return 1 / (1 + np.exp(-z))

def sigmoid_turevi(z):
    
    """
    Sigmoid Türevi: σ'(z) = σ(z) * (1 - σ(z))
    
    Backprop için gerekli.
    """
    s = sigmoid(z)
    return s * (1 - s)

def relu(z):
    """
    ReLU: f(z) = max(0, z)
    
    - Çıktı: 0 veya pozitif
    - Kullanım: Gizli katmanlar
    - Avantaj: Hesaplama kolaylığı ve gradyan kaybını önleme
    """
    return np.maximum(0, z)

def relu_turevi(z):
    """
    ReLU Türevi: f'(z) = 1 eğer z > 0, yoksa 0
    """
    return (z > 0).astype(float)

def softmax(z):
    """
    Softmax: σ(z)_i = e^(z_i) / Σ e^(z_j)
    
    - Çıktı: Olasılık dağılımı (toplam 1)
    - Kullanım: Multi-class classification çıkış katmanı
    """
    exp_z = np.exp(z-np.max(z, axis=0, keepdims=True)) 
    return exp_z / np.sum(exp_z, axis=0, keepdims=True)


# 2. Loss (Kayip) Fonksiyonlari

#Loss fonksiyonlari modelin ne kadar hata yaptigini olcer. (Amac minimize etmek)

def binary_cross_entropy(y_true, y_pred):
    """
     Binary Cross-Entropy: İkili sınıflandırma için

     BCE = -(1/m) * Σ [y*log(ŷ) + (1-y)*log(1-ŷ)]
    
    - y_true: Gerçek etiket (0 veya 1)
    - y_pred: Tahmin edilen olasılık (0-1 arası)
    """
    eps = 1e-15 #log(0) hatasini onlemek icin
    y_pred = np.clip(y_pred, eps, 1 - eps)
    m = y_true.shape[1] # ornek sayisi
    loss = -(1/m) * np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return loss

def categorical_cross_entropy(y_true, y_pred):
    """
    Categorical Cross-Entropy: Çoklu sınıflandırma için
    
    CCE = -(1/m) * Σ Σ y_ic * log(ŷ_ic)
    
    - y_true: One-hot encoded etiketler
    - y_pred: Softmax çıktısı (olasılıklar)
    """
    eps = 1e-15 
    y_pred = np.clip(y_pred, eps, 1 - eps)
    m = y_true.shape[1]
    loss = -(1/m) * np.sum(y_true * np.log(y_pred))
    return loss

# 3. Parametre Başlatma

# W(weight) : baglantilarin gucu
# b(bias)   : her norona eklenen sabit deger

def parametreleri_baslat(katman_boyutlari):
    """
    Ağırlıkları ve bias'ları başlatır.
    
    Örnek: [2, 4, 1] → 2 giriş, 4 gizli nöron, 1 çıkış
    
    W = random * sqrt(2/n_önceki)
    Bu, gradient vanishing/exploding problemini önler.
    """
    parametreler = {}
    L = len(katman_boyutlari) # toplam katman sayisi

    for l in range(1, L):
        n_onceki = katman_boyutlari[l-1] #onceki katmandaki noron sayisi
        n_simdiki = katman_boyutlari[l] #simdiki katmandaki noron sayisi

        parametreler[f"W{l}"] = np.random.randn(n_simdiki, n_onceki) * np.sqrt(2 / n_onceki)
        parametreler[f"b{l}"] = np.zeros((n_simdiki, 1))

    return parametreler




# 4. Forward Propagation (Ileri Yayilim)

#Veriyi agdan gecirip tahmin yaptirmak
#Her katmanda Z = W.A + b ve A = aktivasyon(Z)

def ileri_yayilim(X, parametreler, gizli_aktivasyon="relu", cikis_aktivasyon="sigmoid"):
    """
    Forward Propagation: Girişten çıkışa doğru hesaplama
    
    Her katman için:
    1. Z = W · A_önceki + b  
    2. A = aktivasyon(Z)      
    
    Returns:
        A_son: Son katmanın çıktısı (tahmin)
        cache: Backprop için saklanan değerler
    """

    cache = {} # geri yayilim icin degerleri saklayacak oldugumuz yer.
    A = X # Ilk aktivasyon girdi verisi
    L = len(parametreler) // 2 # katman sayisi (W ve b ciftleri)


    # Gizli katmanlar (Hidden layers)
    for l in range(1, L):
        A_onceki = A
        W = parametreler[f"W{l}"]
        b = parametreler[f"b{l}"]

        #Lineer : Z = W.A + b
        Z = np.dot(W, A_onceki) + b

        # Aktivasyon
        if gizli_aktivasyon == "relu":
            A = relu(Z)
        elif gizli_aktivasyon == "sigmoid":
            A = sigmoid(Z)

        # Cache'e kaydet
        cache[f"A{l-1}"] = A_onceki
        cache[f"Z{l}"] = Z

    # Cikis katmani (Output layer)
    W = parametreler[f"W{L}"]
    b = parametreler[f"b{L}"]
    Z = np.dot(W, A) + b 

    if cikis_aktivasyon == "sigmoid":
        A_son = sigmoid(Z)
    elif cikis_aktivasyon == "softmax":
        A_son = softmax(Z)

    cache[f"A{L-1}"] = A
    cache[f"Z{L}"] = Z

    return A_son, cache

# 5. Backward Propagation (Geri Yayilim)

#Loss`un her parametreye gore turevini (gradyan) hesapliyoruz.
#Bu gradyanlar, parametleri nasil guncelleyecegimizi soyluyor.

def geri_yayilim(A_son, Y, cache, parametreler, gizli_aktivasyon="relu", cikis_aktivasyon="sigmoid"):
    gradyanlar = {}
    m = Y.shape[1]
    L = len(parametreler) // 2

    # Çıkış katmanı
    dZ = A_son - Y
    A_onceki = cache[f"A{L-1}"]  
    gradyanlar[f"dW{L}"] = (1/m) * np.dot(dZ, A_onceki.T)
    gradyanlar[f"db{L}"] = (1/m) * np.sum(dZ, axis=1, keepdims=True)
    dA_onceki = np.dot(parametreler[f"W{L}"].T, dZ)

    # Gizli katmanlar
    for l in reversed(range(1, L)):
        Z = cache[f"Z{l}"]
        
        if gizli_aktivasyon == "relu":
            dZ = dA_onceki * relu_turevi(Z)
        elif gizli_aktivasyon == "sigmoid":
            dZ = dA_onceki * sigmoid_turevi(Z)

        A_onceki = cache[f"A{l-1}"]  
        
        gradyanlar[f"dW{l}"] = (1/m) * np.dot(dZ, A_onceki.T)
        gradyanlar[f"db{l}"] = (1/m) * np.sum(dZ, axis=1, keepdims=True)
        dA_onceki = np.dot(parametreler[f"W{l}"].T, dZ)

    return gradyanlar

# 6. Parametre Güncelleme (Gradient Descent)

#Parametreleri gradyanin tersi yonunde guncelle
# W = W - öğrenme_hızı * dW
def parametreleri_guncelle(parametreler, gradyanlar, ogrenme_orani):
    """
    Gradient Descent ile parametreleri güncelle.
    
    Güncelleme kuralı:
        W = W - α * dW
        b = b - α * db
    
    α (alpha) = learning rate (öğrenme oranı)
    """

    L = len(parametreler) // 2 

    for l in range(1, L + 1):
        parametreler[f"W{l}"] -= ogrenme_orani * gradyanlar[f"dW{l}"]
        parametreler[f"b{l}"] -= ogrenme_orani * gradyanlar[f"db{l}"]

    return parametreler


# 7. Eğitim Döngüsü

#Tum adimlari bir araya getirip modeli egitiyoruz.

def modeli_egit(X, Y, katman_boyutlari, ogrenme_orani=0.01, iterasyon=1000, 
                gizli_aktivasyon="relu", cikis_aktivasyon="sigmoid", 
                loss_tipi="binary_cross_entropy", yazdir=True):
    """
    Sinir ağını eğit.
    
    Args:
        X: Giriş verisi (özellik_sayısı, örnek_sayısı)
        Y: Etiketler (çıkış_sayısı, örnek_sayısı)
        katman_boyutlari: [giriş, gizli1, gizli2, ..., çıkış]
        ogrenme_orani: α değeri (küçük → yavaş öğrenme, büyük → kararsız)
        iterasyon: Eğitim döngüsü sayısı
    
    Returns:
        parametreler: Eğitilmiş W ve b değerleri
        loss_gecmisi: Her iterasyondaki loss değerleri
    """
   
    np.random.seed(42) # Tekrarlanabilirlik için sabit deger

    # Parametreleri başlat
    parametreler = parametreleri_baslat(katman_boyutlari)
    loss_gecmisi = []

    # Eğitim döngüsü
    for i in range(iterasyon):
        #Forward propagation (Tahmin)
        A_son, cache = ileri_yayilim(X, parametreler, gizli_aktivasyon, cikis_aktivasyon)
        cache["A0"] = X  # giris verisinide sakla

        #loss hesaplama
        if loss_tipi == "binary_cross_entropy":
            loss = binary_cross_entropy(Y, A_son)
        elif loss_tipi == "categorical_cross_entropy":
            loss = categorical_cross_entropy(Y, A_son)

        # Backward propagation (Gradyan)
        gradyanlar = geri_yayilim(A_son, Y, cache, parametreler, gizli_aktivasyon, cikis_aktivasyon)

        # Parametre guncelleme
        parametreler = parametreleri_guncelle(parametreler, gradyanlar, ogrenme_orani)

        #Ilerlemeyi kaydetmek ve yazdirmak
        if i % 100 == 0:
            loss_gecmisi.append(loss)
            if yazdir:
                print(f"Iterasyon {i:4d}, Loss: {loss:.6f}")
    
    return parametreler, loss_gecmisi


def tahmin_yap(X, parametreler, gizli_aktivasyon="relu", cikis_aktivasyon="sigmoid"):
    """

    Egitilmis model ile tahmin yapmak.

    """
    A_son, _ = ileri_yayilim(X, parametreler, gizli_aktivasyon, cikis_aktivasyon)

    if cikis_aktivasyon == "sigmoid":
        return (A_son > 0.5).astype(int)  # Binary classification için
    elif cikis_aktivasyon == "softmax":
        tahminler = np.argmax(A_son, axis=0)  # Multi-class classification için

    return tahminler


def dogruluk_hesapla(tahminler, Y):
    """

     Accuracy (dogruluk) hesapla.

    """
    if Y.shape[0] >1 :  # Multi-class classification
        Y = np.argmax(Y, axis=0)

    return np.mean(tahminler.flatten() == Y.flatten())


# ORNEK KULLANIM:

if __name__ == "__main__":

    print("ANN (YAPAY SINIR AGI) - NUMPY ILE SIFIRDAN")


    # XOR PROBLEMİ
    # XOR Linear olarak ayrilamaz, sinir agi gerekir.

    print("XOR PROBLEMİ ICIN EGITIM")
    print("    0 XOR 0 = 0")
    print("    0 XOR 1 = 1")
    print("    1 XOR 0 = 1")
    print("    1 XOR 1 = 0")

    #Veri : Her sutun bir ornegimiz olsun
    X_xor = np.array([
        [0, 0, 1, 1], # x1
        [0, 1, 0, 1]  # x2
    ])

    Y_xor = np.array([[0, 1, 1, 0]])  # y


    #Model mimarisi : 2 giris -> 4 gizli -> 1 cikis

    katmanlar = [2, 4, 1]

    print(f"Mimari: {katmanlar}")
    print(f"Giris boyutu: {X_xor.shape} Cikis boyutu: {Y_xor.shape}")
    print("Egitim basliyor...   ")
    print("-" * 40)

    parametreler, loss_gecmisi = modeli_egit(
        X_xor, Y_xor,
        katman_boyutlari=katmanlar,
        ogrenme_orani=0.5,
        iterasyon=5000,
        gizli_aktivasyon="relu",
        cikis_aktivasyon="sigmoid",
        loss_tipi="binary_cross_entropy"
    )

    #Test etmek
    tahminler = tahmin_yap(X_xor, parametreler, "relu", "sigmoid")
    dogruluk = dogruluk_hesapla(tahminler, Y_xor)

    print("-" * 40)
    print(f"Gercek: {Y_xor.flatten()}")
    print(f"Tahmin: {tahminler.flatten()}")
    print(f"Dogruluk: {dogruluk * 100:.2f}%")
    

    # Ornek 2 : Multi-class classification 

    print("-" * 40)
    print("MULTI-CLASS PROBLEM ICIN EGITIM")
    
    np.random.seed(42)
    n = 30 # her sinif icin ornek sayisi
    
    # 3 sinifli veri seti 
    sinif1 = np.random.randn(2, n) + np.array([[0], [0]])  
    sinif2 = np.random.randn(2, n) + np.array([[4], [0]])
    sinif3 = np.random.randn(2, n) + np.array([[2], [4]])

    X_multi = np.hstack([sinif1, sinif2, sinif3])  # (2, 90)

    #One-hot encoding ile etiketler
    Y_multi = np.zeros((3, 3*n))  # (3, 90)
    Y_multi[0, :n] = 1  # Sinif 1
    Y_multi[1, n:2*n] = 1  # Sinif 2
    Y_multi[2, 2*n:] = 1  # Sinif 3

    # model: mimarisi 2 giris -> 8 hidden layer -> 3 cikis
    katmanlar_multi = [2, 8, 3]

    print(f"Mimari: {katmanlar_multi}")
    print(f"Giris boyutu: {X_multi.shape} Cikis boyutu: {Y_multi.shape}")
    print("Egitim basliyor...   ")
    print("-" * 40)

    parametreler_multi, loss_gecmisi = modeli_egit(
        X_multi, Y_multi,
        katman_boyutlari=katmanlar_multi,
        ogrenme_orani=0.1,
        iterasyon=2000,
        gizli_aktivasyon="relu",
        cikis_aktivasyon="softmax",
        loss_tipi="categorical_cross_entropy"
    )

    tahminler_multi = tahmin_yap(X_multi, parametreler_multi, gizli_aktivasyon="relu", cikis_aktivasyon="softmax")
    dogruluk_multi = dogruluk_hesapla(tahminler_multi, Y_multi)

    print("-" * 40)
    print(f"Dogruluk: {dogruluk_multi * 100:.2f}%")

    print("Egitim tamamlandi.")
