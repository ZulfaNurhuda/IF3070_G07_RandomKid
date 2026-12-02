<div align="center">

<img src="assets/logo.svg" alt="Logo Random Kid" width="120">

# Random Kid

Klasifikasi situs phishing dan regresi rating pemain sepak bola dengan algoritma *supervised learning* yang diimplementasikan dari nol.

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027, Kelompok 07

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org)
[![pandas](https://img.shields.io/badge/pandas-3.1-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-pembanding-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org)
[![Conventional Commits](https://img.shields.io/badge/Conventional_Commits-1.0.0-FE5196?style=flat-square&logo=conventionalcommits&logoColor=white)](https://www.conventionalcommits.org/en/v1.0.0/)

[Deskripsi](#deskripsi) · [Struktur Repositori](#struktur-repositori) · [Setup](#setup) · [Panduan Penggunaan](#panduan-penggunaan) · [Algoritma](#algoritma) · [Hasil Eksperimen](#hasil-eksperimen) · [Pembagian Tugas](#pembagian-tugas) · [Referensi](#referensi)

</div>

---

## Deskripsi

Random Kid menyelesaikan dua kasus *supervised learning* dari data tabular:

1. **Klasifikasi phishing.** Memperkirakan peluang sebuah URL merupakan situs phishing dari 81 fitur struktur URL, domain, teks, dan konten halaman. Data latih berisi 8.021 baris dan data uji 3.409 baris. Metrik evaluasinya ROC AUC.
2. **Regresi rating pemain.** Memperkirakan rating keseluruhan pemain sepak bola (47 sampai 91) dari 48 atribut profil, teknis, fisik, dan kiper. Data latih berisi 12.883 baris dan data uji 5.522 baris. Metrik evaluasinya RMSE.

Seluruh model diimplementasikan dari nol dengan NumPy. scikit-learn hanya dipakai sebagai pembanding. Setiap keputusan *preprocessing* dan *hyperparameter* diambil dari *5-fold cross-validation* pada *training set*, sedangkan *validation set* hanya dipakai untuk evaluasi akhir.

### Cakupan

- Lima algoritma dari nol: KNN, *Decision Tree Learning* (ID3, C4.5, dan CART), *Logistic Regression* (L1, L2, dan *Elastic Net*), Naive Bayes beserta *k-dependence Bayesian classifier* (KDB), dan *Linear Regression* (L1 dan L2).
- *Decision tree* menangani fitur numerik, kategorikal, dan nilai kosong secara langsung.
- *Preprocessing* lengkap: *cleaning*, imputasi dengan indikator nilai kosong, *encoding*, standarisasi, RankGauss, konstruksi atribut, seleksi fitur berbasis *mutual information*, dan PCA.
- Perbandingan setiap model dengan padanannya di scikit-learn.
- Model dapat disimpan dan dimuat ulang.
- Bonus: gambar percabangan *tree* dengan parameter *top-N*, video kontur *log-loss* beserta lintasan parameter, graf hubungan fitur Naive Bayes dan KDB, serta *cost-sensitive classification*.

---

## Struktur Repositori

```
.
├── src/
│   ├── models/             KNN, DTL, Logistic Regression, Naive Bayes, Linear Regression
│   ├── preprocessing/      cleaning, transformasi, konstruksi atribut, seleksi fitur, PCA, pipeline
│   ├── evaluation/         cross-validation dan biaya klasifikasi
│   ├── visualization/      gambar tree, graf Naive Bayes, video kontur log-loss, plot evaluasi
│   └── notebooks/
│       ├── classification/ main.ipynb dan satu notebook per algoritma
│       └── regression/     main.ipynb dan satu notebook per algoritma
├── data/
│   ├── classification/     train.csv dan test.csv phishing
│   └── regression/         train.csv dan test.csv rating pemain
├── output/
│   ├── figures/            gambar dan video
│   ├── models/             model tersimpan (.pkl)
│   └── submissions/        berkas submission Kaggle
├── docs/                   laporan (PDF)
└── assets/                 logo
```

---

## Setup

1. Pasang *prerequisites* berikut:
   - [Git](https://git-scm.com/downloads)
   - [Python](https://www.python.org/downloads/) 3.14

2. *Clone* repositori, lalu masuk ke foldernya:

   ```bash
   git clone https://github.com/ZulfaNurhuda/IF3070_G07_RandomKid.git
   cd IF3070_G07_RandomKid
   ```

3. Buat *virtual environment*, lalu pasang dependensinya:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   Pada Linux atau macOS, aktivasi memakai `source .venv/bin/activate`.

---

## Panduan Penggunaan

> [!NOTE]
> **TL;DR**
>
> ```bash
> # Buka semua notebook di browser
> jupyter notebook src/notebooks
>
> # Jalankan ulang notebook utama tanpa membuka browser
> jupyter nbconvert --to notebook --execute --inplace src/notebooks/classification/main.ipynb
> jupyter nbconvert --to notebook --execute --inplace src/notebooks/regression/main.ipynb
> ```

### Notebook

Semua notebook mencari *root* repositori sendiri, jadi bisa dijalankan dari folder mana pun di dalam repositori. *Seed* ditetapkan di awal setiap notebook agar hasilnya dapat direproduksi.

| Notebook | Isi | Menulis ke |
|---|---|---|
| [`classification/main.ipynb`](src/notebooks/classification/main.ipynb) | alur lengkap klasifikasi: eksplorasi data, *preprocessing*, keempat model, evaluasi, *cost-sensitive classification*, perbandingan scikit-learn, dan *submission* | `submissions/classification.csv`, `models/classification/final_knn.pkl`, `figures/classification/cost_threshold.png` |
| [`classification/knn.ipynb`](src/notebooks/classification/knn.ipynb) | *tuning* k, metrik jarak, dan bobot | `models/classification/knn.pkl` |
| [`classification/decision_tree.ipynb`](src/notebooks/classification/decision_tree.ipynb) | ID3, C4.5, CART, pengaruh *pruning*, dan gambar *tree* | `models/classification/decision_tree_*.pkl`, `figures/classification/tree_*.png` |
| [`classification/logistic_regression.ipynb`](src/notebooks/classification/logistic_regression.ipynb) | regularisasi, *full batch* vs *mini-batch* vs *stochastic gradient descent*, dan video kontur *log-loss* | `models/classification/logistic_regression.pkl`, `figures/classification/loss_contour_*.mp4` |
| [`classification/naive_bayes.ipynb`](src/notebooks/classification/naive_bayes.ipynb) | Naive Bayes, KDB, dan graf hubungan fitur | `models/classification/naive_bayes.pkl`, `models/classification/kdb.pkl`, `figures/classification/*_graph.png` |
| [`regression/main.ipynb`](src/notebooks/regression/main.ipynb) | alur lengkap regresi: eksplorasi data, *preprocessing*, ketiga model, evaluasi, perbandingan scikit-learn, analisis galat, dan *submission* | `submissions/regression.csv`, `models/regression/final_linear_regression.pkl`, `figures/regression/regression_*.png` |
| [`regression/linear_regression.ipynb`](src/notebooks/regression/linear_regression.ipynb) | *learning rate*, kurva *loss*, dan *batch* vs *mini-batch* | `models/regression/linear_regression.pkl`, `figures/regression/linear_regression_validation.png` |
| [`regression/decision_tree.ipynb`](src/notebooks/regression/decision_tree.ipynb) | CART regresi, batas kedalaman, dan gambar *tree* | `models/regression/decision_tree_regression.pkl`, `figures/regression/*tree*.png` |
| [`regression/knn.ipynb`](src/notebooks/regression/knn.ipynb) | metrik jarak, bobot, dan pilihan fitur | `models/regression/knn_regression.pkl`, `figures/regression/knn_regression_validation.png` |

Semua *path* pada kolom terakhir berada di bawah `output/`.

### Memakai model dari kode

Setiap model memiliki antarmuka `fit`, `predict`, `save`, dan `load`, dan model klasifikasi juga memiliki `predict_proba`. Masukan `X` berupa matriks numerik 2 dimensi.

```python
import sys
sys.path.insert(0, "src")

import pandas as pd
from models.knn import KNN
from preprocessing.pipeline import phishing_pipeline

train = pd.read_csv("data/classification/train.csv", dtype={"id": str})
features, target = train.drop(columns=["id", "target"]), train["target"].to_numpy()

pipeline = phishing_pipeline(60)
X = pipeline.fit_transform(features, target).to_numpy(float)
model = KNN(21, metric="manhattan", weights="distance").fit(X, target)

model.save("output/models/classification/contoh_knn.pkl")
restored = KNN.load("output/models/classification/contoh_knn.pkl")
```

> [!WARNING]
> Model disimpan dengan `pickle`, yang dapat menjalankan kode saat dimuat. Muat hanya berkas `.pkl` yang berasal dari repositori ini.

#### Parameter model

| Kelas | Parameter | *Default* | Keterangan |
|---|---|---|---|
| `KNN` | `n_neighbors` | `5` | jumlah tetangga |
| | `task` | `"classification"` | `"classification"` atau `"regression"` |
| | `metric` | `"euclidean"` | `"euclidean"` atau `"manhattan"` |
| | `weights` | `"uniform"` | `"uniform"` atau `"distance"` (bobot 1/jarak) |
| | `class_weight` | `None` | bobot per kelas, misalnya `{0: 1, 1: 2}` |
| `DecisionTree` | `criterion` | `"cart"` | `"id3"`, `"c45"`, atau `"cart"`. Regresi hanya dengan `"cart"` |
| | `task` | `"classification"` | `"classification"` atau `"regression"` |
| | `max_depth` | `None` | kedalaman maksimum |
| | `min_samples_split` | `2` | jumlah data minimum agar simpul dipecah |
| | `min_samples_leaf` | `1` | jumlah data minimum di setiap daun |
| | `ccp_alpha` | `0.0` | *cost-complexity pruning* |
| | `confidence` | `0.25` | tingkat kepercayaan *pessimistic pruning* C4.5 |
| | `categorical_features` | `()` | indeks kolom kategorikal |
| | `class_weight` | `None` | bobot per kelas |
| `LogisticRegression` | `penalty` | `None` | `None`, `"l1"`, `"l2"`, atau `"elasticnet"` |
| | `alpha` | `0.0` | kekuatan regularisasi |
| | `l1_ratio` | `0.5` | porsi L1 pada *Elastic Net* |
| | `learning_rate` | `0.1` | laju *gradient descent* |
| | `n_iterations` | `1000` | jumlah *epoch* |
| | `batch_size` | `None` | `None` untuk *full batch*, bilangan bulat untuk *mini-batch*, `1` untuk *stochastic* |
| | `class_weight` | `None` | bobot per kelas |
| | `store_history` | `False` | simpan lintasan parameter untuk video kontur |
| `NaiveBayes` | `k` | `0` | `0` untuk Naive Bayes, `k >= 1` untuk KDB dengan maksimal k *parent* fitur |
| | `alpha` | `1.0` | *Laplace smoothing* |
| | `var_smoothing` | `1e-9` | penambah variansi fitur Gaussian |
| | `max_categories` | `10` | fitur dengan nilai unik sebanyak ini atau kurang dianggap kategorikal |
| | `n_bins` | `5` | jumlah bin kuantil untuk fitur kontinu pada KDB |
| | `m_estimate` | `1.0` | *m-estimate smoothing* tabel peluang KDB |
| | `class_weight` | `None` | bobot per kelas |
| `LinearRegression` | `penalty` | `None` | `None`, `"l1"`, atau `"l2"`. Bias tidak ikut diregularisasi |
| | `alpha` | `0.0` | kekuatan regularisasi |
| | `learning_rate` | `0.01` | laju *gradient descent* |
| | `n_iterations` | `1000` | jumlah *epoch* |
| | `batch_size` | `None` | `None` untuk *batch*, bilangan bulat untuk *mini-batch* |
| | `solver` | `"gd"` | `"gd"` atau `"normal"` (*normal equation*, sebagai pembanding) |

---

## Algoritma

### Preprocessing

*Pipeline* di-fit hanya pada data latih, lalu dipakai untuk mentransformasi data validasi dan data uji. Data latih dan data uji tidak pernah digabungkan.

| *Pipeline* | Langkah | Dipakai oleh |
|---|---|---|
| `phishing_pipeline(n)` | `PhishingCleaner`, `Imputer`, `RankGauss`, `FeatureSelector(n)` | KNN dan Logistic Regression |
| `phishing_tree_pipeline()` | `PhishingCleaner` | DTL dan Naive Bayes |
| `player_pipeline()` | `PlayerCleaner`, `Imputer`, `PlayerFeatures`, `OneHotEncoder`, `StandardScaler` | Linear Regression dan KNN |
| `player_tree_pipeline()` | `PlayerCleaner`, `OrdinalEncoder` | CART regresi |

- **`PhishingCleaner`** membatasi `laporan_statistik` menjadi 0 atau 1, dan mengubah nilai `-1` pada `usia_domain` dan `durasi_registrasi_domain` menjadi nilai kosong.
- **`PlayerCleaner`** membulatkan `level_liga` dan menyederhanakan `tipe_badan` menjadi Kekar, Kurus, Normal, dan Unik.
- **`Imputer`** mengisi median untuk fitur numerik dan kategori `Tidak diketahui` untuk fitur kategorikal, lalu menambah kolom indikator `_kosong` untuk setiap fitur yang memiliki nilai kosong.
- **`RankGauss`** memetakan setiap fitur ke distribusi normal berdasarkan kuantilnya, sehingga fitur yang sangat miring tidak mendominasi jarak.
- **`FeatureSelector`** mengurutkan fitur menurut *mutual information* terhadap target dan mengambil n teratas.
- **`PlayerFeatures`** menambah log nilai uang, kuadrat atribut, fitur usia muda, dan interaksi posisi dengan atribut utama.

### Model

- **KNN** mencari k tetangga terdekat dengan jarak Euclidean atau Manhattan. Probabilitas kelas adalah suara tetangga, opsional dibobot 1/jarak. Pada regresi, prediksinya rata-rata target tetangga.
- **DTL** menumbuhkan *tree* secara rekursif. ID3 memakai *information gain*, C4.5 memakai *gain ratio* dengan *pessimistic pruning*, dan CART memakai Gini untuk klasifikasi serta variansi untuk regresi. Data dengan nilai kosong pada fitur pemecah diteruskan ke semua cabang dengan bobot sebanding ukuran cabang.
- **Logistic Regression** meminimalkan *log-loss* dengan *gradient descent*. Penalti L2 ditambahkan pada gradien, penalti L1 diterapkan dengan *soft-thresholding* setelah setiap langkah, dan *Elastic Net* menggabungkan keduanya sesuai `l1_ratio`.
- **Naive Bayes** memakai distribusi Gaussian untuk fitur kontinu dan tabel frekuensi untuk fitur kategorikal. **KDB** melonggarkan asumsi independensi dengan memberi setiap fitur hingga k fitur *parent* yang dipilih dari *conditional mutual information* [[7]](#referensi).
- **Linear Regression** meminimalkan *mean squared error* dengan *batch* atau *mini-batch gradient descent* pada fitur yang distandarisasi. *Normal equation* disediakan sebagai pembanding.

---

## Hasil Eksperimen

### Klasifikasi phishing

AUC *5-fold cross-validation* pada *training set* dan hasil pada *validation set* (1.605 baris), dengan ambang 0,5.

| Model | AUC CV | AUC validasi | Akurasi | F1 |
|---|---:|---:|---:|---:|
| **KNN** (k=21, Manhattan, bobot jarak, 60 fitur) | **0,9847 ± 0,0030** | **0,9852** | 0,9371 | 0,9363 |
| KDB (k=3) | 0,9842 ± 0,0018 | 0,9831 | 0,9402 | 0,9403 |
| Logistic Regression (L2) | 0,9814 ± 0,0028 | 0,9790 | 0,9271 | 0,9280 |
| CART | 0,9666 ± 0,0045 | 0,9661 | 0,8984 | 0,8983 |
| Naive Bayes | 0,9382 ± 0,0063 | 0,9247 | 0,8816 | 0,8821 |

KNN dipakai untuk *submission* dan memperoleh AUC **0,98660** pada *public leaderboard*.

**Cost-sensitive classification.** Biaya *false negative* diasumsikan dua kali biaya *false positive*. Menurunkan ambang dari 0,5 ke 1/3 menurunkan total biaya pada *validation set* dari 165 menjadi 122, dan ambang terbaik dari prediksi *out-of-fold* (0,29) menurunkannya menjadi 115 dengan *recall* naik dari 0,921 menjadi 0,968.

<p align="center">
  <img src="output/figures/classification/cost_threshold.png" width="600" alt="Total biaya terhadap ambang keputusan">
</p>

**Perbandingan dengan scikit-learn.** Prediksi KNN, ID3, CART, dan Gaussian Naive Bayes sama 100% dengan scikit-learn, dan Logistic Regression 99,9%. C4.5 sama 92,9% karena scikit-learn tidak memiliki *gain ratio* dan *pessimistic pruning*, sehingga `ccp_alpha` dipakai sebagai pendekatannya.

| Gambar *tree* (CART, 3 percabangan teratas) | Graf KDB |
|:---:|:---:|
| <img src="output/figures/classification/tree_cart_top_3.png" width="400" alt="Tiga percabangan teratas CART"> | <img src="output/figures/classification/kdb_graph.png" width="400" alt="Graf hubungan fitur KDB"> |

Video kontur *log-loss* beserta lintasan (θ₀, θ₁) ada di [`output/figures/classification`](output/figures/classification) untuk fitur `indeks_google`, `peringkat_halaman`, dan `jumlah_hyperlink`.

### Regresi rating pemain

RMSE *5-fold cross-validation* pada *training set* dan hasil pada *validation set* (2.577 baris).

| Model | RMSE CV | MAE validasi | RMSE validasi | R² validasi |
|---|---:|---:|---:|---:|
| **Linear Regression** | **0,934 ± 0,013** | **0,7044** | **0,9135** | **0,9827** |
| CART | 1,287 ± 0,025 | 0,8569 | 1,2319 | 0,9686 |
| KNN (k=10, Manhattan, bobot jarak) | 1,530 ± 0,040 | 1,1263 | 1,4812 | 0,9546 |

Linear Regression dipakai untuk *submission* dan memperoleh RMSE **0,91738** pada *public leaderboard*. Hasilnya berselisih paling banyak 0,0011 RMSE dari `LinearRegression`, `Ridge`, dan `Lasso` scikit-learn.

<p align="center">
  <img src="output/figures/regression/regression_linear.png" width="700" alt="Predicted vs actual dan residual Linear Regression">
</p>

---

## Pembagian Tugas

| Anggota | NIM | GitHub | Tanggung jawab |
|---|---|---|---|

---

## Referensi

1. "Decision Tree Learning," materi kuliah IF3070 Dasar Inteligensi Artifisial, Institut Teknologi Bandung, Bandung, Indonesia, Semester I 2026/2027.
2. "KNN dan Naive Bayes," materi kuliah IF3070 Dasar Inteligensi Artifisial, Institut Teknologi Bandung, Bandung, Indonesia, Semester I 2026/2027.
3. "Linear Regression & Logistic Regression," materi kuliah IF3070 Dasar Inteligensi Artifisial, Institut Teknologi Bandung, Bandung, Indonesia, Semester I 2026/2027.
4. T. M. Mitchell, *Machine Learning*. New York, NY, USA: McGraw-Hill, 1997.
5. J. R. Quinlan, *C4.5: Programs for Machine Learning*. San Mateo, CA, USA: Morgan Kaufmann, 1993.
6. L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth, 1984.
7. M. Sahami, "Learning limited dependence Bayesian classifiers," in *Proc. 2nd Int. Conf. Knowledge Discovery and Data Mining (KDD-96)*, Portland, OR, USA, 1996, pp. 335-338.
8. N. Friedman, D. Geiger, and M. Goldszmidt, "Bayesian network classifiers," *Machine Learning*, vol. 29, no. 2-3, pp. 131-163, 1997.
9. C. Elkan, "Maximum likelihood, logistic regression, and stochastic gradient training," University of California, San Diego, 2014. [Online]. Available: https://cseweb.ucsd.edu/~elkan/250B/logreg.pdf
10. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.
