"""Dashboard segmentasi nasabah kartu kredit (Final Project Data Mining dan Visualisasi)."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Segmentasi Kartu Kredit", page_icon="💳", layout="wide")

# Data dibaca otomatis. File lokal dipakai bila ada, selain itu salinan publik (commit tetap).
DATA_URL = ("https://raw.githubusercontent.com/CSML1000-Winter2021-GroupA/credit-card-clustering/"
            "5d053bbe5dd900c18bf4e5ae0c90c75ca9efead9/data/CC%20GENERAL.csv")

# ---------------------------------------------------------------- tema hitam & silver
BG, PLAT, SILVER, STEEL, INK, ACCENT = "#08090B", "#121419", "#C8CDD5", "#8F96A3", "#E8EBF0", "#D4D8E0"
PANEL, GRID = "#101217", "#232730"
DIVERGING = [[0, "#5B94E5"], [0.5, "#1A1D24"], [1, "#D6655E"]]

FITUR_TURUNAN = ["CREDIT_UTIL", "PAYMENT_RATIO", "CASH_SHARE", "INST_SHARE", "AVG_TICKET"]
FITUR_FINAL = ["BALANCE", "BALANCE_FREQUENCY", "CREDIT_LIMIT", "PURCHASES_FREQUENCY",
               "CASH_ADVANCE_FREQUENCY", "PRC_FULL_PAYMENT"] + FITUR_TURUNAN
KOLOM_PROFIL = ["BALANCE", "PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY",
                "CASH_ADVANCE_FREQUENCY", "CREDIT_LIMIT", "PAYMENTS", "PRC_FULL_PAYMENT", "CREDIT_UTIL",
                "PAYMENT_RATIO", "CASH_SHARE", "INST_SHARE"]
KOLOM_NOISE = ["BALANCE", "BALANCE_FREQUENCY", "PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY",
               "CREDIT_LIMIT", "PAYMENTS", "PRC_FULL_PAYMENT"]

SEGMEN = {
    "Revolver Pembelian": dict(
        warna="#6EA8FE", tier="PLATINUM REVOLVER", seri="4532 •••• •••• 3475",
        ciri="Sering berbelanja dengan saldo besar dan jarang melunasi penuh.",
        aksi="Tawarkan konversi saldo ke cicilan dan pantau rasio pembayaran agar tidak menjadi gagal bayar."),
    "Pengguna Cash Advance": dict(
        warna="#E06C94", tier="BLACK CASHLINE", seri="4532 •••• •••• 2400",
        ciri="Tidak berbelanja, menarik tunai, utilisasi tinggi.",
        aksi="Pemantauan risiko ketat, tawarkan pembiayaan berbunga lebih rendah, dorong pemakaian untuk belanja."),
    "Transactor (Pelunas Tagihan)": dict(
        warna="#3AD2B8", tier="TITANIUM PRIME", seri="4532 •••• •••• 2032",
        ciri="Paling sering berbelanja, banyak cicilan, saldo kecil.",
        aksi="Pertahankan dengan reward dan cicilan 0%, pertimbangkan kenaikan limit terukur."),
    "Pengguna Pasif": dict(
        warna="#E5B24C", tier="SILVER CLASSIC", seri="4532 •••• •••• 1043",
        ciri="Saldo hampir tidak bergerak dan belanja jarang.",
        aksi="Program aktivasi: cashback transaksi pertama dan promo merchant; tinjau nasabah noise DBSCAN secara terpisah."),
}

# Ringkasan temuan untuk tampilan dashboard
TEKS = {
    "rumusan": "**Fokus utama:** memetakan kebiasaan 8.950 pemegang kartu kredit ke dalam segmen perilaku yang jelas.\n\n- Menentukan jumlah klaster lewat elbow, silhouette, dan dendrogram, lalu membandingkan **K-Means** dengan **Hierarchical Ward**.\n- Menguji kepadatan data memakai **DBSCAN** sekaligus mendeteksi nasabah dengan perilaku tidak lazim (*noise*).\n- Mengulas karakteristik, kontribusi portofolio, dan strategi bisnis terbaik untuk setiap segmen.",
    "missing": "Seluruh baris dan `CUST_ID` bersih dari duplikasi. Nilai kosong hanya muncul di `MINIMUM_PAYMENTS` (313 baris; 3,50%) dan `CREDIT_LIMIT` (1 baris; 0,01%). Menariknya, 76,7% nasabah dengan `MINIMUM_PAYMENTS` kosong juga tercatat tidak melakukan pembayaran (`PAYMENTS` = 0). Karena sebarannya sangat miring, keduanya diisi dengan nilai median.",
    "imputasi": "Semua 8.950 nasabah tetap dipertahankan tanpa sisa nilai kosong. Ada 8 baris dengan `CASH_ADVANCE_FREQUENCY` melebihi 1, sehingga dipangkas ke batas wajar 1. Kolom `MINIMUM_PAYMENTS` tetap dirapikan agar tabel utuh, tetapi tidak ikut masuk ke pemodelan karena perannya sudah terwakili `PAYMENT_RATIO` dan `PRC_FULL_PAYMENT`.",
    "outlier": "Menurut aturan IQR, nilai ekstrem paling sering muncul di `CASH_ADVANCE` (1.030 nasabah; 11,51%), disusul `PURCHASES` dan `PAYMENTS` (masing-masing 808; 9,03%) serta `BALANCE` (695; 7,77%). Data ini sengaja tidak dibuang karena justru mencerminkan nasabah bernilai transaksi besar. Sebagai gantinya, fitur ditransformasi dengan `log1p` lalu distandarisasi agar ekor kanan tidak mendominasi jarak klaster.",
    "deskriptif": "Angka rata-rata jauh melampaui median di hampir semua variabel nominal—misalnya `BALANCE` (1.564,47 vs 873,39), `PURCHASES` (1.003,20 vs 361,28), `PAYMENTS` (1.733,14 vs 856,90), dan `CREDIT_LIMIT` (4.494,28 vs 3.000,00). Skewness yang tinggi (2,39–8,14, bahkan 13,85 pada `MINIMUM_PAYMENTS`) menandakan transaksi besar terkonsentrasi pada sebagian kecil nasabah. Median `CASH_ADVANCE` (0 dari rata-rata 978,87) dan `PRC_FULL_PAYMENT` (0,00 dari rata-rata 0,15) juga menunjukkan mayoritas nasabah tidak menarik tunai dan jarang melunasi tagihan penuh.",
    "distribusi": "Sebaran `BALANCE`, `PURCHASES`, `CASH_ADVANCE`, dan `PAYMENTS` menumpuk di dekat nol dengan ekor panjang ke kanan, sementara `CREDIT_LIMIT` lebih landai (skewness 1,52) dan `PRC_FULL_PAYMENT` padat di angka 0. Bentuk distribusi seperti inilah yang membuat `log1p` penting sebelum menghitung jarak antar nasabah.",
    "korelasi": "Setelah `log1p`, beberapa metrik bergerak hampir sejalan: `CASH_ADVANCE_FREQUENCY`–`CASH_ADVANCE_TRX` (0,94), `PURCHASES_FREQUENCY`–`PURCHASES_TRX` (0,92), `INSTALLMENTS_PURCHASES`–`PURCHASES_INSTALLMENTS_FREQUENCY` (0,91), `CASH_ADVANCE`–`CASH_ADVANCE_TRX` (0,90), dan `PURCHASES`–`PURCHASES_TRX` (0,89). Artinya, satu kebiasaan yang sama tidak perlu diwakili berkali-kali saat clustering.",
    "pola": "Separuh lebih nasabah (51,7%; 4.627 orang) hanya memakai kartu untuk belanja, 25,5% (2.279 orang) menggabungkan belanja dan tarik tunai, sedangkan 22,8% (2.043 orang) murni menarik tunai tanpa belanja. Hanya 1 nasabah yang tidak melakukan keduanya. Total 48,3% pernah memakai cash advance—sinyal awal bahwa perilaku belanja dan tarik tunai terpisah cukup tajam.",
    "turunan": "Kelima rasio ini melihat kebiasaan secara proporsional. Rata-rata `CREDIT_UTIL` berada di 0,39 (median 0,30; maks. 15,91 saat saldo melewati limit), sementara median `PAYMENT_RATIO` 1,40 dengan puncak 14.229,88 akibat saldo yang nyaris nol. `CASH_SHARE` terbelah ekstrem (median 0, tetapi Q3 mencapai 0,95), sedangkan `INST_SHARE` (median 0,18; Q3 1,00) menyoroti kelompok yang hampir seluruh belanjanya berupa cicilan.",
    "seleksi": "Enam pasangan berkorelasi di atas 0,85 terutama berasal dari `CASH_ADVANCE_TRX`, `PURCHASES_TRX`, dan `PURCHASES_INSTALLMENTS_FREQUENCY`, sementara `TENURE` hampir seragam (84,7% bernilai 12). Model akhirnya memakai 11 fitur: tiga frekuensi (`BALANCE_FREQUENCY`, `PURCHASES_FREQUENCY`, `CASH_ADVANCE_FREQUENCY`), `PRC_FULL_PAYMENT`, `BALANCE`, `CREDIT_LIMIT`, dan lima rasio perilaku tanpa memasukkan ulang nominal yang sudah terwakili rasio.",
    "transformasi": "Transformasi `log1p` meredam kemencengan tajam pada `CREDIT_UTIL` (7,42 ke 0,39), `PAYMENT_RATIO` (46,94 ke 1,40), `AVG_TICKET` (11,50 ke -0,68), `BALANCE` (2,39 ke -0,86), dan `CREDIT_LIMIT` (1,52 ke -0,10). Efeknya lebih terbatas pada fitur yang menumpuk di batas seperti `BALANCE_FREQUENCY` (-2,02 ke -2,29), `PRC_FULL_PAYMENT` (1,94 ke 1,75), dan `CASH_ADVANCE_FREQUENCY` (1,79 ke 1,44). Tahap z-score menyamakan skala semua fitur ke rata-rata 0 dan simpangan baku 1.",
    "pca": "Dua komponen pertama menangkap 59,5% varians data (PC1 40,2% dan PC2 19,3%), sementara cakupan 85,3% dan 90,3% baru tercapai pada 5 dan 6 komponen. Karena itu, proses clustering tetap berjalan di ruang 11 fitur z-score, dan PCA dipakai untuk memetakan sebaran serta membaca arah perbedaannya.",
    "loading": "- **PC1** mengarah positif ke `CASH_SHARE` (0,38), `BALANCE` (0,37), `CREDIT_UTIL` (0,37), dan `CASH_ADVANCE_FREQUENCY` (0,33), lalu negatif ke `PAYMENT_RATIO` (-0,36), `PRC_FULL_PAYMENT` (-0,29), `PURCHASES_FREQUENCY` (-0,27), dan `INST_SHARE` (-0,27)—memisahkan **penarik tunai bersaldo besar** dari **pembelanja yang rajin melunasi**.\n- **PC2** digerakkan `BALANCE_FREQUENCY` (0,47), `PURCHASES_FREQUENCY` (0,47), dan `AVG_TICKET` (0,37) sebagai ukuran **keaktifan belanja**.\n- **PC3** hampir sepenuhnya mencerminkan `CREDIT_LIMIT` (0,80), terpisah dari gaya pemakaian kartu.",
    "elbow": "Penurunan inertia paling curam terjadi dari k = 2 ke 3 (14.575,8), melambat di 3 ke 4 (7.158,0) dan 4 ke 5 (5.327,7), lalu makin landai di 5 ke 6 (3.146,1). Di sisi lain, kurva silhouette relatif datar di kisaran k = 2 (0,272), k = 3 (0,262), dan k = 4 (0,263) sebelum turun ke 0,211 pada k = 10. Angka sekitar 0,26 berada di batas bawah struktur lemah (0,26–0,50; Kaufman & Rousseeuw, 1990), wajar jika batas antar segmen saling bersinggungan.",
    "dendrogram": "Secara struktur pohon, ada tiga cabang utama dengan jarak penggabungan terakhir 230,7 (2→1), 175,0 (3→2), 105,3 (4→3), dan 100,3 (5→4). Lompatan terbesar muncul saat memotong di **3 klaster (69,7)**, lalu 2 klaster (55,7), sedangkan **4 klaster hanya selisih 5,0**. Dari sisi jarak murni, dendrogram memang lebih condong ke K = 3.",
    "keputusan": "Secara statistik K = 3 dan K = 4 sama-sama masuk akal: elbow dan dendrogram mengarah ke K = 3, sedangkan silhouette keduanya nyaris identik (0,262 vs 0,263). Namun saat disilangkan, K = 3 ternyata menggabungkan sebagian besar cluster 0 (965 dari 1.043) dan cluster 2 (1.898 dari 2.032), sementara cluster 1 (2.399 dari 2.400) dan cluster 3 (3.423 dari 3.475) nyaris tetap.\n\n**K = 4** dipilih karena alasan operasional: nasabah pasif butuh program aktivasi, sedangkan pelunas aktif butuh retensi. Secara statistik K = 3 tetap alternatif yang sah.",
    "ukuran": "Pada K = 4, K-Means membagi populasi menjadi 1.043, 2.400, 2.032, dan 3.475 nasabah, sedangkan Hierarchical Ward menghasilkan 1.668, 1.278, 2.069, dan 3.935 nasabah. Skor silhouette K-Means juga unggul (0,263 vs 0,234).",
    "banding": "Sepanjang rentang k = 2 sampai 8, silhouette K-Means tidak pernah kalah dari Hierarchical Ward. Jaraknya tipis di k = 2 (0,006) dan k = 3 (0,001), lalu melebar menjadi 0,029 di k = 4, 0,037 di k = 5, dan 0,047 di k = 8. Metrik ini memang lebih ramah terhadap K-Means yang berbasis centroid, tetapi konsistensinya tetap kuat pada K = 4.",
    "sebaran": "Dalam proyeksi dua dimensi (59,5% varians), cluster 1 yang bertumpu pada cash advance membentuk jalur memanjang di kanan bawah, sedangkan cluster 2 dan 3 saling beririsan di area atas dan cluster 0 menyebar di kiri. Pola kontinum di antara kelompok pembelanja inilah yang membuat silhouette tertahan di kisaran 0,26.",
    "dbscan_intro": "**DBSCAN** mengelompokkan nasabah berdasarkan **kepadatan titik** (tanpa perlu menentukan jumlah klaster di awal) sekaligus memisahkan titik terpencil sebagai **noise (-1)**. Dengan aturan praktis `min_samples = 2 × 11 fitur = 22`, kurva *k-distance* mulai menekuk tajam selepas persentil ke-80 (1,35), sehingga **`eps = 1,4`** dipilih sebagai titik uji utama.",
    "dbscan_sens": "Hasil DBSCAN sangat sensitif terhadap `eps`. Pada `eps = 0,8`, separuh lebih nasabah (53,7%) dianggap noise; ketika `eps` diperbesar ke `1,4` dan `1,6`, noise menyusut menjadi 6,4% dan 3,0%, sementara satu klaster raksasa menyerap **92,9% hingga 96,5%** populasi. Artinya, data nasabah tidak terpisah oleh ruang kosong, melainkan membentuk satu kontinum padat yang bersambung.",
    "dbscan_hasil": "Pada `eps = 1,4` dan `min_samples = 22`, DBSCAN membentuk **3 klaster dan 571 nasabah noise (6,4%)**: klaster 0 menampung 8.314 nasabah (92,9%), sedangkan klaster 1 (36) dan klaster 2 (29) hanya berisi kelompok kecil bersaldo 0 dari segmen Pasif. Meskipun silhouette non-noise DBSCAN tercatat 0,337 (vs 0,280 pada K-Means), angka itu terdongkrak oleh satu klaster raksasa dan dua klaster mini—sehingga tidak efektif untuk strategi bisnis. Namun deteksi noise-nya tajam: **30,8% Pengguna Pasif** masuk kategori noise, jauh di atas segmen lain (2,5%–4,2%).",
    "dbscan_noise": "Nasabah *noise* memiliki ciri khas `BALANCE_FREQUENCY` sangat rendah (z-score -1,44; median 0,50 vs 1,00), saldo kecil (median $82,23 vs $966,25), utilisasi rendah (-0,74), tetapi pembayaran relatif besar (`PAYMENT_RATIO` z-score 1,08; median `PAYMENTS` $1.073,06) serta median `CASH_ADVANCE` $274,00 (saat non-noise bermedian $0). Pola tidak lazim ini layak ditinjau manual untuk verifikasi atau penanganan khusus.",
    "final": "**Keputusan model terbaik: K-Means (K = 4).** Alasannya: (1) mengungguli Hierarchical Ward pada K = 4 (silhouette 0,263 vs 0,234) dan konsisten di nilai k lain; (2) menyediakan centroid agar nasabah baru langsung terpetakan; (3) Hierarchical Ward membantu memvalidasi struktur lewat dendrogram, sedangkan **DBSCAN** tidak cocok sebagai model utama karena menyatukan 92,9% nasabah ke satu klaster, namun tetap dipakai sebagai pelengkap untuk menandai **571 nasabah noise**.",
    "profil": "- **Cluster 0** (1.043 nasabah; 11,7%): saldo tipis (16,07), belanja kecil dan jarang (158,34; frekuensi 0,17), tanpa tarik tunai, utilisasi 0,01.\n- **Cluster 1** (2.400; 26,8%): belanja 0,00 namun aktif menarik tunai (median 1.436,93; frekuensi 0,25), saldo 1.686,77, utilisasi 0,66, tanpa pelunasan penuh (0,00).\n- **Cluster 2** (2.032; 22,7%): paling rajin belanja (frekuensi 0,92) dengan 93% porsi cicilan, saldo rendah (92,84), utilisasi 0,03, dan median pelunasan penuh 0,50.\n- **Cluster 3** (3.475; 38,8%): rutin berbelanja (frekuensi 0,75) dengan saldo besar (1.430,68), utilisasi 0,50, dan median pelunasan penuh 0,00.\n\nMedian `CREDIT_LIMIT` bergerak sempit di 2.700–3.550 lintas segmen, bukti bahwa pembeda utamanya adalah perilaku pakai kartu, bukan plafon. Rata-rata `CASH_ADVANCE` cluster 3 (861,34) di atas mediannya (0) juga menandakan masih ada sebagian kecil anggotanya yang menarik tunai.",
    "zscore": "- **Cluster 0 (Pasif):** `BALANCE_FREQUENCY` (-2,29), `BALANCE` (-1,66), dan `CREDIT_UTIL` (-1,10) jauh di bawah rata-rata, sementara `PAYMENT_RATIO` tinggi (1,38).\n- **Cluster 1 (Cash Advance):** didorong `CASH_SHARE` (1,31) dan `CASH_ADVANCE_FREQUENCY` (0,94), berlawanan dengan `PURCHASES_FREQUENCY` (-1,16), `AVG_TICKET` (-1,22), dan `INST_SHARE` (-0,90); saldo (0,60) dan utilisasi (0,66) ikut tinggi.\n- **Cluster 2 (Transactor):** menonjol di `PRC_FULL_PAYMENT` (1,31), `PAYMENT_RATIO` (0,87), `PURCHASES_FREQUENCY` (0,83), dan `INST_SHARE` (0,69), dengan saldo (-0,81) dan utilisasi (-1,00) rendah.\n- **Cluster 3 (Revolver):** `PURCHASES_FREQUENCY` (0,47), `AVG_TICKET` (0,52), `BALANCE` (0,55), dan `CREDIT_UTIL` (0,45) sama-sama di atas rata-rata, tetapi `PRC_FULL_PAYMENT` rendah (-0,48).\n- Rentang z-score `CREDIT_LIMIT` hanya -0,24 sampai 0,07, menguatkan bahwa limit bukan faktor pembeda.",
    "pohon": "Pohon keputusan kedalaman 3 memprediksi ulang label klaster dengan akurasi 0,898 (latih) dan 0,889 (uji)—cukup akurat sekaligus stabil. Pemilah utamanya adalah `CASH_SHARE` (0,383) dan `PAYMENT_RATIO` (0,351), diikuti `BALANCE_FREQUENCY` (0,140) dan `BALANCE` (0,086). Singkatnya: z-score `CASH_SHARE` di atas 1,16 mengarah ke pengguna cash advance (kecuali bersaldo sangat kecil), `PAYMENT_RATIO` di bawah 0,19 dengan saldo besar mengarah ke revolver, pembayaran memadai dengan saldo aktif mengarah ke transactor, dan aktivitas minim mengarah ke pengguna pasif.",
    "penamaan": "Label segmen ditentukan otomatis dari median frekuensi belanja, frekuensi cash advance, dan pelunasan penuh tiap klaster agar tetap konsisten bila indeks berubah: Cluster 0 **Pengguna Pasif**, Cluster 1 **Pengguna Cash Advance**, Cluster 2 **Transactor (Pelunas Tagihan)**, dan Cluster 3 **Revolver Pembelian**.",
    "kontribusi": "- **Revolver Pembelian** (38,8% populasi) menjadi tulang punggung transaksi sekaligus saldo: 57,9% belanja dan 55,0% saldo.\n- **Pengguna Cash Advance** (26,8%) menguasai 61,9% tarik tunai dan 41,9% saldo, tetapi hanya 1,6% belanja dengan porsi pembayaran 26,5%.\n- **Transactor** (22,7%) menyumbang 36,6% belanja sambil menjaga pangsa saldo hanya 2,7%.\n- **Pengguna Pasif** (11,7%) menyumbang 0,4% saldo dan 4,0% belanja, meski memegang 9,5% total limit.\n- Gabungan Revolver dan Cash Advance (65,6% nasabah) menampung 96,9% total saldo, sementara distribusi limit masih hampir proporsional dengan jumlah orang.",
    "kesimpulan": "\n**1. Peta segmen.** Perilaku penggunaan kartu membagi nasabah menjadi **Pengguna Pasif** (11,7%), **Pengguna Cash Advance** (26,8%), **Transactor** (22,7%), dan **Revolver Pembelian** (38,8%)—dibedakan oleh pola transaksi dan pelunasan, bukan besaran limit.\n\n**2. Pemilihan model terbaik.** Walau elbow dan dendrogram cenderung ke K = 3 dengan silhouette yang setara (0,262 vs 0,263), K = 4 dipilih supaya kelompok pasif dan pelunas aktif tidak tercampur. **K-Means (K = 4)** adalah model paling tepat karena mengungguli Hierarchical Ward (silhouette 0,263 vs 0,234) dan menghasilkan segmen yang dapat ditindaklanjuti.\n\n**3. Peran DBSCAN.** DBSCAN (`eps = 1,4`; `min_samples = 22`) hanya menemukan satu inti padat berisi 92,9% nasabah, membuktikan bahwa sebaran nasabah membentuk kontinum. Meski tidak dipakai untuk segmentasi utama, DBSCAN efektif menandai **571 nasabah noise (6,4%)**—dengan 30,8% Pengguna Pasif masuk di dalamnya—untuk peninjauan manual.\n\n**4. Nilai portofolio.** Dua segmen pembawa saldo memegang 96,9% saldo, dengan Pengguna Cash Advance menyumbang 61,9% tarik tunai dan Revolver menyumbang 57,9% belanja. Fitur pembeda paling tajam adalah `CASH_SHARE` dan `PAYMENT_RATIO`.\n\n**5. Arah tindak lanjut.**\n- **Pengguna Pasif:** dorong transaksi perdana lewat cashback dan promo merchant; tinjau nasabah noise DBSCAN secara terpisah.\n- **Pengguna Cash Advance:** perketat pemantauan risiko, tawarkan pembiayaan berbunga lebih rendah, dan arahkan ke transaksi belanja.\n- **Transactor:** jaga loyalitas melalui reward, cicilan 0%, serta kenaikan limit terukur.\n- **Revolver Pembelian:** tawarkan konversi saldo ke cicilan dan pantau rasio pembayaran.\n\n**Catatan batasan:** struktur klaster tergolong lemah, K = 4 dipilih demi kebutuhan bisnis, sensitivitas DBSCAN terhadap `eps`, data tidak memuat label gagal bayar, dan pengamatan hanya mencakup satu periode.",
}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
.stApp{{background:radial-gradient(circle at 18% 0%,#1B1F27 0%,{PLAT} 36%,{BG} 100%);color:{INK};}}
.stApp,.stMarkdown p,.stMarkdown li,h1,h2,h3,label,span,div{{font-family:'Manrope',sans-serif;}}
header[data-testid="stHeader"]{{background:rgba(8,9,11,.86);backdrop-filter:blur(12px);
  border-bottom:1px solid rgba(200,205,213,.24);}}
.block-container{{max-width:1360px;padding-top:4.5rem;animation:masuk .6s ease-out;}}
h1,h2,h3{{color:#F3F5F8;}}
h2{{letter-spacing:-.02em;font-weight:800;}}
.kicker{{color:{STEEL};letter-spacing:.18em;font-size:.72rem;font-weight:700;text-transform:uppercase;
  margin-bottom:-.4rem;}}
.ins{{position:relative;overflow:hidden;
  background:linear-gradient(135deg,#171A21 0%,#0E1015 58%,#1C2029 100%);
  border:1px solid rgba(200,205,213,.26);border-left:4px solid {SILVER};
  border-radius:14px;padding:4px 20px;margin:.4rem 0 1.4rem;color:{INK};
  transition:transform .2s cubic-bezier(.22,1,.36,1),border-color .2s,box-shadow .25s;}}
.ins::after{{content:"";position:absolute;inset:0;pointer-events:none;
  background:linear-gradient(110deg,transparent 30%,rgba(220,225,235,.09) 50%,transparent 70%);
  transform:translateX(-110%);transition:transform .65s ease;}}
.ins:hover{{border-color:rgba(226,230,238,.55);box-shadow:0 12px 28px rgba(0,0,0,.48);}}
.ins:hover::after{{transform:translateX(110%);}}
.ins:active{{transform:scale(.992);}}
[data-testid="stMetric"]{{position:relative;overflow:hidden;
  background:linear-gradient(145deg,#191C24 0%,#0D0F14 60%,#1F232D 100%);
  border:1px solid rgba(200,205,213,.28);border-radius:16px;padding:14px 18px;
  transition:transform .22s cubic-bezier(.22,1,.36,1),box-shadow .22s,border-color .22s;cursor:pointer;}}
[data-testid="stMetric"] label{{color:{STEEL}!important;}}
[data-testid="stMetricValue"]{{color:#F5F7FA!important;}}
[data-testid="stMetric"]:hover{{transform:translateY(-4px);border-color:{SILVER};
  box-shadow:0 14px 30px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.18);}}
[data-testid="stMetric"]:active{{transform:translateY(0) scale(.965);
  box-shadow:0 4px 10px rgba(0,0,0,.6),inset 0 2px 6px rgba(0,0,0,.55);}}
[data-testid="stPlotlyChart"]{{background:linear-gradient(180deg,#12151C,#0D0F14);
  box-shadow:0 0 0 1px rgba(200,205,213,.22),0 14px 32px rgba(0,0,0,.42);border-radius:16px;
  transition:box-shadow .25s ease,transform .25s ease;}}
[data-testid="stPlotlyChart"]:hover{{box-shadow:0 0 0 1px rgba(218,223,232,.48),0 18px 36px rgba(0,0,0,.55);}}
.stButton button,.stDownloadButton button,.stFormSubmitButton button,[data-testid="stPageLink"] a{{
  background:linear-gradient(135deg,#232732,#12141A)!important;color:#F2F4F8!important;
  border:1px solid rgba(200,205,213,.38)!important;border-radius:12px!important;
  transition:transform .16s cubic-bezier(.22,1,.36,1),box-shadow .2s,border-color .2s,background .2s!important;}}
.stButton button:hover,.stDownloadButton button:hover,.stFormSubmitButton button:hover,[data-testid="stPageLink"] a:hover{{
  transform:translateY(-2px);border-color:#FFFFFF!important;
  background:linear-gradient(135deg,#2F3442,#181B23)!important;
  box-shadow:0 10px 22px rgba(0,0,0,.5),0 0 0 1px rgba(255,255,255,.15)!important;}}
.stButton button:active,.stDownloadButton button:active,.stFormSubmitButton button:active,[data-testid="stPageLink"] a:active{{
  transform:translateY(1px) scale(.96)!important;
  box-shadow:0 2px 6px rgba(0,0,0,.65),inset 0 2px 6px rgba(0,0,0,.55)!important;}}
button[data-baseweb="tab"]{{color:{STEEL}!important;transition:transform .16s,color .2s,background .2s!important;}}
button[data-baseweb="tab"]:hover{{color:#FFFFFF!important;transform:translateX(2px);}}
button[data-baseweb="tab"]:active{{transform:scale(.96);}}
button[data-baseweb="tab"][aria-selected="true"]{{color:#FFFFFF!important;}}
[data-baseweb="slider"] [role="slider"]{{background:{SILVER}!important;border:2px solid #08090B!important;
  box-shadow:0 0 10px rgba(212,216,224,.55)!important;transition:transform .14s ease,box-shadow .14s ease!important;}}
[data-baseweb="slider"] [role="slider"]:hover{{transform:scale(1.22)!important;}}
[data-baseweb="slider"] [role="slider"]:active{{transform:scale(1.36)!important;
  box-shadow:0 0 0 8px rgba(200,205,213,.22)!important;}}
.cc-card{{position:relative;overflow:hidden;border-radius:20px;padding:22px 24px;
  background:linear-gradient(135deg,#1D212B 0%,#0B0D11 45%,#252A36 78%,#0E1015 100%);
  border:1px solid rgba(214,220,230,.36);box-shadow:0 18px 38px rgba(0,0,0,.6),inset 0 1px 0 rgba(255,255,255,.22);
  transition:transform .22s cubic-bezier(.22,1,.36,1),box-shadow .25s;}}
.cc-card:hover{{transform:translateY(-4px);box-shadow:0 24px 46px rgba(0,0,0,.7),inset 0 1px 0 rgba(255,255,255,.32);}}
.cc-card:active{{transform:scale(.985);}}
.cc-chip{{width:42px;height:30px;border-radius:7px;background:linear-gradient(135deg,#F2F5FA,#9AA2B0 52%,#E5E9F0);
  border:1px solid rgba(255,255,255,.45);position:relative;box-shadow:inset 0 0 0 1px rgba(10,12,16,.35);}}
.cc-chip::before{{content:"";position:absolute;inset:6px 12px;border-left:1px solid rgba(15,18,24,.45);
  border-right:1px solid rgba(15,18,24,.45);}}
.cc-chip::after{{content:"";position:absolute;inset:10px 0;border-top:1px solid rgba(15,18,24,.45);
  border-bottom:1px solid rgba(15,18,24,.45);}}
.cc-num{{font-family:'JetBrains Mono',monospace;letter-spacing:.16em;font-size:1.05rem;color:#F3F5F8;margin:16px 0 12px;}}
code{{background:#1B1F27!important;color:#E4E8F0!important;border:1px solid rgba(200,205,213,.18);}}
@keyframes masuk{{from{{opacity:0;transform:translateY(14px)}}}}
@media (prefers-reduced-motion:reduce){{.block-container{{animation:none}}}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data & model
@st.cache_data(show_spinner="Memuat data...")
def muat():
    folder = Path(__file__).parent
    for nama in ["DATASET_FP_DMV.csv", "CC GENERAL.csv"]:
        if (folder / nama).exists():
            return pd.read_csv(folder / nama, sep=None, engine="python")
    return pd.read_csv(DATA_URL, sep=None, engine="python")


@st.cache_resource(show_spinner="Menyiapkan data dan melatih model...")
def olah(raw):
    """Seluruh alur notebook: preprocessing, fitur, z-score, K-Means, DBSCAN, PCA."""
    df = raw.copy().set_index("CUST_ID")
    for kol in ["MINIMUM_PAYMENTS", "CREDIT_LIMIT"]:
        df[kol] = df[kol].fillna(df[kol].median())
    df["CASH_ADVANCE_FREQUENCY"] = df["CASH_ADVANCE_FREQUENCY"].clip(upper=1)
    bersih = df.copy()

    beli, tarik = df["PURCHASES"] > 0, df["CASH_ADVANCE"] > 0
    df["POLA_PENGGUNAAN"] = np.select(
        [beli & ~tarik, ~beli & tarik, beli & tarik],
        ["Hanya Pembelian", "Hanya Cash Advance", "Pembelian + Cash Advance"], "Tidak Ada Keduanya")

    df["CREDIT_UTIL"] = df["BALANCE"] / df["CREDIT_LIMIT"]
    df["PAYMENT_RATIO"] = df["PAYMENTS"] / (df["BALANCE"] + 1)
    df["CASH_SHARE"] = df["CASH_ADVANCE"] / (df["CASH_ADVANCE"] + df["PURCHASES"])
    df["INST_SHARE"] = df["INSTALLMENTS_PURCHASES"] / df["PURCHASES"]
    df["AVG_TICKET"] = df["PURCHASES"] / df["PURCHASES_TRX"]
    df[FITUR_TURUNAN] = df[FITUR_TURUNAN].replace([np.inf, -np.inf], np.nan).fillna(0)
    df["INST_SHARE"] = df["INST_SHARE"].clip(upper=1)

    scaler = StandardScaler()
    Z = scaler.fit_transform(np.log1p(df[FITUR_FINAL]))
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Z)
    df["CLUSTER"] = km.labels_

    min_samples = 2 * Z.shape[1]
    eps_pilihan = 1.4
    dbscan = DBSCAN(eps=eps_pilihan, min_samples=min_samples).fit(Z)
    df["DBSCAN_LABEL"] = dbscan.labels_
    df["DBSCAN_NOISE"] = dbscan.labels_ == -1

    nama = {}
    med = df.groupby("CLUSTER")[["PURCHASES_FREQUENCY", "CASH_ADVANCE_FREQUENCY", "PRC_FULL_PAYMENT"]].median()
    for c, m in med.iterrows():
        f_beli, f_tarik = m["PURCHASES_FREQUENCY"], m["CASH_ADVANCE_FREQUENCY"]
        if f_beli < 0.3 and f_tarik < 0.05:
            nama[c] = "Pengguna Pasif"
        elif f_beli < 0.3 and f_tarik >= 0.1:
            nama[c] = "Pengguna Cash Advance"
        elif m["PRC_FULL_PAYMENT"] >= 0.3 and f_tarik < 0.1:
            nama[c] = "Transactor (Pelunas Tagihan)"
        else:
            nama[c] = "Revolver Pembelian"
    df["SEGMEN"] = df["CLUSTER"].map(nama)
    pca = PCA(random_state=42).fit(Z)
    return dict(df=df, bersih=bersih, Z=Z, scaler=scaler, km=km, dbscan=dbscan,
                min_samples=min_samples, eps=eps_pilihan, nama=nama, pca=pca, PC=pca.transform(Z))


@st.cache_data(show_spinner="Mengevaluasi klaster & DBSCAN (sekitar 25 detik, sekali saja)...")
def evaluasi(Z):
    tautan = linkage(Z, method="ward")
    baris = []
    for k in range(2, 11):
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        ward = silhouette_score(Z, fcluster(tautan, t=k, criterion="maxclust") - 1) if k <= 8 else np.nan
        baris.append((k, m.inertia_, silhouette_score(Z, m.labels_), ward))
    tabel = pd.DataFrame(baris, columns=["k", "inertia", "K-Means", "Hierarchical Ward"])
    tabel["penurunan_inertia"] = tabel["inertia"].diff().abs()

    min_samples = 2 * Z.shape[1]
    jarak_tetangga, _ = NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)
    k_dist = np.sort(jarak_tetangga[:, -1])

    baris_db = []
    for eps in np.arange(0.8, 1.65, 0.1):
        lab = DBSCAN(eps=round(float(eps), 1), min_samples=min_samples).fit_predict(Z)
        ukuran_cl = np.bincount(lab[lab != -1]) if (lab != -1).any() else np.array([])
        n_cl = len(ukuran_cl)
        inti = lab != -1
        sil = silhouette_score(Z[inti], lab[inti]) if n_cl > 1 else np.nan
        baris_db.append({
            "eps": round(float(eps), 1),
            "jumlah_cluster": n_cl,
            "noise_pct": (lab == -1).mean() * 100,
            "cluster_terbesar_pct": (ukuran_cl.max() / len(Z) * 100) if n_cl else 0.0,
            "silhouette_tanpa_noise": sil,
        })
    return tabel, tautan, k_dist, pd.DataFrame(baris_db)


@st.cache_data(show_spinner="Menyiapkan file Excel...")
def ke_excel(tabel):
    wadah = io.BytesIO()
    tabel.to_excel(wadah)
    return wadah.getvalue()


try:
    raw = muat()
except Exception as galat:  # tampilkan pesan jelas bila unduhan gagal
    st.error(f"Data tidak bisa diambil ({galat}). Muat ulang halaman beberapa saat lagi.")
    st.stop()

M = olah(raw)
df, Z, PC = M["df"], M["Z"], M["PC"]
urutan = [s for s in SEGMEN if s in set(df["SEGMEN"])]
warna = {s: SEGMEN[s]["warna"] for s in urutan}
jumlah = df["SEGMEN"].value_counts()
var_ratio = M["pca"].explained_variance_ratio_


# ---------------------------------------------------------------- alat bantu
def ribuan(n):
    return f"{int(n):,}".replace(",", ".")


def gaya(fig, tinggi=400):
    fig.update_layout(height=tinggi, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, family="Manrope, sans-serif"), legend_title_text="",
                      margin=dict(l=70, r=25, t=50, b=55),
                      hoverlabel=dict(bgcolor="#151820", font_color="#F2F4F8", bordercolor=SILVER))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#3A404D", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#3A404D", automargin=True)
    return fig


def grafik(fig, tinggi=400):
    st.plotly_chart(gaya(fig, tinggi), width="stretch", theme=None, config={"displaylogo": False})


def bagian(kicker, judul):
    st.markdown(f"<div class='kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.subheader(judul)


def insight(kunci):
    with st.container():
        st.markdown(f"<div class='ins'>\n\n{TEKS[kunci]}\n\n</div>", unsafe_allow_html=True)


def tabel(data, **kw):
    st.dataframe(data, width="stretch", **{"height": "content", **kw})


def peta_panas(data, tinggi, teks=".2f", zmin=None, zmax=None, skala=DIVERGING, tengah=0):
    fig = px.imshow(data, text_auto=teks, aspect="auto", color_continuous_scale=skala,
                    color_continuous_midpoint=tengah, zmin=zmin, zmax=zmax)
    fig.update_traces(xgap=2, ygap=2)
    fig.update_xaxes(tickangle=-40, showgrid=False, title="")
    fig.update_yaxes(showgrid=False, title="")
    grafik(fig, tinggi)


def kartu_kredit_html(judul_kartu, nomor, pemegang, limit_str, util_pct, aksen="#C8CDD5", catatan="OBSIDIAN SILVER"):
    lebar = min(max(util_pct, 0), 100)
    return f"""
    <div class="cc-card" style="border-top:3px solid {aksen}">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span style="font-size:.72rem;letter-spacing:.22em;color:#A8B0BE;font-weight:700">{catatan}</span>
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#C8CDD5" stroke-width="2" stroke-linecap="round">
          <path d="M8.5 14.5a3.5 3.5 0 0 1 0-5"/><path d="M12 17a7 7 0 0 1 0-10"/><path d="M15.5 19.5a10.5 10.5 0 0 1 0-15"/>
        </svg>
      </div>
      <div style="display:flex;align-items:center;gap:14px;margin-top:14px">
        <div class="cc-chip"></div>
        <span style="font-size:.82rem;color:{aksen};font-weight:700">{judul_kartu}</span>
      </div>
      <div class="cc-num">{nomor}</div>
      <div style="display:flex;justify-content:space-between;font-size:.76rem;color:#9CA3B2;margin-bottom:6px">
        <span>PEMEGANG · <b style="color:#F3F5F8">{pemegang}</b></span>
        <span>LIMIT · <b style="color:#F3F5F8">{limit_str}</b></span>
      </div>
      <div style="height:5px;border-radius:99px;background:#1E222B;overflow:hidden">
        <div style="width:{lebar:.0f}%;height:100%;background:linear-gradient(90deg,#9CA3B2,{aksen})"></div>
      </div>
    </div>
    """


# ================================================================ BERANDA
BERANDA = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Manrope',sans-serif;color:#E8EBF0;background:transparent;overflow:hidden;padding:2px}
.panel{position:relative;border:1px solid rgba(200,205,213,.32);border-radius:28px;overflow:hidden;
  background:linear-gradient(125deg,#07080B 0%,#14171F 26%,#0B0D11 48%,#222631 70%,#0A0C10 100%);
  background-size:260% 260%;animation:logam 14s ease-in-out infinite alternate;
  box-shadow:inset 0 1px 0 rgba(232,235,240,.22),0 22px 48px rgba(0,0,0,.55)}
.kepala{text-align:center;padding:34px 24px 6px}
.kicker{font-size:12px;letter-spacing:.3em;font-weight:700;color:#9AA2B0}
h1{font-size:clamp(30px,4.5vw,60px);line-height:1.08;letter-spacing:-.035em;font-weight:800;margin:10px auto;
  background:linear-gradient(100deg,#7E8594 12%,#F7F9FC 38%,#9EA6B5 54%,#F2F5FA 74%,#7E8594 92%);
  background-size:250% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;
  animation:kilau 7s linear infinite}
.sub{color:#A3AAB8;max-width:650px;margin:0 auto;line-height:1.65;font-size:14px}
.cc-hero{width:min(360px,90%);margin:18px auto 4px;padding:16px 20px;border-radius:18px;text-align:left;
  background:linear-gradient(135deg,#212632 0%,#0B0D11 48%,#2A303E 82%,#101319 100%);
  border:1px solid rgba(220,226,236,.42);box-shadow:0 16px 34px rgba(0,0,0,.65),inset 0 1px 0 rgba(255,255,255,.28);
  transition:transform .18s ease,border-color .25s;cursor:pointer;position:relative;overflow:hidden}
.cc-hero::after{content:"";position:absolute;inset:0;background:radial-gradient(180px circle at var(--hx,50%) var(--hy,50%),rgba(255,255,255,.18),transparent 70%);pointer-events:none}
.cc-hero:active{transform:scale(.97)}
.cc-top{display:flex;justify-content:space-between;align-items:center;font-size:10px;letter-spacing:.22em;color:#B8C0CE;font-weight:700}
.cc-mid{display:flex;align-items:center;gap:12px;margin:12px 0 10px}
.chip{width:34px;height:24px;border-radius:5px;background:linear-gradient(135deg,#F4F6FA,#9AA2B0 55%,#E2E6EE);border:1px solid rgba(255,255,255,.5)}
.cc-num{font-family:'JetBrains Mono',monospace;font-size:14px;letter-spacing:.18em;color:#F6F8FB}
.cc-bot{display:flex;justify-content:space-between;font-size:10px;color:#9CA4B2;margin-top:8px;letter-spacing:.08em}
.mode{display:inline-flex;gap:4px;background:#0C0E13;border:1px solid rgba(200,205,213,.28);border-radius:40px;
  padding:5px;margin-top:16px;flex-wrap:wrap;justify-content:center}
button{font-family:inherit;border:0;background:transparent;border-radius:30px;padding:9px 18px;font-weight:700;
  font-size:13px;color:#9CA3B2;cursor:pointer;transition:transform .16s cubic-bezier(.22,1,.36,1),background .2s,color .2s,box-shadow .2s}
button:hover{color:#FFFFFF;background:rgba(200,205,213,.10)}
button:active{transform:scale(.92)}
button.on{background:linear-gradient(135deg,#F0F3F8,#AEB5C2);color:#090A0E;
  box-shadow:0 6px 16px rgba(200,205,213,.25)}
.kanvas{position:relative;height:400px;touch-action:none}
canvas{width:100%;height:100%;display:block;cursor:grab}
canvas:active{cursor:grabbing}
.tip{position:absolute;display:none;pointer-events:none;background:#12151C;color:#E8EBF0;
  border:1px solid rgba(200,205,213,.42);border-radius:12px;padding:9px 13px;font-size:12px;line-height:1.6;
  box-shadow:0 12px 28px rgba(0,0,0,.62);white-space:nowrap;z-index:5}
.ket{text-align:center;font-size:12px;color:#9BA3B2;padding:0 16px 18px;min-height:36px}
.kartu{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px}
.k{--mx:50%;--my:50%;position:relative;overflow:hidden;
  background:radial-gradient(240px circle at var(--mx) var(--my),rgba(220,226,238,.16),transparent 65%),
    linear-gradient(145deg,#171A22,#0D0F14 58%,#1D212B);
  border:1px solid rgba(200,205,213,.28);border-radius:20px;padding:18px 20px;cursor:pointer;
  transition:transform .22s cubic-bezier(.22,1,.36,1),box-shadow .25s,border-color .25s;animation:naik .7s both}
.k::before{content:"";position:absolute;left:0;top:0;right:0;height:4px;background:var(--c)}
.k::after{content:"";position:absolute;top:-60%;left:-70%;width:40%;height:220%;transform:rotate(22deg);
  background:linear-gradient(90deg,transparent,rgba(232,236,245,.26),transparent);transition:left .7s}
.k:hover,.k.pilih{transform:translateY(-6px);box-shadow:0 18px 34px rgba(0,0,0,.6);border-color:var(--c)}
.k:hover::after{left:140%}
.k:active{transform:translateY(-1px) scale(.965)}
.k-tier{display:flex;justify-content:space-between;align-items:center;font-size:10px;letter-spacing:.18em;color:#969EAD;margin-bottom:8px;font-weight:700}
.k-mini-chip{width:22px;height:15px;border-radius:3px;background:linear-gradient(135deg,#E8ECF2,#8D95A3);opacity:.85}
.k h3{font-size:14px;color:#F3F5F9;display:flex;gap:8px;align-items:center;min-height:36px}
.k h3 i{flex:0 0 11px;height:11px;border-radius:50%;background:var(--c)}
.k .p{font-size:38px;font-weight:800;letter-spacing:-.03em;color:#FFFFFF}
.k .j{font-size:12px;color:#9CA4B2;margin-bottom:10px;min-height:52px}
.k dl{display:grid;grid-template-columns:1fr auto;gap:4px 8px;font-size:12px;
  border-top:1px solid rgba(200,205,213,.22);padding-top:10px}
.k dt{color:#969EAD}.k dd{font-weight:700;text-align:right;color:#EAEDF3}
@keyframes logam{to{background-position:100% 100%}}
@keyframes kilau{to{background-position:-250% 0}}
@keyframes naik{from{opacity:0;translate:0 22px}}
@media(max-width:900px){.kartu{grid-template-columns:1fr 1fr}.kanvas{height:380px}.k{padding:14px}.k .p{font-size:28px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<div class="panel">
  <div class="kepala">
    <div class="kicker">FINAL PROJECT · DATA MINING &amp; VISUALISASI</div>
    <h1>Empat wajah nasabah<br>kartu kredit.</h1>
    <p class="sub">Setiap titik adalah satu dari __N__ pemegang kartu. Geser atau tekan kanvas untuk menggerakkan sebaran,
      atau pilih kartu segmen di bawah untuk menyorotinya.</p>
    <div class="cc-hero" id="ccHero" title="Klik kartu segmen di bawah untuk ganti profil kartu">
      <div class="cc-top"><span id="ccTier">BLACK SILVER · PORTFOLIO</span><span>CONTACTLESS ◉</span></div>
      <div class="cc-mid"><div class="chip"></div><div class="cc-num" id="ccNum">4532 •••• •••• 8950</div></div>
      <div class="cc-bot"><span id="ccHolder">ALL CARDHOLDERS (__N__)</span><span id="ccStat">K-MEANS K=4 · DBSCAN</span></div>
    </div>
    <div class="mode" id="mode">
      <button data-m="awan">Semua nasabah</button><button data-m="segmen">4 segmen</button>
      <button data-m="pca">Peta PCA</button><button data-m="porsi">Porsi</button></div>
  </div>
  <div class="kanvas"><canvas id="c"></canvas><div class="tip" id="tip"></div></div>
  <div class="ket" id="ket"></div>
</div>
<div class="kartu" id="kartu"></div>
<script>
const S=__SEG__, P=__TITIK__;   // P = [id, segmen, pc1, pc2, saldo, belanja, tarik]
const cv=document.getElementById('c'), x=cv.getContext('2d'), tip=document.getElementById('tip');
const ccHero=document.getElementById('ccHero');
const tenang=matchMedia('(prefers-reduced-motion: reduce)').matches;
const N=P.length, pos=new Float32Array(N*2), tuju=new Float32Array(N*2), grup=S.map(()=>[]);
P.forEach((p,i)=>grup[p[1]].push(i));
const urut=grup.flat(), acak=P.map((_,i)=>[Math.sqrt(((i*7919)%N)/N),i*2.399963]);
const batas=k=>{const a=P.map(p=>p[k]).sort((u,v)=>u-v);return [a[0],a[N-1]]};
const bx=batas(2), by=batas(3);
let W,H,mode='awan',sorot=-1,kunci=-1,t=0;
let seret=false,px=-999,py=-999,vx=0,vy=0,geserX=0,geserY=0,gelombang=null;
const KET={awan:'Sebelum segmentasi: semua nasabah bercampur.',
  segmen:'K-Means (K = 4) mengelompokkan nasabah menurut cara memakai kartunya. Luas lingkaran sebanding dengan jumlah.',
  pca:'Posisi asli pada PC1 (kanan = makin membawa saldo dan cash advance) dan PC2 (atas/bawah = intensitas belanja).',
  porsi:'Setiap titik satu nasabah, diurutkan per segmen.'};
function updateHeroCard(idx){
  if(idx<0){
    document.getElementById('ccTier').textContent='BLACK SILVER · PORTFOLIO';
    document.getElementById('ccNum').textContent='4532 •••• •••• 8950';
    document.getElementById('ccHolder').textContent='ALL CARDHOLDERS (__N__)';
    document.getElementById('ccStat').textContent='K-MEANS K=4 · DBSCAN';
    ccHero.style.borderColor='rgba(220,226,236,.42)';
  }else{
    const s=S[idx];
    document.getElementById('ccTier').textContent=s.tier;
    document.getElementById('ccNum').textContent=s.seri;
    document.getElementById('ccHolder').textContent=s.pendek.toUpperCase()+' ('+s.porsi+')';
    document.getElementById('ccStat').textContent='UTIL '+s.util;
    ccHero.style.borderColor=s.warna;
  }
}
ccHero.onmousemove=e=>{const r=ccHero.getBoundingClientRect(),dx=(e.clientX-r.left)/r.width-.5,dy=(e.clientY-r.top)/r.height-.5;
  ccHero.style.setProperty('--hx',(e.clientX-r.left)+'px');ccHero.style.setProperty('--hy',(e.clientY-r.top)+'px');
  ccHero.style.transform=`perspective(600px) rotateY(${dx*12}deg) rotateX(${-dy*12}deg)`;};
ccHero.onmouseleave=()=>{ccHero.style.transform='none';};
function susun(){
  const sempit=W<700;
  if(mode==='segmen'){const kol=sempit?2:4,br=Math.ceil(4/kol),maks=Math.max(...grup.map(g=>g.length));
    const R=Math.min(W/kol*.42,H/br*.38);
    grup.forEach((g,s)=>{const cx=W/kol*(s%kol+.5),cy=H/br*(Math.floor(s/kol)+.5)-10,r=R*Math.sqrt(g.length/maks);
      g.forEach((i,n)=>{const d=r*Math.sqrt((n+.5)/g.length),a=n*2.399963;
        tuju[2*i]=cx+d*Math.cos(a);tuju[2*i+1]=cy+d*Math.sin(a);});});}
  else if(mode==='pca'){const m=26;P.forEach((p,i)=>{
      tuju[2*i]=m+(p[2]-bx[0])/(bx[1]-bx[0])*(W-2*m);tuju[2*i+1]=H-m-(p[3]-by[0])/(by[1]-by[0])*(H-2*m);});}
  else if(mode==='porsi'){const lw=W*.92,lh=H*.86,j=Math.sqrt(lw*lh/N),br=Math.floor(lh/j),kol=Math.ceil(N/br);
    const jx=Math.min(j,lw/kol),x0=(W-kol*jx)/2,y0=(H-br*j)/2;
    urut.forEach((i,n)=>{tuju[2*i]=x0+Math.floor(n/br)*jx;tuju[2*i+1]=y0+(n%br)*j;});}
}
function gambar(){
  t+=tenang?0:.0016;
  geserX*=.94;geserY*=.94;vx*=.88;vy*=.88;
  if(mode==='awan'){const rx=W*.46,ry=H*.45;for(let i=0;i<N;i++){const [r,a]=acak[i];
      tuju[2*i]=W/2+r*rx*Math.cos(a+t*(1.6-r));tuju[2*i+1]=H/2+r*ry*Math.sin(a+t*(1.6-r));}}
  for(let i=0;i<N;i++){
    const ix=2*i,iy=ix+1;
    let tx=tuju[ix]+geserX,ty=tuju[iy]+geserY;
    if(seret){
      const dx=pos[ix]-px,dy=pos[iy]-py,d2=dx*dx+dy*dy;
      if(d2<14400&&d2>1){const f=(1-Math.sqrt(d2)/120)*18;tx+=dx/Math.sqrt(d2)*f+vx*.45;ty+=dy/Math.sqrt(d2)*f+vy*.45;}
    }
    pos[ix]+=(tx-pos[ix])*(tenang?1:.085);
    pos[iy]+=(ty-pos[iy])*(tenang?1:.085);
  }
  x.clearRect(0,0,W,H);
  const aktif=kunci>=0?kunci:sorot, u=W<700?2:2.6;
  grup.forEach((g,s)=>{x.fillStyle=(mode==='awan'&&aktif<0)?'#B8C0CC':S[s].warna;
    x.globalAlpha=aktif<0?.82:(aktif===s?.95:.08);
    for(const i of g) x.fillRect(pos[2*i]-u/2,pos[2*i+1]-u/2,u,u);});
  if(gelombang){
    gelombang.r+=14;gelombang.a*=.91;
    x.globalAlpha=gelombang.a;x.strokeStyle='#E6EBF2';x.lineWidth=1.8;
    x.beginPath();x.arc(gelombang.x,gelombang.y,gelombang.r,0,Math.PI*2);x.stroke();
    if(gelombang.a<.02)gelombang=null;
  }
  x.globalAlpha=1;
  if(mode==='segmen'){const kol=W<700?2:4,br=Math.ceil(4/kol);x.textAlign='center';x.fillStyle='#E8EBF0';
    x.font='700 12px Manrope,sans-serif';
    S.forEach((s,n)=>x.fillText(s.pendek+' · '+s.porsi,W/kol*(n%kol+.5)+geserX,H/br*(Math.floor(n/kol)+1)-12+geserY));}
  requestAnimationFrame(gambar);
}
function ukur(){const d=devicePixelRatio||1,r=cv.getBoundingClientRect();W=r.width;H=r.height;
  cv.width=W*d;cv.height=H*d;x.setTransform(d,0,0,d,0,0);susun();}
function setel(m){mode=m;document.getElementById('ket').textContent=KET[m];
  document.querySelectorAll('#mode button').forEach(b=>b.classList.toggle('on',b.dataset.m===m));susun();}
let putar=tenang?0:setInterval(()=>{const u=['awan','segmen','pca','porsi'];setel(u[(u.indexOf(mode)+1)%4])},6500);
const henti=()=>clearInterval(putar);
document.querySelectorAll('#mode button').forEach(b=>b.onclick=()=>{henti();setel(b.dataset.m)});
const uang=v=>'$'+v.toLocaleString('id-ID');
cv.onpointerdown=e=>{henti();seret=true;const r=cv.getBoundingClientRect();px=e.clientX-r.left;py=e.clientY-r.top;
  gelombang={x:px,y:py,r:8,a:.75};};
addEventListener('pointerup',()=>{seret=false;});
cv.onpointermove=e=>{henti();const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
  if(seret){vx=mx-px;vy=my-py;geserX=Math.max(-55,Math.min(55,geserX+vx*.45));geserY=Math.max(-35,Math.min(35,geserY+vy*.45));px=mx;py=my;}
  let dk=81,pilih=-1;
  for(let i=0;i<N;i++){if(kunci>=0&&P[i][1]!==kunci)continue;const d=(pos[2*i]-mx)**2+(pos[2*i+1]-my)**2;if(d<dk){dk=d;pilih=i}}
  if(pilih<0){tip.style.display='none';return}const p=P[pilih];
  tip.innerHTML=`<b>${p[0]}</b><br><span style="color:${S[p[1]].warna}">●</span> ${S[p[1]].nama}<br>Saldo ${uang(p[4])}<br>Belanja ${uang(p[5])}<br>Cash advance ${uang(p[6])}`;
  tip.style.display='block';tip.style.left=Math.min(mx+14,W-tip.offsetWidth-6)+'px';
  tip.style.top=Math.min(my+14,H-tip.offsetHeight-6)+'px';};
cv.onpointerleave=()=>tip.style.display='none';
document.getElementById('kartu').innerHTML=S.map((s,n)=>`<div class="k" style="--c:${s.warna};animation-delay:${n*.12}s">
  <div class="k-tier"><span>${s.tier}</span><div class="k-mini-chip"></div></div>
  <h3><i></i>${s.nama}</h3><div class="p">${s.porsi}</div><div class="j">${s.n} nasabah. ${s.ciri}</div>
  <dl><dt>Saldo (median)</dt><dd>${s.saldo}</dd><dt>Belanja (median)</dt><dd>${s.belanja}</dd>
  <dt>Cash advance (median)</dt><dd>${s.tarik}</dd><dt>Utilisasi (median)</dt><dd>${s.util}</dd></dl></div>`).join('');
document.querySelectorAll('.k').forEach((k,n)=>{
  k.onmousemove=e=>{const r=k.getBoundingClientRect();k.style.setProperty('--mx',(e.clientX-r.left)+'px');k.style.setProperty('--my',(e.clientY-r.top)+'px');};
  k.onmouseenter=()=>{sorot=n;if(kunci<0)updateHeroCard(n);};
  k.onmouseleave=()=>{sorot=-1;if(kunci<0)updateHeroCard(-1);};
  k.onclick=()=>{henti();kunci=kunci===n?-1:n;document.querySelectorAll('.k').forEach((e,i)=>e.classList.toggle('pilih',i===kunci));
    updateHeroCard(kunci);if(kunci>=0&&mode==='awan')setel('segmen');};});
addEventListener('resize',ukur);ukur();
for(let i=0;i<N;i++){pos[2*i]=W/2;pos[2*i+1]=H/2}
setel('awan');gambar();
if(!tenang)setTimeout(()=>{if(mode==='awan')setel('segmen')},2600); else setel('segmen');
</script></body></html>"""


def hal_beranda():
    seg = []
    for s in urutan:
        g = df[df["SEGMEN"] == s]
        seg.append(dict(
            nama=s, pendek=s.replace(" (Pelunas Tagihan)", "").replace("Pengguna Cash", "Cash"),
            warna=warna[s], tier=SEGMEN[s]["tier"], seri=SEGMEN[s]["seri"], ciri=SEGMEN[s]["ciri"],
            n=ribuan(jumlah[s]), porsi=f"{jumlah[s] / len(df):.1%}",
            saldo=f"${g['BALANCE'].median():,.0f}", belanja=f"${g['PURCHASES'].median():,.0f}",
            tarik=f"${g['CASH_ADVANCE'].median():,.0f}", util=f"{g['CREDIT_UTIL'].median():.0%}"))
    indeks = df["SEGMEN"].map({s: i for i, s in enumerate(urutan)})
    titik = [[i, int(s), round(float(a), 2), round(float(b), 2), int(x), int(y), int(z)]
             for i, s, a, b, x, y, z in zip(df.index, indeks, PC[:, 0], PC[:, 1], df["BALANCE"],
                                            df["PURCHASES"], df["CASH_ADVANCE"])]
    st.iframe(BERANDA.replace("__N__", ribuan(len(df))).replace("__SEG__", json.dumps(seg))
              .replace("__TITIK__", json.dumps(titik, separators=(",", ":"))), height="content")

    bagian("Rumusan masalah", "Pertanyaan yang dijawab")
    insight("rumusan")
    a, b, c, d = st.columns(4)
    a.metric("Nasabah", ribuan(len(df)))
    b.metric("Fitur final", len(FITUR_FINAL))
    c.metric("Segmen utama (K-Means)", len(urutan))
    d.metric("Anomali DBSCAN (Noise)", f"{int(df['DBSCAN_NOISE'].sum())} ({df['DBSCAN_NOISE'].mean():.1%})")


# ================================================================ DATA & PREPROCESSING
def hal_data():
    st.header("Data dan preprocessing")
    st.markdown("Mengecek duplikat dan missing value, menangani nilai yang tidak wajar, serta melihat outlier.")
    a, b, c, d = st.columns(4)
    a.metric("Jumlah baris", ribuan(raw.shape[0]))
    b.metric("Jumlah kolom", raw.shape[1])
    c.metric("Baris duplikat", int(raw.duplicated().sum()))
    d.metric("CUST_ID duplikat", int(raw["CUST_ID"].duplicated().sum()))
    t1, t2 = st.tabs(["Contoh data", "Struktur kolom"])
    with t1:
        tabel(raw.head(), hide_index=True)
    with t2:
        tabel(pd.DataFrame({"Tipe": raw.dtypes.astype(str), "Terisi": raw.notna().sum(),
                            "Kosong": raw.isna().sum()}), height=380)

    bagian("Missing value", "Nilai kosong hanya pada dua variabel")
    kosong = raw.isna().sum()
    kosong = kosong[kosong > 0].sort_values()
    a, b = st.columns([3, 2])
    with a:
        fig = px.bar(x=kosong.values, y=kosong.index, orientation="h", color_discrete_sequence=[ACCENT],
                     text=[f"{v} ({v / len(raw):.2%})" for v in kosong.values],
                     labels={"x": "Jumlah baris kosong", "y": ""})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, kosong.max() * 1.25])
        grafik(fig, 260)
    with b:
        mp = raw["MINIMUM_PAYMENTS"].isna()
        st.metric("MINIMUM_PAYMENTS kosong dengan PAYMENTS = 0",
                  f"{(raw.loc[mp, 'PAYMENTS'] == 0).mean():.1%}")
        st.metric("CASH_ADVANCE_FREQUENCY di atas 1 (dibatasi)",
                  f"{int((raw['CASH_ADVANCE_FREQUENCY'] > 1).sum())} baris")
    insight("missing")
    insight("imputasi")

    bagian("Outlier", "Aturan IQR pada empat variabel nominal")
    kol = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "PAYMENTS"]
    q1, q3 = df[kol].quantile(.25), df[kol].quantile(.75)
    out = ((df[kol] < q1 - 1.5 * (q3 - q1)) | (df[kol] > q3 + 1.5 * (q3 - q1))).sum()
    fig = px.bar(x=out.index, y=out.values, color_discrete_sequence=[ACCENT],
                 text=[f"{v:,} ({v / len(df):.2%})" for v in out.values], labels={"x": "", "y": "Jumlah outlier"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[0, out.max() * 1.2])
    grafik(fig, 320)
    fig = make_subplots(rows=2, cols=4, vertical_spacing=.12, horizontal_spacing=.07,
                        subplot_titles=[f"{k} (asli)" for k in kol] + [f"{k} (log1p)" for k in kol])
    for i, k in enumerate(kol):
        fig.add_trace(go.Box(y=df[k], marker_color=STEEL, name=k, boxpoints="outliers"), 1, i + 1)
        fig.add_trace(go.Box(y=np.log1p(df[k]), marker_color="#6EA8FE", name=k), 2, i + 1)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(showticklabels=False)
    fig.update_annotations(font_size=12)
    grafik(fig, 620)
    insight("outlier")


# ================================================================ EKSPLORASI
def hal_eda():
    st.header("Eksplorasi data")
    numerik = M["bersih"].columns.tolist()
    bagian("Statistik deskriptif", "Rata-rata jauh di atas median")
    ringkas = M["bersih"].describe().T
    ringkas["skewness"] = M["bersih"].skew()
    tabel(ringkas.round(2), height=420)
    sk = ringkas["skewness"].sort_values()
    fig = px.bar(x=sk.values, y=sk.index, orientation="h", color_discrete_sequence=[ACCENT],
                 labels={"x": "Skewness", "y": ""})
    grafik(fig, 480)
    insight("deskriptif")

    bagian("Distribusi", "Sebaran enam variabel utama")
    fitur = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT", "PAYMENTS", "PRC_FULL_PAYMENT"]
    fig = make_subplots(rows=2, cols=3, vertical_spacing=.16, horizontal_spacing=.07, subplot_titles=[
        f"{k} (skew {df[k].skew():.2f} · median {df[k].median():,.1f})" for k in fitur])
    for i, k in enumerate(fitur):
        isi, tepi = np.histogram(df[k], bins=40)
        r, c = i // 3 + 1, i % 3 + 1
        fig.add_trace(go.Bar(x=(tepi[:-1] + tepi[1:]) / 2, y=isi, width=np.diff(tepi) * .9, marker_color=ACCENT,
                             hovertemplate="%{x:,.1f}: %{y} nasabah<extra></extra>"), r, c)
        fig.add_vline(x=df[k].median(), line_dash="dash", line_color="#D6655E", row=r, col=c)
    fig.update_layout(showlegend=False)
    fig.update_annotations(font_size=12)
    grafik(fig, 580)
    insight("distribusi")

    bagian("Korelasi", "Korelasi antar variabel (data log1p)")
    peta_panas(np.log1p(M["bersih"][numerik]).corr(), 720, zmin=-1, zmax=1)
    insight("korelasi")

    bagian("Pola penggunaan", "Belanja, tarik tunai, atau keduanya")
    pola = df["POLA_PENGGUNAAN"].value_counts()
    fig = px.bar(x=pola.index, y=pola.values / len(df) * 100, color_discrete_sequence=[ACCENT],
                 text=[f"{v / len(df):.1%} · {ribuan(v)}" for v in pola.values],
                 labels={"x": "", "y": "Persen nasabah"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[0, pola.max() / len(df) * 118])
    grafik(fig, 360)
    insight("pola")


# ================================================================ FITUR & PCA
def hal_fitur():
    st.header("Rekayasa fitur dan PCA")
    st.markdown("Membuat fitur rasio perilaku, memilih fitur yang tidak redundan, lalu melakukan "
                "`log1p` dan standardisasi (z-score).")
    bagian("Fitur turunan", "Lima rasio perilaku")
    tabel(pd.DataFrame([
        ("CREDIT_UTIL", "BALANCE / CREDIT_LIMIT", "Seberapa besar saldo terhadap limit"),
        ("PAYMENT_RATIO", "PAYMENTS / (BALANCE + 1)", "Pembayaran relatif terhadap saldo"),
        ("CASH_SHARE", "CASH_ADVANCE / (CASH_ADVANCE + PURCHASES)", "Porsi cash advance"),
        ("INST_SHARE", "INSTALLMENTS_PURCHASES / PURCHASES (maks. 1)", "Porsi pembelian cicilan"),
        ("AVG_TICKET", "PURCHASES / PURCHASES_TRX", "Rata-rata nilai per transaksi"),
    ], columns=["Fitur", "Rumus", "Makna"]), hide_index=True)
    st.caption("Pembagian dengan nol menghasilkan NaN/inf dan diganti 0 (tidak ada aktivitas).")
    tabel(df[FITUR_TURUNAN].describe().T.round(2))
    insight("turunan")

    bagian("Seleksi fitur", "Pasangan yang terlalu mirip")
    asli = [k for k in M["bersih"].columns if k != "TENURE"]
    kor = np.log1p(M["bersih"][asli]).corr()
    pasang = [(f"{a} × {b}", kor.loc[a, b]) for i, a in enumerate(asli) for b in asli[i + 1:]
              if abs(kor.loc[a, b]) > .85]
    pasang = pd.DataFrame(pasang, columns=["pasangan", "korelasi"]).sort_values("korelasi")
    fig = px.bar(pasang, x="korelasi", y="pasangan", orientation="h", color_discrete_sequence=[ACCENT],
                 text_auto=".2f", labels={"pasangan": ""})
    fig.update_xaxes(range=[0, 1])
    grafik(fig, 340)
    a, b = st.columns(2)
    a.metric("Nasabah dengan TENURE = 12", f"{(df['TENURE'] == 12).mean():.1%}")
    b.metric("Jumlah fitur final", len(FITUR_FINAL))
    st.markdown(" ".join(f"`{f}`" for f in FITUR_FINAL))
    insight("seleksi")

    bagian("Transformasi", "Skewness sebelum dan sesudah log1p")
    awal, akhir = df[FITUR_FINAL].skew(), np.log1p(df[FITUR_FINAL]).skew()
    fig = go.Figure()
    for f in FITUR_FINAL:
        fig.add_scatter(x=[awal[f], akhir[f]], y=[f, f], mode="lines", line=dict(color="#49505F", width=3),
                        showlegend=False, hoverinfo="skip")
    for nama, data, w in [("Asli", awal, "#E5B24C"), ("log1p", akhir, "#6EA8FE")]:
        fig.add_scatter(x=data.values, y=data.index, mode="markers", name=nama,
                        marker=dict(size=11, color=w, line=dict(width=2, color=PANEL)))
    fig.update_xaxes(title="Skewness")
    fig.update_layout(legend=dict(orientation="h", y=1.1))
    grafik(fig, 460)
    st.caption(f"Ukuran data clustering: {ribuan(Z.shape[0])} baris × {Z.shape[1]} fitur. "
               f"Rata-rata kolom Z = {abs(Z.mean()):.3f}, standar deviasi = {Z.std():.3f}.")
    tabel(pd.DataFrame({"skew_asli": awal, "skew_log1p": akhir}).round(2))
    insight("transformasi")

    bagian("PCA", "Struktur variansi")
    st.markdown("PCA dipakai untuk memahami struktur data dan memvisualisasikan cluster, "
                "bukan sebagai input clustering.")
    pc = [f"PC{i + 1}" for i in range(len(var_ratio))]
    fig = go.Figure([go.Bar(x=pc, y=var_ratio * 100, name="Varians tiap komponen", marker_color=ACCENT),
                     go.Scatter(x=pc, y=np.cumsum(var_ratio) * 100, name="Varians kumulatif",
                                mode="lines+markers", line=dict(color="#E5B24C", width=2))])
    fig.update_yaxes(title="Varians (%)")
    fig.update_layout(legend=dict(orientation="h", y=1.1))
    grafik(fig, 380)
    tabel(pd.DataFrame({"komponen": pc, "varians_pct": var_ratio * 100,
                        "kumulatif_pct": np.cumsum(var_ratio) * 100}).round(1), hide_index=True)
    insight("pca")
    bagian("Loading", "Empat komponen utama pertama")
    peta_panas(pd.DataFrame(M["pca"].components_[:4].T, index=FITUR_FINAL, columns=pc[:4]), 520)
    insight("loading")


# ================================================================ KLASTER & MODEL
def sebaran_2d(label, judul_grafik, palet):
    fig = go.Figure()
    for k in range(4):
        m = label == k
        fig.add_trace(go.Scattergl(x=PC[m, 0], y=PC[m, 1], mode="markers", name=f"Cluster {k}",
                                   marker=dict(size=4, color=palet[k], opacity=.65)))
    fig.update_layout(title=judul_grafik, legend=dict(orientation="h", y=-.18))
    fig.update_xaxes(title="PC1")
    fig.update_yaxes(title="PC2")
    grafik(fig, 500)


def hal_model():
    st.header("Jumlah klaster dan perbandingan model")
    st.markdown("Menentukan jumlah klaster dengan **elbow, silhouette, dan dendrogram**, lalu membandingkan "
                "**K-Means**, **Hierarchical Ward**, dan **DBSCAN** untuk memilih pendekatan terbaik.")
    ev, tautan, k_dist, db_sens = evaluasi(Z)

    bagian("Elbow dan silhouette", "Berapa klaster yang masuk akal?")
    a, b = st.columns(2)
    with a:
        fig = px.line(ev, x="k", y="inertia", markers=True, title="Elbow (inertia)",
                      color_discrete_sequence=[ACCENT])
        grafik(fig, 360)
    with b:
        fig = px.line(ev, x="k", y="K-Means", markers=True, title="Silhouette K-Means",
                      color_discrete_sequence=["#6EA8FE"], labels={"K-Means": "silhouette"})
        grafik(fig, 360)
    tabel(ev[["k", "inertia", "K-Means", "penurunan_inertia"]].rename(columns={"K-Means": "silhouette"}).round(3),
          hide_index=True)
    insight("elbow")

    bagian("Dendrogram", "Hierarchical Ward, 20 cabang terakhir")
    d = dendrogram(tautan, truncate_mode="lastp", p=20, no_plot=True)
    fig = go.Figure()
    for x, y in zip(d["icoord"], d["dcoord"]):
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=ACCENT, width=2), showlegend=False,
                        hovertemplate="jarak %{y:.1f}<extra></extra>")
    fig.update_xaxes(tickvals=list(range(5, 10 * len(d["ivl"]), 10)), ticktext=d["ivl"],
                     title="Jumlah nasabah di cabang", showgrid=False)
    fig.update_yaxes(title="Jarak Ward")
    grafik(fig, 440)
    jarak = tautan[-6:, 2][::-1]
    a, b = st.columns(2)
    with a:
        fig = px.bar(x=[f"{i + 2} → {i + 1}" for i in range(5)], y=jarak[:5], text_auto=".1f",
                     color_discrete_sequence=[STEEL], title="Jarak penggabungan terakhir",
                     labels={"x": "Klaster digabung", "y": "Jarak"})
        grafik(fig, 340)
    with b:
        lompat = [jarak[k - 2] - jarak[k - 1] for k in range(2, 7)]
        fig = px.bar(x=[f"K = {k}" for k in range(2, 7)], y=lompat, text_auto=".1f",
                     color_discrete_sequence=[ACCENT], title="Lompatan jarak per pemotongan",
                     labels={"x": "", "y": "Lompatan"})
        grafik(fig, 340)
    insight("dendrogram")

    bagian("Keputusan K", "Tabel silang K = 4 (baris) dan K = 3 (kolom)")
    k3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(Z)
    silang = pd.crosstab(df["CLUSTER"].to_numpy(), k3)
    silang.index = [f"K4 cluster {i}" for i in silang.index]
    silang.columns = [f"K3 cluster {i}" for i in silang.columns]
    peta_panas(silang, 340, teks="d", skala=[[0, "#12151C"], [1, "#C8CDD5"]], tengah=None)
    insight("keputusan")

    bagian("K-Means vs Hierarchical Ward", "Perbandingan pada K = 4 dan lintas k")
    label_hc = fcluster(tautan, t=4, criterion="maxclust") - 1
    k4 = ev.set_index("k").loc[4]
    a, b = st.columns(2)
    a.metric("Silhouette K-Means (K = 4)", f"{k4['K-Means']:.3f}")
    b.metric("Silhouette Hierarchical Ward (K = 4)", f"{k4['Hierarchical Ward']:.3f}")
    ukuran = pd.DataFrame({"K-Means": np.bincount(df["CLUSTER"]), "Hierarchical Ward": np.bincount(label_hc)},
                          index=[f"Cluster {i}" for i in range(4)])
    a, b = st.columns(2)
    with a:
        fig = px.bar(ukuran, barmode="group", text_auto=True, title="Ukuran cluster",
                     color_discrete_sequence=["#6EA8FE", "#E5B24C"], labels={"index": "", "value": "Nasabah"})
        fig.update_layout(legend=dict(orientation="h", y=-.15))
        grafik(fig, 400)
    with b:
        fig = px.line(ev[ev["k"] <= 8], x="k", y=["K-Means", "Hierarchical Ward"], markers=True,
                      title="Silhouette untuk beberapa k", color_discrete_sequence=["#6EA8FE", "#E5B24C"],
                      labels={"value": "silhouette"})
        fig.update_layout(legend=dict(orientation="h", y=-.2))
        grafik(fig, 400)
    insight("ukuran")
    tabel(ev.loc[ev["k"] <= 8, ["k", "K-Means", "Hierarchical Ward"]].round(3), hide_index=True)
    insight("banding")

    bagian("Visualisasi cluster", f"Proyeksi PCA, PC1 + PC2 = {var_ratio[:2].sum():.1%} varians")
    palet = [warna[M["nama"][k]] for k in range(4)]
    _, pasangan = linear_sum_assignment(pd.crosstab(label_hc, df["CLUSTER"].to_numpy()).to_numpy(), maximize=True)
    a, b = st.columns(2)
    with a:
        sebaran_2d(df["CLUSTER"].to_numpy(), "K-Means (K = 4)", palet)
    with b:
        sebaran_2d(label_hc, "Hierarchical Ward (K = 4)", [palet[j] for j in pasangan])
    st.caption("Warna pada Ward mengikuti klaster K-Means yang paling mirip; nomor klasternya tetap milik Ward.")
    insight("sebaran")

    # ------------------------------------------------------------ DBSCAN
    bagian("Metode tambahan: DBSCAN", "Uji kepadatan dan deteksi nasabah tidak lazim (noise)")
    insight("dbscan_intro")

    a, b = st.columns([3, 2])
    with a:
        fig = go.Figure()
        fig.add_scatter(x=np.arange(len(k_dist)), y=k_dist, mode="lines", line=dict(color="#6EA8FE", width=2),
                        name=f"k-distance (k={M['min_samples']})")
        fig.add_hline(y=M["eps"], line_dash="dash", line_color="#E5B24C",
                      annotation_text=f"eps pilihan = {M['eps']}", annotation_position="top left")
        fig.update_layout(title=f"K-Distance Plot (min_samples = {M['min_samples']})", showlegend=False)
        fig.update_xaxes(title="Nasabah (diurutkan)")
        fig.update_yaxes(title=f"Jarak ke tetangga ke-{M['min_samples']}")
        grafik(fig, 350)
    with b:
        persentil = pd.DataFrame({
            "Persentil": ["Ke-50", "Ke-80 (titik tekuk)", "Ke-90", "Ke-95", "Ke-99"],
            "Jarak": [f"{np.percentile(k_dist, q):.2f}" for q in [50, 80, 90, 95, 99]]
        })
        tabel(persentil, hide_index=True)
        st.metric("Nasabah dengan k-distance > 1,4", f"{(k_dist > M['eps']).mean():.1%}")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=db_sens["eps"], y=db_sens["noise_pct"], mode="lines+markers",
                             name="Noise (%)", line=dict(color="#E06C94", width=2.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=db_sens["eps"], y=db_sens["jumlah_cluster"], mode="lines+markers",
                             name="Jumlah cluster", line=dict(color="#3AD2B8", width=2.5, dash="dot")), secondary_y=True)
    fig.update_layout(title=f"Sensitivitas eps (min_samples = {M['min_samples']})",
                      legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(title="eps")
    fig.update_yaxes(title_text="Noise (%)", secondary_y=False)
    fig.update_yaxes(title_text="Jumlah cluster", secondary_y=True)
    grafik(fig, 360)
    tabel(db_sens.round(3), hide_index=True)
    insight("dbscan_sens")

    label_db = df["DBSCAN_LABEL"].to_numpy()
    bukan_noise = label_db != -1
    sil_db = silhouette_score(Z[bukan_noise], label_db[bukan_noise])
    sil_km_non = silhouette_score(Z[bukan_noise], df["CLUSTER"].to_numpy()[bukan_noise])
    ari_non = adjusted_rand_score(df["CLUSTER"].to_numpy()[bukan_noise], label_db[bukan_noise])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cluster DBSCAN (tanpa noise)", len(set(label_db)) - 1)
    c2.metric("Nasabah Noise (-1)", f"{int((~bukan_noise).sum())} ({(~bukan_noise).mean():.1%})")
    c3.metric("Silhouette Non-Noise (DBSCAN vs KM)", f"{sil_db:.3f} vs {sil_km_non:.3f}")
    c4.metric("Adjusted Rand Index (Non-Noise)", f"{ari_non:.3f}")

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=PC[bukan_noise, 0], y=PC[bukan_noise, 1], mode="markers",
                                   name="Cluster inti (93,6%)", marker=dict(size=4, color="#8F96A3", opacity=.45)))
        fig.add_trace(go.Scattergl(x=PC[~bukan_noise, 0], y=PC[~bukan_noise, 1], mode="markers",
                                   name="Noise / tidak lazim (6,4%)", marker=dict(size=6, color="#E06C94", opacity=.9)))
        fig.update_layout(title="Sebaran DBSCAN pada PCA (Inti vs Noise)", legend=dict(orientation="h", y=-.18))
        fig.update_xaxes(title="PC1")
        fig.update_yaxes(title="PC2")
        grafik(fig, 440)
    with b:
        noise_km = (df["DBSCAN_NOISE"].groupby(df["SEGMEN"]).mean() * 100).loc[urutan]
        fig = px.bar(x=noise_km.index, y=noise_km.values, text=[f"{v:.1f}%" for v in noise_km.values],
                     color=noise_km.index, color_discrete_map=warna,
                     title="Persentase Noise DBSCAN per Segmen K-Means", labels={"x": "", "y": "Persen noise (%)"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_yaxes(range=[0, noise_km.max() * 1.25])
        fig.update_layout(showlegend=False)
        grafik(fig, 440)

    silang_db = pd.crosstab(df["DBSCAN_LABEL"], df["SEGMEN"])[urutan]
    silang_db.index = ["Noise (-1)" if i == -1 else f"DBSCAN Cluster {i}" for i in silang_db.index]
    tabel(silang_db)
    insight("dbscan_hasil")

    bagian("Profil noise DBSCAN", "Siapa 571 nasabah dengan perilaku tidak lazim?")
    a, b = st.columns([2, 3])
    with a:
        z_df = pd.DataFrame(Z, columns=FITUR_FINAL, index=df.index)
        z_noise = pd.DataFrame({"Noise": z_df[~bukan_noise].mean(), "Bukan Noise": z_df[bukan_noise].mean()})
        peta_panas(z_noise, 430)
    with b:
        med_noise = df.groupby("DBSCAN_NOISE")[KOLOM_NOISE].median().rename(
            index={False: "Bukan Noise (8.379)", True: "Noise (571)"}).T.round(2)
        tabel(med_noise, height=430)
    insight("dbscan_noise")

    bagian("Perbandingan akhir model", "Mana metode yang paling bagus?")
    ringkas_model = pd.DataFrame([
        ("K-Means (K = 4)", "4 segmen seimbang (11,7%–38,8%)", f"{k4['K-Means']:.3f}",
         "Terpilih sebagai model utama: segmen tajam, ada centroid untuk nasabah baru."),
        ("Hierarchical Ward (K = 4)", "4 segmen (14,3%–44,0%)", f"{k4['Hierarchical Ward']:.3f}",
         "Pembanding struktur; dendrogram membantu melihat hierarki penggabungan."),
        ("DBSCAN (eps=1,4; min=22)", "1 klaster besar (92,9%) + 2 mini + 6,4% noise", f"{sil_db:.3f} (non-noise)",
         "Tidak cocok untuk segmentasi utama, tetapi efektif mendeteksi 571 nasabah anomali."),
    ], columns=["Metode", "Struktur Hasil", "Silhouette", "Peran dalam Analisis"])
    tabel(ringkas_model, hide_index=True)

    st.markdown("**Tampilan 3D K-Means** (tekan ▶ Putar, atau seret dengan mouse)")
    fig = go.Figure()
    for s in urutan:
        m = (df["SEGMEN"] == s).to_numpy()
        fig.add_scatter3d(x=PC[m, 0], y=PC[m, 1], z=PC[m, 2], mode="markers", name=s, text=df.index[m],
                          hovertemplate="%{text}<extra>" + s + "</extra>",
                          marker=dict(size=2.2, color=warna[s], opacity=.78))
    fig.frames = [go.Frame(layout=dict(scene_camera_eye=dict(x=1.7 * np.cos(t), y=1.7 * np.sin(t), z=.8)))
                  for t in np.linspace(0, 2 * np.pi, 90)]
    sumbu = dict(backgroundcolor=PANEL, gridcolor=GRID, color=STEEL)
    fig.update_layout(
        scene=dict(xaxis=dict(title="PC1", **sumbu), yaxis=dict(title="PC2", **sumbu),
                   zaxis=dict(title="PC3", **sumbu), camera_eye=dict(x=1.7, y=0, z=.8)),
        legend=dict(orientation="h", y=0, itemsizing="constant"),
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=0, y=1.06, xanchor="left",
                          bgcolor="#181C24", font=dict(color="#F2F4F8"), buttons=[
            dict(label="▶ Putar", method="animate", args=[None, dict(
                frame=dict(duration=80, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
            dict(label="⏸ Jeda", method="animate", args=[[None], dict(
                frame=dict(duration=0, redraw=False), mode="immediate")])])])
    grafik(fig, 620)
    bagian("Model final", "K-Means dengan K = 4 + Pelengkap DBSCAN")
    insight("final")


# ================================================================ PROFIL SEGMEN
def hal_segmen():
    st.header("Profil segmen")
    st.markdown("Karakteristik tiap cluster: skala asli, profil relatif (z-score), dan fitur pembeda.")
    bagian("Ukuran", "Jumlah nasabah per segmen")
    a, b = st.columns([2, 3])
    with a:
        fig = go.Figure(go.Pie(labels=urutan, values=[jumlah[s] for s in urutan], hole=.66, sort=False,
                               marker=dict(colors=[warna[s] for s in urutan], line=dict(color=PANEL, width=3))))
        fig.add_annotation(text=f"<b>{ribuan(len(df))}</b><br>nasabah", showarrow=False, font_size=18,
                           font_color="#F2F4F8")
        fig.update_layout(legend=dict(orientation="h", y=-.05))
        grafik(fig, 400)
    with b:
        uk = df["CLUSTER"].value_counts().sort_index()
        tabel(pd.DataFrame({"Cluster": uk.index, "Segmen": [M["nama"][c] for c in uk.index],
                            "Jumlah": uk.values, "Persen": (uk.values / len(df) * 100).round(1)}), hide_index=True)
        bagian("Penamaan", "Aturan dari median tiap cluster")
        tabel(pd.DataFrame([
            ("Pengguna Pasif", "Frekuensi belanja < 0,3 dan frekuensi cash advance < 0,05"),
            ("Pengguna Cash Advance", "Frekuensi belanja < 0,3 dan frekuensi cash advance ≥ 0,1"),
            ("Transactor", "Pelunasan penuh ≥ 0,3"),
            ("Revolver Pembelian", "Selain kondisi di atas"),
        ], columns=["Segmen", "Aturan"]), hide_index=True)
    insight("penamaan")

    nama_kolom = {c: f"C{c} · {M['nama'][c]}" for c in sorted(M["nama"])}
    bagian("Skala asli", "Profil median dan rata-rata")
    median = df.groupby("CLUSTER")[KOLOM_PROFIL].median()
    t1, t2, t3 = st.tabs(["Perbandingan visual", "Tabel median", "Tabel rata-rata"])
    with t1:
        pilih = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY", "CREDIT_UTIL",
                 "PRC_FULL_PAYMENT", "INST_SHARE", "CREDIT_LIMIT"]
        fig = make_subplots(rows=2, cols=4, subplot_titles=pilih, vertical_spacing=.14, horizontal_spacing=.06)
        for i, k in enumerate(pilih):
            nilai = df.groupby("SEGMEN")[k].median().loc[urutan]
            fig.add_trace(go.Bar(x=urutan, y=nilai, marker_color=[warna[s] for s in urutan], text=nilai,
                                 texttemplate="%{y:,.2f}" if nilai.max() <= 2 else "%{y:,.0f}",
                                 textposition="outside", cliponaxis=False,
                                 hovertemplate="%{x}: %{y:,.2f}<extra></extra>"), i // 4 + 1, i % 4 + 1)
            fig.update_yaxes(range=[0, max(nilai.max(), .01) * 1.2], row=i // 4 + 1, col=i % 4 + 1)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(showticklabels=False)
        fig.update_annotations(font_size=11)
        grafik(fig, 520)
        st.markdown(" &nbsp; ".join(f"<span style='color:{warna[s]}'>●</span> {s}" for s in urutan),
                    unsafe_allow_html=True)
    with t2:
        tabel(median.T.rename(columns=nama_kolom).round(2), height=495)
    with t3:
        tabel(df.groupby("CLUSTER")[KOLOM_PROFIL].mean().T.rename(columns=nama_kolom).round(2), height=495)
    insight("profil")

    bagian("Profil relatif", "Rata-rata z-score (merah di atas rata-rata, biru di bawah)")
    zz = pd.DataFrame(Z, columns=FITUR_FINAL, index=df.index).groupby(df["SEGMEN"]).mean().loc[urutan]
    peta_panas(zz, 470)
    s = st.segmented_control("Sidik jari segmen", urutan, default=urutan[0]) or urutan[0]
    fig = go.Figure(go.Scatterpolar(r=list(zz.loc[s]) + [zz.loc[s].iloc[0]], theta=FITUR_FINAL + FITUR_FINAL[:1],
                                    fill="toself", line=dict(color=warna[s], width=2), name=s))
    fig.add_scatterpolar(r=[0] * 12, theta=FITUR_FINAL + FITUR_FINAL[:1], mode="lines",
                         line=dict(color=SILVER, dash="dot"), name="Rata-rata seluruh nasabah")
    fig.update_layout(polar=dict(bgcolor=PANEL, radialaxis=dict(range=[-2.5, 1.6], gridcolor=GRID),
                                 angularaxis=dict(gridcolor=GRID)), legend=dict(orientation="h", y=-.12))
    grafik(fig, 500)
    insight("zscore")

    bagian("Decision tree", "Fitur yang paling membedakan segmen")
    X = pd.DataFrame(Z, columns=FITUR_FINAL)
    Xtr, Xte, ytr, yte = train_test_split(X, df["CLUSTER"].values, test_size=.2,
                                          stratify=df["CLUSTER"].values, random_state=42)
    pohon = DecisionTreeClassifier(max_depth=3, random_state=42).fit(Xtr, ytr)
    a, b = st.columns(2)
    a.metric("Akurasi data latih", f"{accuracy_score(ytr, pohon.predict(Xtr)):.3f}")
    b.metric("Akurasi data uji", f"{accuracy_score(yte, pohon.predict(Xte)):.3f}")
    imp = pd.Series(pohon.feature_importances_, index=FITUR_FINAL)
    imp = imp[imp > 0].sort_values()
    fig = px.bar(x=imp.values, y=imp.index, orientation="h", text_auto=".3f", color_discrete_sequence=[ACCENT],
                 labels={"x": "Importance", "y": ""})
    grafik(fig, 340)
    insight("pohon")

    bagian("Kontribusi", "Peran tiap segmen dalam portofolio (%)")
    kol = ["BALANCE", "PURCHASES", "CASH_ADVANCE", "PAYMENTS", "CREDIT_LIMIT"]
    kontribusi = (df.groupby("SEGMEN")[kol].sum() / df[kol].sum() * 100).loc[urutan]
    kontribusi.insert(0, "persen_nasabah", jumlah.loc[urutan] / len(df) * 100)
    panjang = kontribusi.reset_index().melt("SEGMEN")
    fig = px.bar(panjang, x="variable", y="value", color="SEGMEN", barmode="group", text_auto=".0f",
                 color_discrete_map=warna, labels={"variable": "", "value": "Persen terhadap total"})
    fig.update_layout(legend=dict(orientation="h", y=1.14))
    grafik(fig, 440)
    tabel(kontribusi.round(1))
    insight("kontribusi")


# ================================================================ DIREKTORI & SKRINING
def hal_nasabah():
    st.header("Direktori dan skrining nasabah")
    a, b, c = st.columns([2.4, 1.3, 1.3])
    pilih = a.multiselect("Segmen", urutan, default=urutan)
    filter_db = b.selectbox("Status DBSCAN", ["Semua nasabah", "Cluster inti (non-noise)", "Noise / perilaku tidak lazim"])
    cari = c.text_input("Cari CUST_ID", placeholder="C10001")
    hasil = df[df["SEGMEN"].isin(pilih)]
    if filter_db == "Cluster inti (non-noise)":
        hasil = hasil[~hasil["DBSCAN_NOISE"]]
    elif filter_db == "Noise / perilaku tidak lazim":
        hasil = hasil[hasil["DBSCAN_NOISE"]]
    if cari:
        hasil = hasil[hasil.index.str.contains(cari.strip(), case=False, regex=False)]
    st.caption(f"{ribuan(len(hasil))} nasabah cocok")
    tabel(hasil[["SEGMEN", "DBSCAN_NOISE", "BALANCE", "CREDIT_LIMIT", "CREDIT_UTIL", "PURCHASES",
                 "CASH_ADVANCE", "PAYMENTS", "PRC_FULL_PAYMENT"]].round(2), height=380)

    bagian("Skrining", "Petakan nasabah baru ke segmen & kartu virtual")
    with st.form("skrining"):
        a, b, c = st.columns(3)
        saldo = a.number_input("Saldo (BALANCE)", 0.0, value=1500.0, step=100.0)
        limit = a.number_input("Limit kredit", 50.0, value=3000.0, step=500.0)
        bayar = a.number_input("Total pembayaran", 0.0, value=850.0, step=100.0)
        belanja = b.number_input("Total belanja", 0.0, value=500.0, step=100.0)
        cicil = b.number_input("Belanja secara cicilan", 0.0, value=100.0, step=100.0)
        trx = b.number_input("Jumlah transaksi belanja", 0, value=8)
        tunai = b.number_input("Total cash advance", 0.0, value=0.0, step=100.0)
        f_saldo = c.slider("Frekuensi saldo berubah", 0.0, 1.0, 1.0)
        f_beli = c.slider("Frekuensi belanja", 0.0, 1.0, .5)
        f_tunai = c.slider("Frekuensi cash advance", 0.0, 1.0, 0.0)
        lunas = c.slider("Proporsi lunas penuh", 0.0, 1.0, 0.0)
        kirim = st.form_submit_button("Petakan segmen", type="primary")
    if kirim:
        if cicil > belanja:
            st.error("Belanja cicilan tidak boleh melebihi total belanja.")
        elif (belanja > 0) != (trx > 0):
            st.error("Total belanja dan jumlah transaksi harus sama-sama nol atau sama-sama terisi.")
        else:
            baru = pd.DataFrame([{
                "BALANCE": saldo, "BALANCE_FREQUENCY": f_saldo, "CREDIT_LIMIT": limit,
                "PURCHASES_FREQUENCY": f_beli, "CASH_ADVANCE_FREQUENCY": f_tunai,
                "PRC_FULL_PAYMENT": lunas, "CREDIT_UTIL": saldo / limit, "PAYMENT_RATIO": bayar / (saldo + 1),
                "CASH_SHARE": tunai / (tunai + belanja) if tunai + belanja else 0,
                "INST_SHARE": cicil / belanja if belanja else 0,
                "AVG_TICKET": belanja / trx if trx else 0}])[FITUR_FINAL]
            z_baru = M["scaler"].transform(np.log1p(baru))
            s = M["nama"][int(M["km"].predict(z_baru)[0])]
            jarak_terdekat = np.linalg.norm(Z - z_baru[0], axis=1)
            tetangga_dalam_eps = int((jarak_terdekat <= M["eps"]).sum())
            status_anomali = "Normal (dalam inti padat)" if tetangga_dalam_eps >= M["min_samples"] else "Perhatian (indikasi noise DBSCAN)"
            k1, k2 = st.columns([1.2, 1.8])
            with k1:
                st.markdown(kartu_kredit_html(
                    judul_kartu=s.upper(),
                    nomor=SEGMEN[s]["seri"],
                    pemegang=f"UTIL {saldo / limit:.0%}",
                    limit_str=f"${limit:,.0f}",
                    util_pct=(saldo / limit) * 100,
                    aksen=warna[s],
                    catatan=SEGMEN[s]["tier"],
                ), unsafe_allow_html=True)
            with k2:
                st.success(f"**{s}** · Status kepadatan: **{status_anomali}**\n\n{SEGMEN[s]['ciri']}\n\nSaran: {SEGMEN[s]['aksi']}")
                st.caption("Indikatif saja: dataset tidak memiliki label gagal bayar.")


# ================================================================ KESIMPULAN
def hal_kesimpulan():
    st.header("Kesimpulan")
    insight("kesimpulan")
    bagian("Strategi", "Rekomendasi per segmen")
    for kolom, s in zip(st.columns(len(urutan)), urutan):
        kolom.markdown(
            f"<div class='ins' style='border-left-color:{warna[s]};min-height:245px;padding:16px'>"
            f"<div style='font-size:.68rem;letter-spacing:.18em;color:#9CA3B2;font-weight:700'>{SEGMEN[s]['tier']}</div>"
            f"<b>{s}</b><h2 style='margin:4px 0'>{jumlah[s] / len(df):.1%}</h2><p>{SEGMEN[s]['aksi']}</p></div>",
            unsafe_allow_html=True)
    bagian("Ekspor", "Unduh data")
    a, b = st.columns(2)
    jenis = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    a.download_button("⬇ Dataset bersih (.xlsx)", ke_excel(M["bersih"]), "dataset_bersih_credit_card.xlsx", jenis)
    b.download_button("⬇ Hasil segmentasi + DBSCAN (.xlsx)", ke_excel(df), "hasil_segmentasi_credit_card.xlsx", jenis)


HALAMAN = [
    st.Page(hal_beranda, title="Beranda", default=True),
    st.Page(hal_data, title="Data", url_path="data"),
    st.Page(hal_eda, title="Eksplorasi", url_path="eksplorasi"),
    st.Page(hal_fitur, title="Fitur & PCA", url_path="fitur"),
    st.Page(hal_model, title="Klaster & Model", url_path="model"),
    st.Page(hal_segmen, title="Profil Segmen", url_path="segmen"),
    st.Page(hal_nasabah, title="Nasabah", url_path="nasabah"),
    st.Page(hal_kesimpulan, title="Kesimpulan", url_path="kesimpulan"),
]
st.navigation(HALAMAN, position="top").run()
