<h1 align="center">raw-sr</h1>
<p align="center"><b>Tahminden değil, gerçek ölçümden çoklu kare RAW süper çözünürlük.</b><br>
Elde çekilmiş RAW serileri için klasik sinyal işleme: alt-piksel hizalama, ileri-model MAP çözücü ve dürüst, piksel hizalı değerlendirme.</p>
<p align="center">
<a href="LICENSE"><img alt="Lisans: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
<img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
<img alt="Yapay sinir ağı yok" src="https://img.shields.io/badge/neural%20networks-none-success">
<img alt="Yerelde çalışır" src="https://img.shields.io/badge/runs-locally-informational">
</p>
<p align="center"><a href="README.md">English</a> · <b>Türkçe</b></p>

**Klasik çoklu kare RAW süper çözünürlük — yapay sinir ağı yok.** Elde çekilmiş bir RAW serisini birleştirir; kare başına yapay netleştirme değil, kareler arası gerçek alt-piksel bilgiyle çözünürlük ve gürültü kazancı sağlar.

![HDR+ 0919 2x dürüst 4 panelli karşılaştırma](docs/images/showcase_hdrplus_0919_2x.png)

*Elde çekilmiş bir bina cephesi (HDR+ `0919`, 8 kare), **2×** büyütülmüş. Panjur çizgileri, sensörün renk deseninin tek çekimde çözebileceğinden ince; bu yüzden tek karede **(1, 2)** geniş, sahte renkli bantlar (moiré) görünür. Sekiz kare birlikte gerçek çizgileri içerir: drizzle **(3)** onları geri kazanır, raw-sr'nin varsayılan çözücüsü **(4)** ek keskinleştirme olmadan (3)'ten %21 daha yüksek kontrastla ayırır. Sahte renk bantları tek karede `17`, drizzle'da `7`, raw-sr'de `2`'dir (8 bitlik düzey). Tüm paneller aynı piksel ızgarasında (kayma `0,01` px), aynı pozlamada ve `gamma = 2.2` ile gösterilir; alt satır 2× yakınlaştırmadır. **Dürüst not:** çok yakından bakınca (4)'te çizgi kontrastının yaklaşık %5'i kadar zayıf bir dikey dalgalanma kalır; Bayer örneklemesinin kalıntısıdır. Kaynak: HDR+ Burst Photography Dataset (Hasinoff vd., 2016), CC-BY-SA; bu görsel aynı lisansla paylaşılır.*


## Bu proje neden var?

Çoğu "yapay zekâ ile büyütme" aracı, görüntüyü bir sinir ağının başka fotoğraflardan öğrendiği ayrıntıyı **tahmin ederek** keskin gösterir. Sonuç inandırıcı görünebilir, ama eklenen ayrıntı bir tahmindir: fotoğrafladığınız sahnede hiç olmayabilir.

raw-sr bunun tersini yapar. Elde çekilmiş bir RAW serisi, aynı sahnenin birbirinden biraz kaymış gerçek örneklerini içerir; raw-sr bunları alt-piksel doğrulukla hizalar ve ölçülen bu örnekleri en iyi açıklayan yüksek çözünürlüklü görüntüyü **çözer** (Bayer örnekleme, lens bulanıklığı ve gürültü açıkça modellenir). Çıktının her pikseli gerçekten kaydedilmiş veriyle sınırlanır; uydurulmuş ayrıntı yoktur. Proje iddialarını da dürüst tutar: her sonuç tek kareye ve önceki yönteme karşı piksel hizalı gösterilir, ölçümler ve çekinceler yanında yazar.

## Neler yapar

- Elde çekilmiş RAW serisini (DNG, CR2, NEF, ARW ve LibRaw biçimleri) alt-piksel doğrulukla hizalar (öznitelik, yıldız ve faz korelasyonu adayları ham yeşil piksellerde inceltilir, sonra ileri model üzerinden yeniden hizalanır).
- 2×, 3× ve 4×'te Bayer örnekleme, optik bulanıklık ve renk matrisini birlikte çözen ileri-model MAP süper çözünürlük kullanır; CUDA GPU yoksa ya da kesirli ölçekte drizzle birleştirme.
- İsteğe bağlı klasik (nöral olmayan) RL-TV dekonvolüsyon + starlet dalgacık keskinleştirme.
- Kare başına uyum puanı (ZNCC), hizalama kalitesi ve hareket yeterliliği uyarıları gösterir; uyumsuz kareleri otomatik eler.
- 16-bit doğrusal ana TIFF ve görünüm eğrisi işlenmiş TIFF dışa aktarır.
- Electron + React masaüstü arayüzü, yerel FastAPI arka ucu; her şey kendi makinenizde çalışır.

## Nasıl çalışır

Elde çekilmiş bir RAW fotoğraf serisini birleştirerek **gerçek uzamsal çözünürlük artışı** ve gürültü azaltımı sağlayan masaüstü uygulaması — tek bir kareyi yapay olarak yumuşatan ya da halüsinasyon üreten bir araç değil.

Tamamen klasik bilgisayarlı görü ve sinyal işleme (OpenCV + NumPy + rawpy/LibRaw) kullanır: gürbüz alt-piksel homografi hizalaması, 2×/3×/4×'te Bayer örnekleme + optik bulanıklık + renk matrisini birlikte çözen ileri-model MAP süper çözünürlük (CUDA GPU yoksa ya da kesirli ölçekte drizzle birleştirme) ve isteğe bağlı klasik (nöral olmayan) RL-TV dekonvolüsyon + starlet dalgacık keskinleştirme. Yapay sinir ağı veya eğitilmiş model içermez.

## Hızlı başlangıç

Gereksinimler: Python 3.11+, Node.js 20+ ve `npm` (ayrıntılar aşağıda, “Kurulum ve çalıştırma”).

```bash
git clone https://github.com/turkerinal/raw-sr.git raw-sr
cd raw-sr
./run.sh
```

`run.sh` Python bağımlılıklarını ve arayüz paketlerini bu deponun içine kurar; hiçbir şeyi sisteme global olarak kurmaz.

**Linux AppImage (kurulum gerektirmez):** Releases sayfasından `raw-sr-<sürüm>-x86_64.AppImage` dosyasını indirin, çalıştırılabilir yapın (`chmod +x` ya da *Özellikler → Çalıştırılmasına izin ver*) ve çift tıklayın. Kendi Python'unu ve kütüphanelerini içerir (~280 MB); her makinede klasik CPU yoluyla çalışır. NVIDIA GPU varsa terminalden bir kez `./raw-sr-<sürüm>-x86_64.AppImage --install-gpu` çalıştırın: sürücünüze uygun CuPy'yi indirir (~2 GB, `~/.local/share/raw-sr/gpu-site` içine) ve 2×, 3× ve 4× işler artık MAP çözücüyü kullanır. AppImage'ı kendiniz derlemek için: `scripts/build_appimage.sh`.

**NVIDIA GPU (önerilir):** 2×/3×/4× varsayılanı olan MAP çözücü [CuPy](https://cupy.dev) ister; doğru paket CUDA sürümünüze bağlı olduğu için otomatik kurulmaz. Projenin ortamına kurun, ör. `venv/bin/pip install "cupy-cuda13x[ctk]"` (CUDA 13) ya da `venv/bin/pip install "cupy-cuda12x[ctk]"` (CUDA 12). CuPy ya da NVIDIA GPU yoksa her şey yine çalışır, ama `fusion="auto"` MAP yerine klasik `demosaic_drizzle` yolunu kullanır.

## Masaüstü uygulaması

Aşağıdaki görüntüler uygulamanın gerçek ekran görüntüleridir (tam ekran, 1920×1080); `scripts/gui_screenshots.cjs` ile Electron penceresinden alınmıştır. Veri: HDR+ `0919` serisi (8 kare). Bu çalıştırmada 2× varsayılanı olan ileri-model MAP çözücü CUDA GPU üzerinde çalıştı (sonuç panelindeki “Fusion engine: MAP solver (CUDA GPU)” satırı).

![Seri yüklendi: sol sütunda 8 kare, sağda kare önizlemesi](docs/images/gui_loaded.png)

**1. Seri yüklü.** Soldan sağa: kare listesi, süper çözünürlük oranı (varsayılan 2×), uyarılar (8 karelik seri 2× isteğini tam karşılamaz) ve bölge (ROI) önizlemesi.

![Ayarlar ve ROI paneli: hedef ROI ve arama alanı çizili](docs/images/gui_settings_roi.png)

**2. Ayarlar ve ROI.** Önizleme üzerinde sürüklenerek çizilen hedef ROI (`985×657`) ve arama alanı; oran, hareket yeterliliği (“sufficient”) ve **Process** düğmesi.

![Sonuç: önce/sonra karşılaştırması ve ölçümler](docs/images/gui_result.png)

**3. Sonuç.** Referans kare (2× yeniden örneklenmiş) ile süper çözünürlüklü sonucun yan yana, bağımsız yakınlaştırılabilir karşılaştırması; altında ölçümler (kare sayısı, kayma, ROI, HR boyutu).

![Hizalama puanı, kare başına ZNCC ve dışa aktarma düğmeleri](docs/images/gui_alignment_export.png)

**4. Hizalama ve dışa aktarma.** Hizalama puanı, kare başına ZNCC / artık kayma / “kept” durumu ve **Export Master (Linear)** / **Export Baked** düğmeleri.

*Ekran görüntülerindeki fotoğraf: HDR+ Burst Photography Dataset (Hasinoff vd., 2016), `0919_20150910_131720_137`, **CC-BY-SA**; bu görüntüler aynı lisansla paylaşılır.*

### İş akışı

1. **RAW Dosyalarını Seç…** — Aynı sahnenin elde çekilmiş serisini seçin (5–9 kare çalışır; en iyi sonuç için **20–40 kare** önerilir). DNG, CR2, NEF, ARW ve LibRaw destekli biçimler.
2. **SR Oranı** — **Varsayılan 2×** (önerilen). **3× ve 4× deneyseldir.**
3. **ROI (x, y, w, h)** — İşlenecek bölge (bellek koruması nedeniyle giriş en fazla `2048 × 2048` piksel).
4. **İşle** — Yükleme, hizalama ve birleştirme Python arka ucunda çalışır, iptal edilebilir.
5. **Dışa Aktar** — 16-bit doğrusal ana TIFF (`Export Master`), ekrandaki görünüm eğrisi işlenmiş 16-bit TIFF (`Export Baked`) veya klasik iyileştirilmiş çıktı (`enhanced` / `enhanced_baked`).

## Daha fazla karşılaştırma

| Sahne (2×) | Karşılaştırma |
|---|---|
| HDR+ `0382` (cam nesneler, iç mekân, CC-BY-SA) | ![HDR+ 0382 2x](docs/images/showcase_hdrplus_0382_2x.png) |
| Kendi 9 karelik DNG serisi (çatı kiremitleri) | ![Own 9-frame 2x](docs/images/showcase_own9_2x.png) |

### 4× Örnek (Deneysel)

![HDR+ 0382 4x deneysel karşılaştırma](docs/images/showcase_hdrplus_0382_4x.png)

*HDR+ `0382`, **4× (deneysel)**. 8–9 karelik kısa seriler 4× ızgaranın 16 alt-piksel konumundan yalnız 5–7'sini doldurur; 3× ve 4× bu yüzden deneysel olarak işaretlidir. Kaynak: HDR+ Burst Photography Dataset (Hasinoff vd., 2016), CC-BY-SA.*

## Ne kadar çözünürlük kazanıyorum?

Dürüst yanıt: **odak 2× oranındadır.** Elde çekilmiş bir seriden ne kadar gerçek çözünürlük kazanılacağı fiziksel olarak **kare sayısına** ve **alt-piksel çeşitliliğine** bağlıdır:

- **8–9 karelik kısa seriler** 2× ızgaranın (4 alt-piksel kutusu) 3–4'ünü doldurabilir; ancak 4× ızgarada (16 alt-piksel kutusu) yalnızca **5–7 kutu** dolar (`docs/AUDIT_C11.md`). Bu yüzden **2× varsayılan ve önerilen orandır**; **3× ve 4× deneyseldir** ve gerçek kazanç için **20–40 karelik seriler** önerilir.
- **Varsayılan MAP, optik bulanıklığı ileri modelde kendisi geri çözer;** ek keskinleştirme gerekmez ve önerilmez (sentetik GT `37,2 → 30,2 dB` düşer). Eski yolda (`demosaic_drizzle`, kesirli ölçekler ve GPU'suz makine) görünür netlik, temiz SR ana karesinin üzerine uygulanan **klasik iyileştirmeden** gelir.

<details>
<summary><b>Ölçüm tabloları ve sentetik yer-gerçeği sonuçları</b></summary>

### Gerçek serilerde ölçülen sonuçlar

Bir kare birleştirmenin dışında bırakılır, sonra sonuçtan tahmin edilir. Sonuç ne kadar iyiyse hata o kadar küçüktür. Rakam, drizzle'a göre dB cinsinden iyileşmedir (`scripts/eval_precise.py`):

| Seri | 2× | 3× | 4× |
|---|---|---|---|
| HDR+ `0382` (8 kare) | +2,76 | +2,30 | +2,29 |
| HDR+ `0919` (8 kare) | +1,56 | +2,50 | +2,47 |
| Pixel 4a (20 kare) | +0,90 | +1,15 | +0,99 |
| Samsung (14 kare) | +0,15 | −0,02 | −0,04 |
| own9 (9 kare, hareketli) | −1,71 | – | – |

`own9` daha düşük puan alır, çünkü içinden bir kişi yürür: raw-sr onu referans andaki yerinde tek kez gösterir, ölçüt ise bütün konumların ortalamasını ödüllendirir. O alan çıkarılınca ikisi başa baştır.

**Düz alanlardaki gürültü** (standart sapma, `scripts/make_showcase.py`):

| Seri (2×) | Tek kare | Tek kare + iyileştirme | Drizzle + iyileştirme | raw-sr varsayılanı (MAP) |
|---|---|---|---|---|
| HDR+ `0919` | 0,0037 | 0,0044 | 0,0016 | 0,0025 |
| HDR+ `0382` | 0,0027 | 0,0029 | 0,0021 | 0,0023 |
| own9 | 0,0026 | 0,0031 | 0,0013 | 0,0013 |

Bu sayfanın önceki sürümünde burada otomatik kenar MTF50 değerleri vardı. Görsellerle çeliştiği için kaldırıldı: moiré'yi ve keskinleştirme halelerini netlik sayıyor, seçtiği kenara göre de çok değişiyor. Fazla kare de kendiliğinden kazanç getirmez: el kayması ve paralaks 2×'teki kazancı sınırlar.

### Sentetik Yer-Gerçeği (Ground-Truth) Sonuçları — *Yalnız Sentetik Hedef*

Bilinen optik PSF + Bayer mozaik + Poisson/okuma gürültüsü modelinde (ISO 12233 eğik kenar + 36 kollu Siemens yıldızı; `docs/WP1_CFA_KR.md`, `docs/WP2_ENHANCE.md`):

- **Klasik iyileştirme (`raw_sr/core/enhance.py`, WP2):** 2×'te MTF50 **+%66,8** ve sensör yer-gerçeğine göre GT PSNR **+3,61 dB** (`30,22 → 33,83 dB`); 4×'te MTF50 **+%44,8** ve GT PSNR **+3,01 dB** (`30,42 → 33,44 dB`), sıfır düz-alan gürültü artışı.
- **Doğrudan Bayer CFA çekirdek regresyonu (`fusion="cfa_kr"`, WP1 — deneysel isteğe bağlı):** Sentetik hedefte 2×'te **+3,64 dB** (IBP=1) / **+4,22 dB** (IBP=0) ve 4×'te **+4,14 dB** kazanç sağlar; ancak gerçek veride renk matrisi farkı ve hız nedeniyle henüz varsayılan değildir (`demosaic_drizzle` varsayılan kalır).
- **İleri-model MAP SR (`fusion="map"`, WP8/WP11/WP12 — ilk sürüm, şimdi `map_mode="legacy"`):** Bayer örnekleme, optik bulanıklık ve kamera renk matrisi tek bir ileri modelde çözülür. Renk-adil son kıyasta (`docs/WP12_FINAL_COMPARISON.md`) sentetik GT'de **+7..+8 dB** (`30,22 → 37,20 dB`), test kartı benzetiminde **+3,5 dB** ve Siemens yıldızı f50 `0,350 → 0,418`; renk-adil gerçek held-out ölçütünde 5 serinin 4'ünde önde (`own9` −0,27 dB). Varsayılan `fusion="auto"`: 2×/3×/4×'te CUDA GPU varsa ve bölge bellek sınırının altındaysa MAP, yoksa `demosaic_drizzle`.
- **Hassas MAP (`map_mode="precise"`, WP17 — CUDA GPU ile 2×/3×/4×'te varsayılan):** Aşağıdaki çözücüye ileri model üzerinden yeniden hizalama, hareketli ya da örtülen alanların kare bazında elenmesi, derinliğe duyarlı akış ve seri içi çapraz doğrulama ekler. Gerçek serilerdeki sonuçlar yukarıdaki tablodadır. Daha uzun sürer: 1024 px bölge yaklaşık 40 sn. Ayrıntı ve sınırlar: [`docs/WP17_PRECISION.md`](docs/WP17_PRECISION.md).
- **Gerçek lens bulanıklığını çözen MAP (`map_mode="wp13"`, WP13/WP15 — önceki varsayılan):** İlk MAP sürümü ileri modelde yalnız piksel açıklığını içeriyordu; gerçek seride lens bulanıklığı (ölçülen σ `0,4–1,1` LR px) çözülmediği için görüntü yumuşak kalıyordu. Yeni sürüm lens bulanıklığını her kanal için seriden ölçer (tek referans kare ve birleşik görüntü kestirimlerinden küçüğü; yeterli kenar yoksa `0,35`), Poisson-Gauss gürültü modeli, L-BFGS çözücü, Huber-TV, renk ve Nyquist önselleriyle çözer; kareler arası uyumsuzluk (paralaks, parlak yansıma) olan yerlerde taşmayı yerel bir sınırla bastırır. Sentetik sahnede eski varsayılan + iyileştirmeden **+1,0 / +1,4 / +1,9 dB** (lens σ `0,35 / 0,60 / 0,90`); dört yayımlanabilir gerçek seride renk kayması `< %1`, kenar taşması eski yol + iyileştirmenin en fazla `1,3×`'ü, düz alan gürültüsü daha düşük. Önceki sürüm `map_mode="legacy"` ile seçilebilir. GPU'suz makinede `fusion="auto"` yine `demosaic_drizzle` kullanır (CPU'da MAP yaklaşık 13 dakika sürer). Klasik SR yöntemleri taraması ve isteğe bağlı PnP çözücü: `docs/WP14_RESEARCH.md`, `docs/WP14_PNP_SR.md`.
- **MAP çıktısına ek keskinleştirme uygulanmaz:** MAP bulanıklığı zaten geri çözer; WP2 keskinleştirmesi üstüne binince sentetik GT `37,20 → 30,23 dB` düşer (güç 0,05'te bile `32,9 dB`). Masaüstü arka ucunun "enhanced" dışa aktarması MAP ana karesinde varsayılan olarak hiçbir şey değiştirmez; açık `enhance_strength` verilirse uygulanır.

</details>

## Sınırlar (dürüst özet)

- **Yalnız sabit sahne + hareketli kamera.** MAP yolunda hareketli nesneler çoğunlukla hayaletlenmeden tek kez görünür ama çözünürlük kazanmaz; drizzle yolunda hayaletlenme olabilir.
- **2× önerilir; 3×/4× deneyseldir.** 3×/4× artık MAP kullanır ve dört gerçek serinin üçünde drizzle'dan ölçülür biçimde iyidir, ama kısa 8–9 karelik seriler 4× ızgaranın alt-piksel örneklerini dolduramaz; yüksek oranlar için 20–40 kare önerilir.
- **Giriş ROI sınırı `2048 × 2048` pikseldir.** Tam sensör döşeme (tiling) yolu henüz yoktur; bellek bütçesi otomatik korunur.
- **`cfa_kr` (doğrudan Bayer CFA) deneyseldir.** Sentetik hedefte +3,6 dB kazanç verir; gerçek veride renk matrisi ve hız iyileştirmesi tamamlanana kadar isteğe bağlıdır (`fusion="cfa_kr"`).

## Teknik ayrıntılar

Aşağıdaki bölümler açılır/kapanır; uzun teknik ayrıntı ve ölçümler burada tutulur.

<details>
<summary><b>Klasik İyileştirme Çıktısı (Nöral Ağ Yok)</b></summary>

Doğrusal SR ana karesi (`SRResult.hr`) hiçbir zaman bozulmaz. İsteğe bağlı iyileştirme (`raw_sr/core/enhance.py`) ayrı bir son-işlem adımıdır:

1. **Yalnız parlaklık (Rec. 709 Y) işleme:** Renk gürültüsü büyümez, bellek ve süre 3× azalır.
2. **Kenardan optik PSF kestirimi + RL-TV dekonvolüsyon:** Gürültüye uyarlanan toplam varyasyon (TV) düzenlileştirmesi, Morozov uyuşmazlık durdurma ölçütü ve yerel aralık halesizleştirme (deringing).
3. **À-trous Starlet (B3 spline) çok ölçekli keskinleştirme:** 3 ölçekli dalgacık ayrıştırması, `3σ` yumuşak eşikleme ile düz alanları korur.
4. **Adil kıyas tabanı:** Aynı ayarlar tek kareye de uygulanarak (`enhance_fair_pair`) gerçek çoklu-kare avantajı şeffaf biçimde gösterilir.

> **Ne içindir?** Sabit bir sahnenin *elde çekilmiş* (hafif kamera hareketli) fotoğraf serisi. Kareler arasındaki alt-piksel kaymalar gerçek uzamsal bilgi taşır.
>
> **Ne için değildir?** Hareketli nesneler (insanlar, araçlar, hayvanlar, rüzgârda yapraklar, akarsu). Kareler arası sahne hareketi hizalama modelini bozar ve hayaletlenmeye yol açar.

</details>

<details>
<summary><b>Kurulum ve Çalıştırma</b></summary>

Gereksinimler:
- **Python 3.11+** (`rawpy` / `opencv-python` için C derleme ortamı)
- **Node.js 20+** ve `npm` (Electron arayüzü için)
- Linux'ta GUI için X11/Wayland (başsız testler için `RAW_SR_PREFLIGHT_ONLY=1` ve `pytest` kullanılabilir)

```bash
git clone https://github.com/turkerinal/raw-sr.git raw-sr
cd raw-sr
./run.sh                 # geliştirme: Vite + Electron
```

Diğer başlatma kipleri:

```bash
RAW_SR_PROD=1 ./run.sh            # üretim paketi oluştur ve başlat
RAW_SR_PREFLIGHT_ONLY=1 ./run.sh  # Python bağımlılıklarını kur, tanı yazdır, çık
RAW_SR_DEV=1 ./run.sh             # requirements-dev.txt kurulumunu da yap
```

</details>

<details>
<summary><b>Bağımsız HDR+ Veri Kümesi Değerlendirmesi</b></summary>

Projenin kendi serisinden tamamen bağımsız olarak Google'ın herkese açık **HDR+ Burst Photography Dataset** (`20171106_subset`, Hasinoff vd., 2016, **CC-BY-SA**) veri kümesinden insan içermeyen 4 seri (`0919`, `0382`, `33TJ`, `6G7M`) değerlendirilmiştir. Ayrıntılı tablo, lisans ve atıf bilgileri [`docs/HDRPLUS_EVAL.md`](docs/HDRPLUS_EVAL.md) dosyasındadır.

- **Pozlama aykırı kare koruması (düzeltildi):** HDR+ `33TJ` ve `6G7M` serilerindeki ~3,8× uzun pozlamalı son kare (`N009`) artık `max_exposure_ratio=1.5` eşiğiyle referans seçiminden önce otomatik reddedilir ve kalan karelerin pozlaması referansa normalize edilir (`docs/WP1_CFA_KR.md`).

</details>

<details>
<summary><b>Testler</b></summary>

```bash
python3 -m venv venv
venv/bin/pip install -r requirements-dev.txt
venv/bin/python -m pytest -q
```

Testlerin çalıştırıldığı bağımlılık sürümlerini birebir kurmak için `pip install` komutuna `-c constraints.txt` ekleyin.

Kapsamlı test paketi (`tests/` + `desktop/backend/tests/`) gerçek seri olmadığında ilgili testleri temiz biçimde atlar (`RAW_SR_TEST_DATA=/yol/seri` ile gerçek seri testleri etkinleştirilir).

</details>

<details>
<summary><b>Belgeler Dizini</b></summary>

| Belge | İçerik |
|---|---|
| [`docs/AUDIT_C11.md`](docs/AUDIT_C11.md) | Yayımlanan görsellerin bağımsız denetimi ve çözünürlük kaybının 5 kök nedeni |
| [`docs/IMPROVEMENT_PLAN_C11.md`](docs/IMPROVEMENT_PLAN_C11.md) | Klasik SR iyileştirme planı (WP1 + WP2) |
| [`docs/WP1_CFA_KR.md`](docs/WP1_CFA_KR.md) | Doğrudan Bayer CFA çekirdek regresyonu (`cfa_kr`) ve pozlama aykırı kare koruması |
| [`docs/WP2_ENHANCE.md`](docs/WP2_ENHANCE.md) | Klasik RL-TV + starlet çözünürlük iyileştirme (`raw_sr/core/enhance.py`) |
| [`docs/HDRPLUS_EVAL.md`](docs/HDRPLUS_EVAL.md) | Halka açık HDR+ veri kümesi (CC-BY-SA) üzerinde bağımsız değerlendirme |
| [`docs/WP17_PRECISION.md`](docs/WP17_PRECISION.md) | Güncel varsayılan: hassas hizalama ve MAP, ölçümler ve sınırlar |
| [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md) | Kabul ölçütleri ve `PASS/FAIL/N-A` yöntemi |
| [`docs/BENCHMARK.md`](docs/BENCHMARK.md) | Performans, bellek ve doğruluk ölçümleri |
| [`docs/IBP_AND_HELDOUT.md`](docs/IBP_AND_HELDOUT.md) | IBP ve dürüst held-out metriği ayrıntıları |
| [`docs/SPEC.md`](docs/SPEC.md) | Ürün teknik şartnamesi |

</details>

<details>
<summary><b>Yol Haritası</b></summary>

- **MAP için döşeme (tiling) ve CPU hızı:** bellek sınırını (`3072² HR px × 9 kare`) kaldırmak ve GPU'suz makinede de MAP'i varsayılan yapmak.
- **20–40 karelik uzun seriler için bellek-verimli döşeme (tiling):** `2048 × 2048` ROI sınırını kaldırmak.
- **Masaüstü arayüzünde iyileştirme (WP2) önizleme ve güç kaydırıcısı:** `subtle / balanced / astro` ön ayarlarını doğrudan arayüzden kontrol etmek.

</details>

## Lisans ve veri notları

- **Kod:** Apache Lisansı 2.0 ([`LICENSE`](LICENSE)), Copyright 2026 turkerinal. Kapalı ya da ticari ürünler dahil kullanabilir, değiştirebilir ve yeniden dağıtabilirsiniz. Bunu ya da buna dayanan bir çalışmayı dağıtırsanız lisansı, telif satırlarını ve bu projenin adını ve adresini taşıyan [`NOTICE`](NOTICE) içeriğini koruyun, değiştirdiğiniz dosyaları belirtin.
- **Bir hizmette ya da makalede mi kullanıyorsunuz?** Lisans zorunlu tutmaz, ama https://github.com/turkerinal/raw-sr adresine bağlantı vermeniz memnun eder.
- HDR+ görselleri ve ekran görüntüleri: HDR+ Burst Photography Dataset (Hasinoff vd., 2016), **CC-BY-SA**; aynı lisansla paylaşılır.
- Samsung 14 serisi (Bhat vd. 2021, **CC BY-NC-SA 4.0**, ticari olmayan kullanım): yalnız ölçümlerde kullanıldı; hiçbir görseli bu depoda yoktur.
- Pixel 4a serisi yalnız dahili ölçümler içindir; hiçbir görseli yayımlanmaz.
- `bm3d` (yalnız isteğe bağlı PnP referans üst sınırı, `docs/WP14_PNP_SR.md`) ticari olmayan bir kütüphanedir; varsayılan yolun parçası değildir.
- `own9` görselleri yazarın kendi 9 karelik serisidir.
