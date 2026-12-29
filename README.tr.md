<h1 align="center">raw-sr</h1>
<p align="center"><b>Tahminden değil, gerçek ölçümden çoklu kare RAW süper çözünürlük.</b><br>
Elde çekilmiş RAW serileri için klasik sinyal işleme: alt-piksel hizalama ve piksel hizalı değerlendirme.</p>
<p align="center">
<a href="LICENSE"><img alt="Lisans: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
<img alt="Tauri 2 + Rust" src="https://img.shields.io/badge/desktop-Tauri%202%20%2B%20Rust-blue">
<img alt="Yapay sinir ağı yok" src="https://img.shields.io/badge/neural%20networks-none-success">
<img alt="Yerelde çalışır" src="https://img.shields.io/badge/runs-locally-informational">
</p>
<p align="center"><a href="README.md">English</a> · <b>Türkçe</b></p>

**Klasik çoklu kare RAW süper çözünürlük — yapay sinir ağı yok.** Elde çekilmiş bir RAW serisini birleştirir; tek bir kareyi yapay olarak keskinleştirmek yerine kareler arasındaki gerçek alt-piksel bilgisinden çözünürlük ve gürültü kazancı sağlar.

![HDR+ 0919 2x dürüst 4 panelli karşılaştırma](docs/images/showcase_hdrplus_0919_2x.png)

*Tarihsel Python karşılaştırması: elde çekilmiş bir bina cephesi (HDR+ `0919`, 8 kare), **2×** büyütülmüş. Panjur çizgileri, sensörün renk deseninin tek çekimde çözebileceğinden ince; bu yüzden tek karede **(1, 2)** geniş, sahte renkli bantlar (moiré) görünür. Sekiz kare birlikte gerçek çizgileri içerir: drizzle **(3)** onları geri kazanır, Python MAP çözücü **(4)** ek keskinleştirme olmadan (3)'ten %21 daha yüksek kontrastla ayırır. Sahte renk bantları tek karede `17`, drizzle'da `7`, MAP ile `2`'dir (8 bitlik düzey). Tüm paneller aynı piksel ızgarasında (kayma `0,01` px), aynı pozlamada ve `gamma = 2.2` ile gösterilir; alt satır 2× yakınlaştırmadır. **Dürüst not:** çok yakından bakınca (4)'te çizgi kontrastının yaklaşık %5'i kadar zayıf bir dikey dalgalanma kalır; Bayer örneklemesinin kalıntısıdır. Kaynak: HDR+ Burst Photography Dataset (Hasinoff vd., 2016), CC-BY-SA; bu görsel aynı lisansla paylaşılır.*

## Bu proje neden var?

Çoğu "yapay zekâ ile büyütme" aracı, görüntüyü bir sinir ağının başka fotoğraflardan öğrendiği ayrıntıyı **tahmin ederek** keskin gösterir. Sonuç inandırıcı görünebilir, ama eklenen ayrıntı bir tahmindir: fotoğrafladığınız sahnede hiç olmayabilir.

raw-sr elde çekilmiş bir RAW serisindeki gerçek, hafifçe kaymış örneklerden çalışır. Kareleri hizalar ve ölçümlerini daha ince bir ızgarada birleştirir. Aşağıdaki araştırma karşılaştırmaları, ölçümler ve çekincelerle birlikte tek kare ve önceki yöntemlerle kıyası gösterir.

## Tauri 2 masaüstü uygulaması

İngilizce/Türkçe React arayüzü, Rust motorunu doğrudan Tauri IPC üzerinden çağırır. Bir RAW serisini yüklemek, önizlemeleri ve hizalamayı incelemek, hedef bölge (ROI) seçmek, önce/sonra karşılaştırmak ve 16-bit doğrusal ana veya görünüm eğrisi işlenmiş TIFF dışa aktarmak için kullanılır. Tüm işleme yerelde çalışır.

Geçiş testleri sentetik bir DNG serisi kullanır ve Rust motoru RAW çözme için `rawler` kullanır. Dosya seçicide bir uzantının yer alması her kamera modelinin desteklendiğini kanıtlamaz. GPU hızlandırma uyumlu bir `wgpu` donanım adaptörüne bağlıdır; uygun GPU yoksa uygulama CPU üzerinde `Drizzle` ile çalışır. Aşağıdaki tarihsel Python/CUDA sonuçları Rust doğruluk, hız veya özellik denkliğini kanıtlamaz. İsteğe bağlı Python RL-TV/starlet iyileştirmesi mevcut masaüstü dışa aktarma akışının dışındadır. Fikstür kapsamı ve kalan farklar için [geçiş notlarına](docs/TAURI_MIGRATION.md) bakın.

## Hızlı başlangıç

Kaynaktan derlemek için Node.js 22+, npm, güncel kararlı Rust ve [Tauri v2 platform gereksinimlerini](https://v2.tauri.app/start/prerequisites/) kurun.

```bash
git clone https://github.com/turkerinal/raw-sr.git raw-sr
cd raw-sr
./run.sh
```

İlk çalıştırmada `run.sh` arayüz paketlerini yerel olarak kurar. Masaüstü derlemesi ve testler Python ya da Electron gerektirmez.

**Linux paketleri (AppImage ve `.deb`):** `scripts/build_appimage.sh` Tauri paketleyicisini çağırır. Önceden derlenmiş Ubuntu 22.04+ (en az glibc 2.35) `.AppImage` ve `.deb` paketleri GitHub Releases sayfasında paylaşılır. `.AppImage` dosyasını çalıştırılabilir yapıp (`chmod +x`) doğrudan başlatabilir veya `.deb` paketini `apt` ile kurabilirsiniz (`libwebkit2gtk-4.1-0`, `libgtk-3-0`).

## Masaüstü uygulaması

Aşağıdaki 1920×1080 ekran görüntüleri tarihsel Electron/Python uygulamasını gösterir (`scripts/gui_screenshots.cjs`, HDR+ `0919`, 8 kare, CUDA GPU üzerinde Python MAP 2×).

![Seri yüklendi: sol sütunda 8 kare, sağda kare önizlemesi](docs/images/gui_loaded.png)

**1. Seri yüklü.** Soldan sağa: kare listesi, süper çözünürlük oranı (varsayılan 2×), uyarılar ve bölge (ROI) önizlemesi.

![Ayarlar ve ROI paneli: hedef ROI ve arama alanı çizili](docs/images/gui_settings_roi.png)

**2. Ayarlar ve ROI.** Önizleme üzerinde sürüklenerek çizilen hedef ROI (`985×657`) ve arama alanı; oran, hareket yeterliliği ve **İşle** düğmesi.

![Sonuç: önce/sonra karşılaştırması ve ölçümler](docs/images/gui_result.png)

**3. Sonuç.** Referans kare (2× yeniden örneklenmiş) ile süper çözünürlüklü sonucun yan yana, bağımsız yakınlaştırılabilir karşılaştırması; altında ölçümler.

![Hizalama puanı, kare başına ZNCC ve dışa aktarma düğmeleri](docs/images/gui_alignment_export.png)

**4. Hizalama ve dışa aktarma.** Hizalama puanı, kare başına ZNCC / artık kayma / kullanım durumu ve 16-bit TIFF dışa aktarma düğmeleri.

*Ekran görüntülerindeki fotoğraf: HDR+ Burst Photography Dataset (Hasinoff vd., 2016), `0919_20150910_131720_137`, **CC-BY-SA**; bu görüntüler aynı lisansla paylaşılır.*

### İş akışı

1. **RAW Dosyası Ekle…** — Aynı sabit sahnenin elde çekilmiş serisini seçin veya bırakın. İşleme istek başına en fazla 24 dosya kabul eder.
2. **SR Oranı** — **2×** ile başlayın. Rust işleme komutu 1×–4× oranlarını kabul eder; 3× ve 4× deneyseldir.
3. **ROI (x, y, w, h)** — İşlenecek bölgeyi seçin. Uygulama kaynak ve çıktı piksel sayılarını sınırlar; yüksek oran daha küçük bölge gerektirebilir.
4. **İşle** — İlerlemeyi izleyin ve gerekirse **İptal** ile durdurun.
5. **Dışa Aktar** — 16-bit doğrusal ana TIFF (**Ana TIFF**) veya görünüm eğrisi işlenmiş 16-bit TIFF (**İşlenmiş TIFF**) kaydedin.

## Daha fazla tarihsel Python karşılaştırması

| Sahne (2×) | Karşılaştırma |
|---|---|
| HDR+ `0382` (cam nesneler, iç mekân, CC-BY-SA) | ![HDR+ 0382 2x](docs/images/showcase_hdrplus_0382_2x.png) |
| Kendi 9 karelik DNG serisi (çatı kiremitleri) | ![Own 9-frame 2x](docs/images/showcase_own9_2x.png) |

### 4× Örnek (Deneysel)

![HDR+ 0382 4x deneysel karşılaştırma](docs/images/showcase_hdrplus_0382_4x.png)

*HDR+ `0382`, **4× (deneysel)**. 8–9 karelik kısa seriler 4× ızgaranın 16 alt-piksel konumundan yalnız 5–7'sini doldurur; 3× ve 4× bu yüzden deneysel olarak işaretlidir. Kaynak: HDR+ Burst Photography Dataset (Hasinoff vd., 2016), CC-BY-SA.*

## Tarihsel araştırma: bir seriden ne kadar çözünürlük kazanılır?

Aşağıdaki Python referans deneyleri **2×** oranını öne çıkarır. Elde çekilmiş bir seriden kazanılabilecek gerçek çözünürlük **kare sayısına** ve **alt-piksel çeşitliliğine** bağlıdır:

- **8–9 karelik kısa seriler** 2× ızgaranın 4 alt-piksel kutusunun 3–4'ünü, ama 4× ızgaranın 16 kutusunun yalnızca **5–7'sini** doldurur (`docs/AUDIT_C11.md`). Bu yüzden **2× varsayılan ve önerilen orandır**; **3× ve 4× deneyseldir** ve **20–40 karelik serilerden** yarar görür.
- **Varsayılan MAP, optik bulanıklığı ileri modelde geri çözer;** ek keskinleştirme gerekmez ve önerilmez.

<details>
<summary><b>Ölçüm tabloları ve sentetik yer-gerçeği sonuçları</b></summary>

### Gerçek serilerde ölçülen sonuçlar

Bir kare birleştirmenin dışında bırakılır, sonra sonuçtan tahmin edilir (`scripts/eval_precise.py`, drizzle'a göre dB kazancı):

| Seri | 2× | 3× | 4× |
|---|---|---|---|
| HDR+ `0382` (8 kare) | +2,76 | +2,30 | +2,29 |
| HDR+ `0919` (8 kare) | +1,56 | +2,50 | +2,47 |
| Pixel 4a (20 kare) | +0,90 | +1,15 | +0,99 |
| Samsung (14 kare) | +0,15 | −0,02 | −0,04 |
| own9 (9 kare, hareketli) | −1,71 | – | – |

**Düz alanlardaki gürültü** (standart sapma, `scripts/make_showcase.py`):

| Seri (2×) | Tek kare | Tek kare + iyileştirme | Drizzle + iyileştirme | raw-sr varsayılanı (MAP) |
|---|---|---|---|---|
| HDR+ `0919` | 0,0037 | 0,0044 | 0,0016 | 0,0025 |
| HDR+ `0382` | 0,0027 | 0,0029 | 0,0021 | 0,0023 |
| own9 | 0,0026 | 0,0031 | 0,0013 | 0,0013 |

</details>

<details>
<summary><b>Testler</b></summary>

```bash
cd desktop
npm ci
npm test
npm run build
cargo test --locked --manifest-path engine/Cargo.toml
cargo test --locked --manifest-path src-tauri/Cargo.toml --features tauri/custom-protocol
cargo test --locked --manifest-path parity/Cargo.toml
```

Uygulama ve denklik testleri [`tests/fixtures/tauri_parity`](tests/fixtures/tauri_parity) içindeki sentetik DNG/NPZ/TIFF fikstürlerini okur; Python yalnız tarihsel referansları yeniden üretmek için gerekir.

</details>

<details>
<summary><b>Belgeler Dizini</b></summary>

| Belge | İçerik |
|---|---|
| [`docs/TAURI_MIGRATION.md`](docs/TAURI_MIGRATION.md) | Rust/Tauri geçiş fikstürleri, kapsam ve deneme kayıtları |
| [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) | Üçüncü taraf lisans bildirimleri, kaynak arşivleri ve `rawler` yeniden bağlama yönergeleri |
| [`docs/AUDIT_C11.md`](docs/AUDIT_C11.md) | Yayımlanan görsellerin bağımsız denetimi |
| [`docs/WP17_PRECISION.md`](docs/WP17_PRECISION.md) | Python hassas hizalama ve MAP ölçümleri ile sınırları |
| [`docs/HDRPLUS_EVAL.md`](docs/HDRPLUS_EVAL.md) | Halka açık HDR+ veri kümesi (CC-BY-SA) değerlendirmesi |
| [`docs/SPEC.md`](docs/SPEC.md) | Ürün teknik şartnamesi |

</details>

## Lisans ve veri notları

- **Kod:** Apache Lisansı 2.0 ([`LICENSE`](LICENSE)), Copyright 2026 turkerinal. Kapalı ya da ticari ürünler dahil kullanabilir, değiştirebilir ve yeniden dağıtabilirsiniz. Bunu ya da buna dayanan bir çalışmayı dağıtırsanız lisansı, telif satırlarını ve bu projenin adını ve adresini taşıyan [`NOTICE`](NOTICE) içeriğini koruyun, değiştirdiğiniz dosyaları belirtin.
- **Üçüncü taraf çalışma zamanı lisansları ve yeniden bağlama:** Masaüstü ikilisi değiştirilmemiş [`rawler`](https://github.com/dnglab/dnglab) 0.8.0 (**LGPL-2.1**, [`LICENSES/LGPL-2.1.txt`](LICENSES/LGPL-2.1.txt)) ve [`option-ext`](https://github.com/soc/option-ext) 0.2.0 (**MPL-2.0**, [`LICENSES/MPL-2.0.txt`](LICENSES/MPL-2.0.txt)) kütüphanelerini statik olarak bağlar; ayrıca LibRaw'dan uyarlanan BSD-3-Clause lisanslı bir DCB mozaik çözme uygulaması içerir. Tam üçüncü taraf bildirimleri, karşılık gelen kaynak arşivleri ve LGPL-2.1 Bölüm 6 uyarınca `rawler`'ı değiştirip `raw-sr`'yi yeniden bağlama yönergeleri [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) dosyasında, ikili paketlerin içinde ve GitHub Release sayfasındaki kaynak arşivleriyle birlikte sunulur.
- **Bir hizmette ya da makalede mi kullanıyorsunuz?** Lisans zorunlu tutmaz, ama https://github.com/turkerinal/raw-sr adresine bağlantı vermeniz memnun eder.
- HDR+ görselleri ve ekran görüntüleri: HDR+ Burst Photography Dataset (Hasinoff vd., 2016), **CC-BY-SA**; aynı lisansla paylaşılır.
- Samsung 14 serisi (Bhat vd. 2021, **CC BY-NC-SA 4.0**, ticari olmayan kullanım): yalnız ölçümlerde kullanıldı; hiçbir görseli bu depoda yoktur.
- Pixel 4a serisi yalnız dahili ölçümler içindir; hiçbir görseli yayımlanmaz.
- `own9` görselleri yazarın kendi 9 karelik serisidir.
