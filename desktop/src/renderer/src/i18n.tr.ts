/** Turkish texts. Keys are the English source strings used in the components. */
export const TR: Record<string, string> = {
  // Header
  'RAW Multi-Frame Super-Resolution': 'RAW Çoklu Kare Süper Çözünürlük',
  'Classical multi-frame SR — no AI': 'Klasik çoklu kare yöntemi, yapay zekâ yok',
  Auto: 'Otomatik',
  On: 'Açık',
  Off: 'Kapalı',
  'Engine ready': 'Motor hazır',
  'Engine offline': 'Motor kapalı',
  'Connecting…': 'Bağlanıyor…',
  'Add RAW Files…': 'RAW Dosyası Ekle…',
  Language: 'Dil',
  'About raw-sr': 'raw-sr hakkında',
  Minimize: 'Simge durumuna küçült',
  Maximize: 'Ekranı kapla',
  Restore: 'Önceki boyuta dön',
  Close: 'Kapat',
  'GPU (OpenCL) mode': 'GPU (OpenCL) modu',
  'Ghost suppression': 'Hayalet giderme',
  'Ghost suppression mode': 'Hayalet giderme modu',
  'OpenCL device: {device}.': 'OpenCL aygıtı: {device}.',
  'Brand-agnostic GPU acceleration (OpenCL): the alignment warps and the fusion deposition run on the GPU when they measure faster; Auto decides per run.':
    'Her marka ekran kartında çalışan GPU hızlandırma (OpenCL): hizalama ve birleştirme, GPU daha hızlı ölçülürse GPU’da çalışır. Otomatik, her işlemde kendisi karar verir.',
  'Engine: CPU': 'Motor: CPU',
  'Engine: GPU': 'Motor: GPU',
  'Ghost suppression (robust fusion): across-frame Tukey weights down-weight pixels that disagree with the burst, removing ghost trails from a moving subject or parallax. Auto = only suppress when a moving subject is detected; On = always robust weights; Off = plain fusion. Robust weights can cost some fine detail on a still scene, so Auto stays honest.':
    'Hayalet giderme: diğer karelerle uyuşmayan piksellerin ağırlığı düşürülür; hareket eden nesnelerin veya paralaksın bıraktığı izler silinir. Otomatik = yalnız hareket bulununca; Açık = her zaman; Kapalı = düz birleştirme. Sabit sahnede biraz ince ayrıntı kaybettirebilir, bu yüzden Otomatik önerilir.',

  // App menu entry (AppImage)
  'Add raw-sr to your application menu, with its icon?':
    'raw-sr, simgesiyle birlikte uygulama menüsüne eklensin mi?',
  'Add to menu': 'Menüye ekle',
  'Not now': 'Şimdi değil',
  'raw-sr was added to the application menu.': 'raw-sr uygulama menüsüne eklendi.',
  'Could not add the menu entry: {error}': 'Menüye eklenemedi: {error}',

  // Status slot and toasts
  'Designed for **static scenes** photographed with a moving camera. It does not produce reliable results for moving subjects (vehicles, people, animals, water, foliage in wind).':
    '**Sabit sahnelerin** elde, hafif oynayan kamerayla çekilmiş serileri içindir. Hareketli konularda (araç, insan, hayvan, su, rüzgârda yaprak) güvenilir sonuç vermez.',
  'Native file dialog is only available in the desktop app.':
    'Dosya seçme penceresi yalnız masaüstü uygulamasında var.',
  '{n} file(s) rejected — not RAW or unreadable.': '{n} dosya reddedildi: RAW değil veya okunamıyor.',
  'Failed to load files: {error}': 'Dosyalar yüklenemedi: {error}',
  'Analysis failed: {error}': 'Analiz başarısız: {error}',
  'Processing error: {error}': 'İşleme hatası: {error}',
  'Processing failed: {error}': 'İşleme başarısız: {error}',
  'Not enough memory: {error}': 'Bellek yetmedi: {error}',
  'Render failed: {error}': 'Görüntü oluşturulamadı: {error}',
  'Export is only available in the desktop app.': 'Dışa aktarma yalnız masaüstü uygulamasında var.',
  'Saved to {path}': 'Kaydedildi: {path}',
  'Export failed: {error}': 'Dışa aktarılamadı: {error}',
  'Processing failed': 'İşleme başarısız',
  'Ready.': 'Hazır.',
  'Starting…': 'Başlıyor…',
  'Processing complete': 'İşlem tamamlandı',
  'Processing cancelled.': 'İşlem iptal edildi.',
  'Cancelled.': 'İptal edildi.',
  'Cancelling…': 'İptal ediliyor…',
  'Error.': 'Hata.',
  'Done.': 'Bitti.',
  'Not enough memory.': 'Bellek yetmedi.',
  'Registering frames…': 'Kareler hizalanıyor…',
  'Building report…': 'Rapor hazırlanıyor…',

  // Files
  Frames: 'Kareler',
  '{active}/{total} active': '{active}/{total} etkin',
  '{n} active': '{n} etkin',
  '{n} frame': '{n} kare',
  '{n} frames': '{n} kare',
  '{n} auto-blurry': '{n} bulanık',
  '{n} skipped': '{n} atlandı',
  'Loading…': 'Yükleniyor…',
  '+ Add RAW files': '+ RAW dosyası ekle',
  '+ Add': '+ Ekle',
  'Reading RAW files…': 'RAW dosyaları okunuyor…',
  'No RAW frames yet': 'Henüz RAW kare yok',
  'Add a handheld burst of the same static scene (2–20 frames).':
    'Aynı sabit sahnenin elde çekilmiş serisini ekleyin (2–20 kare).',
  'Auto-flagged blurry frames are still used. Use “Skip” to override and exclude one; “Include” restores it.':
    'Bulanık işaretlenen kareler yine de kullanılır. Birini dışarıda bırakmak için “Atla”, geri almak için “Dahil et”.',
  'kept · ZNCC {v}': 'kullanıldı · ZNCC {v}',
  kept: 'kullanıldı',
  dropped: 'elendi',
  skipped: 'atlandı',
  '⚠ blurry': '⚠ bulanık',
  'Auto-flagged blurry (low sharpness)': 'Otomatik olarak bulanık işaretlendi (keskinlik düşük)',
  'Override the flag and include this frame again': 'Bu kareyi yeniden dahil et',
  'Override the flag and skip this frame': 'Bu kareyi atla',
  '↺ Include': '↺ Dahil et',
  Skip: 'Atla',
  'Remove {name}': '{name} dosyasını kaldır',
  'Rejected files': 'Reddedilen dosyalar',
  'Only RAW files are supported. Rejected files are not DNG, CR2/CR3, NEF/NRW, ARW/SRF/SR2, RAF, RW2, ORF, PEF, RAW, TIF or TIFF — or they could not be decoded.':
    'Yalnız RAW dosyaları desteklenir: DNG, CR2/CR3, NEF/NRW, ARW/SRF/SR2, RAF, RW2, ORF, PEF, RAW, TIF, TIFF. Reddedilenler bunlardan biri değil veya açılamadı.',
  'Rejected by RAW validation.': 'RAW denetiminden geçmedi.',

  // Process
  'Super-Resolution': 'Süper Çözünürlük',
  'Super-resolution ratio': 'Büyütme oranı',
  '(experimental)': '(deneysel)',
  'Fine-tune': 'İnce ayar',
  'Recommended: 2× (default). 3×/4× are experimental and benefit from 20–40 frames. Type any value ≥ 1 or drag the slider.':
    'Önerilen: 2× (varsayılan). 3×/4× deneyseldir, 20–40 kare ile daha iyi olur. 1 ve üzeri bir değer yazın veya kaydırıcıyı çekin.',
  'Requested vs achievable': 'İstenen ve ulaşılabilir',
  'achievable ~{v}': 'ulaşılabilir ~{v}',
  'Requested {r} · achievable ~{a}': 'İstenen {r} · ulaşılabilir ~{a}',
  '({p}% of request)': '(isteğin %{p}’i)',
  'Measuring achievable resolution…': 'Ulaşılabilir çözünürlük ölçülüyor…',
  'Motion supports the requested ratio.': 'Kareler arası kayma bu oranı destekliyor.',
  'Near the limit — output may be slightly softer than requested.':
    'Sınıra yakın; sonuç istenenden biraz yumuşak olabilir.',
  'Insufficient subpixel diversity; lower the ratio or add well-shifted frames.':
    'Piksel altı çeşitlilik yetersiz; oranı düşürün veya daha farklı kaymış kareler ekleyin.',
  'Motion sufficiency': 'Hareket yeterliliği',
  'no data': 'veri yok',
  'Add frames to analyze sub-pixel shift between exposures.':
    'Kareler arasındaki piksel altı kaymayı ölçmek için kare ekleyin.',
  sufficient: 'yeterli',
  insufficient: 'yetersiz',
  'avg shift {v} px': 'ort. kayma {v} px',
  'max shift {v} px': 'en çok {v} px',
  'Processing…': 'İşleniyor…',
  Process: 'İşle',
  Cancel: 'İptal',

  // ROI
  'Region of Interest': 'İlgi Bölgesi',
  'target + search area': 'hedef + arama alanı',
  '{used}/{total} frames usable': '{used}/{total} kare kullanılabilir',
  'Reset to full frame': 'Tüm kareye dön',
  'Largest fully-covered crop from inter-frame motion; falls back to the full frame':
    'Bütün karelerin kapladığı en büyük bölge; hesaplanamazsa tüm kare',
  'No preview': 'Önizleme yok',
  'Add RAW frames to select a region.': 'Bölge seçmek için RAW kare ekleyin.',
  'No frame dimensions': 'Kare boyutu yok',
  'The selected frame reports no size.': 'Seçili kare boyut bildirmiyor.',
  Target: 'Hedef',
  Pan: 'Gezin',
  'Drag to draw a new target; drag the handles to adjust ROI / search.':
    'Yeni hedef için sürükleyin; tutamaçlarla hedefi ve arama alanını ayarlayın.',
  'Drag to pan; Ctrl+wheel to zoom.': 'Gezinmek için sürükleyin; yakınlaştırmak için Ctrl+tekerlek.',
  'Zoom out': 'Uzaklaştır',
  'Zoom in': 'Yakınlaştır',
  'Fit to view': 'Pencereye sığdır',
  Fit: 'Sığdır',
  'reference frame preview': 'referans kare önizlemesi',
  'No usable motion data — using the full {size} frame.':
    'Kullanılabilir hareket verisi yok; {size} karenin tamamı kullanılıyor.',
  'Best crop {pos} · {size} px (max shift ±{shift}px, +{margin}px search margin).':
    'En iyi bölge {pos} · {size} px (en çok kayma ±{shift}px, +{margin}px arama payı).',
  'Target ROI': 'Hedef bölge',
  'Search Area': 'Arama alanı',
  Clear: 'Temizle',
  'Clear {name}': '{name}: temizle',
  'Unspecified — the full frame is used.': 'Belirtilmedi; karenin tamamı kullanılır.',

  // Viewer
  'Zoom and pan controls': 'Yakınlaştırma ve gezinme',
  'Actual pixels (1:1)': 'Gerçek pikseller (1:1)',
  'Reset view': 'Görünümü sıfırla',
  'No image': 'Görüntü yok',

  // Result
  Result: 'Sonuç',
  'No result yet': 'Henüz sonuç yok',
  'Process a burst to see the super-resolved image.': 'Yükseltilmiş görüntü için bir seri işleyin.',
  'Export Master (Linear)': 'Ana Dosyayı Aktar (Doğrusal)',
  'Export Baked': 'Göründüğü Gibi Aktar',
  'Low coverage: only **{used}** of **{total}** frames were usable. Super-resolution gain may be reduced.':
    'Düşük kapsama: **{total}** kareden yalnız **{used}** tanesi kullanılabildi. Çözünürlük kazancı azalabilir.',
  'The target ROI extended past the frame bounds and was clipped.':
    'Hedef bölge karenin dışına taşıyordu, kırpıldı.',
  '**Memory heads-up (not fatal):** {warning} The result was produced — reduce the SR ratio or the ROI next time if the machine felt short on memory.':
    '**Bellek uyarısı (sonucu bozmaz):** {warning} Sonuç üretildi; bilgisayar zorlandıysa bir dahaki sefere oranı veya bölgeyi küçültün.',
  'The MAP solver could not run ({why}), so this result uses the simpler drizzle method.':
    'MAP çözücü çalışamadı ({why}); bu sonuç daha basit olan drizzle yöntemiyle üretildi.',
  'not enough GPU memory': 'GPU belleği yetmedi',
  'GPU error': 'GPU hatası',
  'Close other programs that use the GPU or choose a smaller ROI, then process again.':
    'GPU kullanan diğer programları kapatın veya daha küçük bir bölge seçip yeniden işleyin.',
  Comparison: 'Karşılaştırma',
  'each pane zooms independently': 'her görüntü ayrı yakınlaştırılır',
  'Before (reference)': 'Önce (referans)',
  'After (super-resolved)': 'Sonra (yükseltilmiş)',
  'One frame, {ratio}× upsampled for viewing — no sharpening or detail added; crisp grain here is sensor noise.':
    'Tek kare, göstermek için {ratio}× büyütüldü; keskinleştirme veya eklenmiş ayrıntı yok. Buradaki keskin tanecikler sensör gürültüsüdür.',
  '{used}/{total} frames fused at {ratio}× — noise averaged out; extra resolution comes only from real sub-pixel shifts.':
    '{used}/{total} kare {ratio}× oranında birleştirildi; gürültü ortalamayla azaldı. Ek çözünürlük yalnız gerçek piksel altı kaymalardan gelir.',
  'Before — reference frame': 'Önce: referans kare',
  'After — super-resolved result': 'Sonra: yükseltilmiş sonuç',
  '**Detail vs Single** is the high-frequency energy above one frame’s Nyquist versus that same frame bicubically upscaled — real added resolution, not sharpening. On a normal handheld burst the stricter held-out test (predict an unused frame vs a denoised stack of the rest) reads ≈ 0 dB, so no held-out gain is claimed here.':
    '**Tek kareye göre ayrıntı**, tek karenin Nyquist sınırının üstündeki yüksek frekans enerjisini, aynı karenin bikübik büyütülmüş haliyle karşılaştırır. Daha sıkı olan ayrılmış kare testi (kullanılmayan bir kareyi tahmin etme) normal bir elde çekim serisinde ≈ 0 dB verir; bu yüzden burada öyle bir kazanç iddia edilmez.',
  'Fusion engine': 'Birleştirme motoru',
  'Refinement (IBP)': 'İyileştirme (IBP)',
  'Drizzle deposit': 'Drizzle ayarı',
  Advanced: 'Gelişmiş',
  'Detail vs denoised stack (acutance)': 'Gürültüsü alınmış yığına göre ayrıntı',
  'Sharpness vs denoised stack': 'Gürültüsü alınmış yığına göre keskinlik',
  'Frame noise (fusion weight)': 'Kare gürültüsü (birleştirme ağırlığı)',
  'Weight spread': 'Ağırlık dağılımı',
  'Detail vs single unavailable: this backend did not report it.':
    'Tek kareye göre ayrıntı yok: motor bu değeri bildirmedi.',
  'Held-out prediction gain is not computed in-app (it needs a full leave-one-out reconstruction). Measured on the real handheld burst it is ≈ 0 dB, and the older +3.6 dB figure was a border artefact of the whole-frame metric — see docs/IBP_AND_HELDOUT.md §7.':
    'Ayrılmış kare kazancı uygulamada hesaplanmaz (her kare için baştan işlem gerekir). Gerçek elde çekim serisinde ≈ 0 dB ölçüldü; eski +3,6 dB değeri kenar kaynaklı bir ölçüm hatasıydı. Bkz. docs/IBP_AND_HELDOUT.md §7.',
  'View Transform': 'Görünüm Ayarı',
  'Live · non-destructive': 'Anlık · özgün veriyi değiştirmez',
  Gamma: 'Gama',
  Brightness: 'Parlaklık',
  Contrast: 'Kontrast',
  'Quality map': 'Kalite haritası',
  'per-pixel alignment quality': 'piksel başına hizalama kalitesi',
  'Per-pixel alignment-quality heatmap': 'Piksel başına hizalama kalitesi haritası',
  'No alignment-quality map was reported for this result.': 'Bu sonuç için kalite haritası bildirilmedi.',
  'MAP solver (CPU)': 'MAP çözücü (CPU)',
  'MAP solver (CUDA GPU)': 'MAP çözücü (CUDA GPU)',
  'CPU (OpenCL declined)': 'CPU (OpenCL kullanılmadı)',
  'CPU (OpenCL unavailable)': 'CPU (OpenCL yok)',
  ON: 'AÇIK',
  OFF: 'KAPALI',
  '{n} sweeps': '{n} tur',
  '{n} sweep': '{n} tur',
  'off (0 sweeps)': 'kapalı (0 tur)',
  '{n} sub-samples/axis': 'eksen başına {n} alt örnek',
  '{n} kept frame · σ {range} (linear)': '{n} kare · σ {range} (doğrusal)',
  '{n} kept frames · σ {range} (linear)': '{n} kare · σ {range} (doğrusal)',
  '{v}× (1.00 = uniform weighting)': '{v}× (1.00 = eşit ağırlık)',

  // Alignment
  Alignment: 'Hizalama',
  level_ok: 'İYİ',
  level_warn: 'ORTA',
  level_bad: 'KÖTÜ',
  'alignment score': 'hizalama puanı',
  'mean ZNCC': 'ortalama ZNCC',
  'min ZNCC': 'en düşük ZNCC',
  'Per-frame': 'Kare kare',
  '{used}/{total} kept': '{used}/{total} kullanıldı',
  'No per-frame alignment data was reported.': 'Kare bazında hizalama verisi bildirilmedi.',
  'Frame {id}': 'Kare {id}',
  'alignment residual': 'hizalama hatası',
  'shift (x, y)': 'kayma (x, y)',

  // Metrics
  'Detail vs Single': 'Tek kareye göre ayrıntı',
  'Sharpness vs Single': 'Tek kareye göre keskinlik',
  'Mean Shift': 'Ortalama kayma',
  'Max Shift': 'En çok kayma',
  Registration: 'Hizalama yöntemi',
  homography: 'homografi',
  'SR Ratio': 'Büyütme',
  'HR Size': 'Çıktı boyutu',
  Channels: 'Kanal',
  ROI: 'Bölge',

  // Backend messages without variable parts
  'File not found': 'Dosya bulunamadı',
  'Not a RAW file': 'RAW dosyası değil',
  'Not a RAW file — this pipeline requires RAW sensor data.':
    'RAW dosyası değil; bu yöntem RAW sensör verisi ister.',
  'No decodable frames.': 'Açılabilen kare yok.',
  'No frames.': 'Kare yok.',
  'No paths provided': 'Dosya verilmedi',
  'All frames were excluded': 'Bütün kareler dışarıda bırakıldı',
  'A process job is already running': 'Zaten süren bir işlem var',
  'Unknown job': 'Bilinmeyen işlem',
  'Failed to fetch': 'Motora bağlanılamadı',
  'The full-resolution result for this job was evicted from memory (only the most recent processed result is exportable). Re-run processing to export.':
    'Bu işlemin tam çözünürlüklü sonucu bellekten silinmiş (yalnız en son sonuç aktarılabilir). Aktarmak için yeniden işleyin.',
  'forced on': 'elle açıldı',
  'forced off': 'elle kapatıldı',
  'forced on by request': 'elle açıldı',
  'forced off by request': 'elle kapatıldı',
  'forced by request': 'elle seçildi',
  'not applicable (gather deposit)': 'bu yöntemde uygulanmaz',
  'handled by local_align': 'yerel hizalama tarafından yapıldı',
  unavailable: 'bilgi yok',
  'calibration: CPU faster': 'ölçüm: CPU daha hızlı'
}

/** Backend messages with variable parts; every pattern is applied in order. */
export const MESSAGE_PATTERNS: Array<[RegExp, string]> = [
  [/^Loading frame (\d+)\/(\d+)…$/, 'Kare yükleniyor: $1/$2…'],
  [/^Queued \((\d+) frame\(s\) excluded\)$/, 'Sırada ($1 kare dışarıda)'],
  [/^File not found: /, 'Dosya bulunamadı: '],
  [/^Not a RAW file: /, 'RAW dosyası değil: '],
  [/^Could not decode RAW: /, 'RAW açılamadı: '],
  [/^Could not write output: /, 'Dosya yazılamadı: '],
  [/^Too many frames \((\d+) > (\d+)\)$/, 'Çok fazla kare ($1 > $2)'],

  // Motion analysis
  [/^Average inter-frame shift: ([\d.]+)px — /, 'Kareler arası ortalama kayma: $1px — '],
  [/too small for subpixel SR \(need ≥([\d.]+)px\)/, 'piksel altı yükseltme için çok az (en az $1px gerekir)'],
  [/too large, frames may be misaligned/, 'çok fazla, kareler yanlış hizalanabilir'],
  [/suitable for subpixel SR/, 'piksel altı yükseltme için uygun'],

  // Alignment verdict
  [/^Excellent alignment/, 'Çok iyi hizalama'],
  [/^Fair alignment/, 'Orta hizalama'],
  [/^Poor alignment/, 'Zayıf hizalama'],
  [/\(mean ZNCC ([\d.]+), ([\d.]+) px residual\)/, '(ortalama ZNCC $1, hata $2 px)'],

  // Ghost suppression
  [/^static burst — plain fusion/, 'sabit sahne — düz birleştirme'],
  [/\(only (\d+)% of the frame is covered by every frame\)/, '(karenin yalnız %$1’i bütün karelerde var)'],
  [/\((\d+)-frame burst: limited ghost evidence\)/, '($1 karelik seri: hareket kanıtı sınırlı)'],
  [/^moving subject detected/, 'hareketli konu bulundu'],
  [/\(dispersion tail ([\d.]+)x, compact ([\d.]+)\)/, '(saçılma $1x, toplanma $2)'],
  [/\(population share ([\d.]+) of frame, blob ([\d./]+)\)/, '(karedeki payı $1, küme $2)'],
  [
    /\(inter-frame spread ([\d.]+) of scene contrast, coherent ([\d.]+)\)/,
    '(kareler arası fark, sahne kontrastının $1 katı; tutarlılık $2)'
  ],
  [
    /\(registration residual median ([\d.]+) px, (\d+)% of frames above ([\d.]+) px: no single global warp explains the frames\)/,
    '(hizalama hatası ortancası $1 px, karelerin %$2’i $3 px üstünde: tek bir dönüşüm kareleri açıklamıyor)'
  ],
  [
    /\(2-frame pair disagreement ([\d.]+) of scene contrast over (\d+)% of the frame: with no median to vote on, the flagged region keeps only the reference frame\)/,
    '(iki kare arasındaki fark, karenin %$2’inde sahne kontrastının $1 katı; bu bölgede yalnız referans kare kullanıldı)'
  ],
  [
    / — 2-frame burst: no median to vote on, so the flagged region keeps only the reference frame/,
    ' — iki karelik seri: işaretli bölgede yalnız referans kare kullanıldı'
  ],

  // IBP summary
  [/^(\d+) sweeps? x lambda ([\d.]+)/, '$1 tur x lambda $2'],
  [/, adjoint/, ', eşlenik'],
  [/, plain splat/, ', düz dağıtım'],
  [/, forward sigma ([\d.]+) HR px/, ', ileri sigma $1 HR px'],

  // Fusion fallback
  [/^auto: map failed \(/, 'otomatik: MAP başarısız ('],
  [/, fell back$/, ', drizzle kullanıldı'],

  // Engine gate
  [/^GPU scatter faster on /, 'GPU daha hızlı: '],
  [/^GPU accelerated on /, 'GPU hızlandırma: '],
  [/^calibration failed /, 'hız ölçümü başarısız '],
  [/^pyopencl not importable in /, 'pyopencl yüklenemiyor: '],
  [/^no OpenCL GPU device \(platforms: none\)$/, 'OpenCL GPU aygıtı yok'],
  [/^no OpenCL GPU device \(platforms: /, 'OpenCL GPU aygıtı yok (platformlar: '],

  // Memory guard
  [/^Not enough memory for this request: /, 'Bu istek için bellek yetmiyor: '],
  [
    /HR output (\d+x\d+) = ([\d,]+) px at ratio ([\d.]+) \(ROI (\d+x\d+), (\d+) frames\); estimated peak ([\d.]+) GiB, budget ([\d.]+) GiB/,
    '$3× oranında çıktı $1 = $2 px (bölge $4, $5 kare); tahmini en yüksek kullanım $6 GiB, sınır $7 GiB'
  ],
  [
    /\. Reduce the SR ratio or the ROI and try again, or raise the memory budget \(memory_budget_bytes\)\.$/,
    '. Oranı veya bölgeyi küçültüp yeniden deneyin.'
  ],
  [/ — close to the memory limit\.$/, ' — bellek sınırına yakın.']
]
