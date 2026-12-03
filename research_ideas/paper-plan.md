# Makale planı: ICML 2027

3 Aralık 2026'da yazıldı. Bu bir öneridir; sondaki kararlar açık. Sonuçların tamamı
[`../docs/RESULTS.md`](../docs/RESULTS.md) içinde, ilgili çalışmalar
[`../docs/LITERATURE_REVIEW.md`](../docs/LITERATURE_REVIEW.md) içinde.

**Öneri:** Makale "few-step adaptörler kılık değiştirmiş bias'tır" tezi üzerine kurulsun ve
ICML 2027 main track'i (abstract 14 Ocak, makale 22 Ocak 2027) denensin; 24 Aralık'ta
genellik deneylerine bakılıp devam ya da workshop kararı verilsin. İddia şu: farklı
distillation yöntemleri aynı değişikliği yapıyor, bu değişiklik layer başına prompt'tan
bağımsız bir sabit, ve yalnızca sabiti bırakmak kaliteyi koruyup çeşitliliği artırıyor.

## 3 Aralık'ta çıkan üç yeni şey

**1. Eşzamanlı bir makale var.** arXiv 2611.26627 (19 Kasım 2026), aynı tür iddiayı RL
post-training için yapıyor: prompt'tan bağımsız sabit vektörler RL kazancının %90–96'sını
veriyor. Otomatik bir okuyucuyla okundu; tam metni henüz okunmadı. Okunan kadarıyla step
distillation'dan hiç söz etmiyor, vektörleri eğiterek buluyor (model başına 17 H100 saate
kadar), LoRA ağırlıklarını incelemiyor ve neden yettiğini açıklamıyor. Bu projedeki sabit
eğitimsiz (adaptörden doğrudan okunuyor), beş yöntem karşılaştırılıyor ve bir açıklama
veriliyor. Repo public ve aramalarda çıkıyor; bu yüzden arXiv'e erken koymak önemli.

**2. Sabitler çeşitliliği artırıyor.** Pod'dan gelen CLIP embedding'lerinden hesaplandı
(5.000 caption, 3 seed; precision/recall seed 0, k=5):

| Yöntem | Recall: tam adaptör | Recall: iki sabit | Precision: tam | Precision: iki sabit |
|---|---:|---:|---:|---:|
| LCM | 0,19 | 0,27 | 0,66 | 0,66 |
| TCD | 0,25 | 0,32 | 0,71 | 0,70 |
| PCM | 0,22 | 0,32 | 0,72 | 0,66 |
| Hyper-SD | 0,13 | 0,22 | 0,63 | 0,59 |
| Flash | 0,23 | 0,24 | 0,67 | 0,60 |
| Base, 25 adım, guided | 0,28 | | 0,72 | |

Bu, sabitle FID'in neden düştüğü sorusunun muhtemel cevabı. PCM, Hyper-SD ve Flash'ta
precision biraz düşüyor.

**3. Mekanizma testi (16 prompt, laptop).** Loss gradyanlarının giriş yönü, base model'in o
layer'daki ortalama aktivasyonuna çok yakın. Up-block convolution'larda cosine: gradyanlar
0,80–0,90, LCM 0,70, TCD 0,50, PCM 0,36, Hyper-SD 0,37, random 0,01. Yani ilk gradyan
"ortalama hata × ortalama aktivasyon" terimi; LoRA'nın bias'ı olmadığı için bias'ı bu yön
üzerinden yazıyor. Bu, rank 1'i, sabit davranışı ve giriş tarafının ortaklığını tek
açıklamaya bağlıyor. Sınırı: eğitilmiş adaptörler bu yönden kısmen uzaklaşmış, ve denenen
daha güçlü bir hipotez tutmadı.

2 ve 3 ön sonuç; `docs/RESULTS.md`'de değiller. Script ve çıktılar
`runs/checks_2026-12-03/` altında (git-ignored).

## Literatürde eksik olan

Aramalarda bulunamadı; bu kanıt değil, birkaç hedefli arama.

| Boşluk | Bu projede olan |
|---|---|
| Distillation yöntemlerini ağırlık uzayında karşılaştıran yok | SD 1.5'te 5, SDXL'de 8, SD3 ve FLUX'ta 3'er yöntem; random ve style kontrolleri |
| "Sabit kayma" yalnızca RL için ve eğitilerek gösterildi | Distillation için, 5.000 caption × 3 seed: dört yöntemde kazancın %96–105'i |
| Neden yettiği açıklanmadı | Dört loss'un ilk gradyanı aynı yönde (0,50–0,72); ortalama aktivasyon testi |
| Bir yöntemin adaptörü diğerlerinden kurulabilir mi | Leave-one-out: üç yöntemde %93–105, ikisinde %71–78 |
| Distillation'da çeşitlilik kaybı adaptörün neresinde | Prompt'a bağlı kısım atılınca recall artıyor (ön sonuç) |

## Bütün yönler

| Yön | Eldeki | Eksik | Risk |
|---|---|---|---|
| **A. Analiz + mekanizma (öneri)** | Bölüm 1–18 ve 3 Aralık'taki iki kontrol | Genellik deneyleri | RL makalesine göre konumlandırma |
| B. Eğitimsiz yöntem: adaptörü sabitlerine indirgemek, adaptör ile sabit arasında bir çeşitlilik ayarı | Recall ve FID ön sonucu | Ayar taraması, DINOv2 ile tekrar | Etki küçük kalabilir |
| C. Sıfırdan bias-only distillation | Serbest vektör 21,10 (LCM-LoRA 21,21) | Gerçek LCM veya DMD loss'u ile eğitim | MTEO'ya benzerlik; pariteye ulaşamamak |
| D. Genel soru: hangi fine-tune'lar bias'tır (acceleration, RL, style, karakter) | Style adaptörlerinde kısmi işaret | Çok sayıda adaptör, RL checkpoint'leri | 7 haftaya sığmaz |
| E. Bias'ı açıkça veren bir LoRA türü | Yalnızca fikir | Eğitim deneyleri | Spekülatif |
| F. Position paper: "few-step makaleleri bias-only baseline raporlamalı" | Aynı veriler | Yazım | Tek gönderim hakkını harcar |

Öneri: A makale olsun, B onun pratik sonucu olarak içine girsin, C pariteye ulaşırsa bir
bölüm olsun. D ve E sonraki makale.

## Main track için eksik deneyler

GPU saatleri tahmin; son koşu 82 GPU saat için 73 dolar tuttu.

| Deney | Neden | GPU saat |
|---|---|---:|
| SDXL, 8 yöntem, 5.000 caption | "Yalnızca SD 1.5" itirazı | ~45 |
| FLUX.1-dev 4 adımda, SD3 Medium 1.000 caption | Testin yer bulduğu güncel bir model | ~20 |
| GenEval veya T2I-CompBench, HPSv2, ImageReward | Sabit zor prompt'larda uyumu bozuyor mu | ~10 |
| Guidance ayrıştırması | "Bu yalnızca CFG distillation" itirazı | ~10 |
| Çeşitlilik: DINOv2, 8 seed, ayar taraması | 3 Aralık'taki ön sonucu sağlamlaştırmak | ~10 |
| Tam fine-tune edilmiş modellerin bias kısmı | İddianın kapsamı | laptop |
| Opsiyonel: LCM loss'u ile bias-only eğitim | C yönü | 40–80 |

Toplam 100–180 GPU saat, yaklaşık 90–160 dolar. Makalede eşik yerine güven aralıklı etki
büyüklüğü raporlanması önerilir; onaylanmamış eşik sorunu böylece kalkar.

## ICML 2027: bu gönderimi etkileyen kurallar

Resmi sayfalardan 3 Aralık 2026'da okundu.

- **Tarihler:** abstract 14 Ocak, makale 22 Ocak 2027; uzatma yok. Kararlar 3 Mayıs,
  konferans 31 Temmuz–6 Ağustos, Rio; workshop'lar 5–6 Ağustos, çağrıları henüz yok.
- **Tek gönderim:** listelenen venue'lerde makalesi olmayan yazarlar en fazla bir makale
  gönderebilir. Danışman uygunsa reciprocal reviewer olarak atanmalı (24 Şubat–16 Mart).
- **AI Disclosure Statement zorunlu:** fikir, deney tasarımı, kod, analiz ve metinde
  yapay zekâ kullanımı ve çıktıların nasıl doğrulandığı yazılmalı. Sorumluluk yazarda;
  ana sayıların yazar tarafından yeniden üretilmesi ve temel makalelerin okunması gerekir.
- **Biçim:** 8 sayfa; arXiv preprint serbest; gönderimde anonim bir kod linki kullanılmalı.

Main track yetişmezse yedek: ICML workshop'u ve NeurIPS 2027 (tarihleri doğrulanmadı).

## En olası hakem itirazları

- **"LoRA teorisi rank 1'i zaten öngörüyor."** Cevap: function testleri, yöntemler arası
  uyum ve style kontrolü.
- **"Tam fine-tune'da tutmuyor."** Doğru; iddia LoRA adaptörleri ve 2–8 adım için. Flash
  istisnası ile PCM ve Hyper-SD'deki kısmi aktarım açıkça yazılmalı.
- **"FLUX sonucu kararsız."** Yukarıdaki ikinci deney bunun için.

## Açık kararlar

1. Main track mi, yoksa workshop ve NeurIPS mi?
2. Pod bütçesi uygun mu, ve eski volume duruyor mu? 5.000 caption'lık görüntüler yalnızca
   orada; yoksa yeniden üretmek ~15–20 GPU saat.
3. 3 Aralık'taki iki ön analiz düzgün script'lerle bölüm 19 ve 20 olarak eklenip
   dokümanlar güncellenecek mi?

## Kaynaklar

- [RL Post-Training in Diffusion Transformers Is Activation Steering (arXiv 2611.26627)](https://arxiv.org/abs/2611.26627)
- [ICML 2027 Dates](https://icml.cc/Conferences/2027/Dates)
- [ICML 2027 Call for Papers](https://icml.cc/Conferences/2027/CallForPapers)
- [ICML 2027 Reciprocal Reviewing and Submission Quotas](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas)
- [ICML 2027 Use of Generative AI by Authors](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)
- [New Peer Review Policies for ICML 2027](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/)
- [ReSeed: A First-Step Bias Restores Lost Diversity in Diffusion Model Distillation (arXiv 2610.37110)](https://arxiv.org/abs/2610.37110)
- [MTEO: Three Creates All (arXiv 2603.22375)](https://arxiv.org/abs/2603.22375)
- [Decoupled DMD (arXiv 2511.22677)](https://arxiv.org/abs/2511.22677)
- [When do spectral gradient updates help in deep learning? (arXiv 2512.04299)](https://arxiv.org/abs/2512.04299)
