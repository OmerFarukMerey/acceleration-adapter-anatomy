# Makale planı: ICML 2027

3 Aralık 2026'da yazıldı. 4 Aralık'ta, en yakın çalışmalar için yapılan bir taramadan ve
taslak planın deneme hakemliğinden sonra yeniden düzenlendi. Bu bir öneridir; sondaki
kararlar açık. Sonuçların tamamı [`../docs/RESULTS.md`](../docs/RESULTS.md) içinde,
ilgili çalışmalar [`../docs/LITERATURE_REVIEW.md`](../docs/LITERATURE_REVIEW.md) içinde
(yeni bulunanlar bölüm 11'de).

**Öneri:** Tez korunsun ("few-step adaptörler kılık değiştirmiş bias'tır") ve ICML 2027
main track'i (abstract 14 Ocak, makale 22 Ocak 2027) denensin. Ama tezin yükü değişti:
"bir fine-tune aslında sabit bir kaymadır" biçimindeki iddia Kasım 2026'da iki makalede
başka alanlar için yapıldı. Makale bu yüzden onlarda olmayana dayanmalı: ayrı grupların
yöntemlerinin aynı yönde birleşmesi, sabitin adaptörden eğitimsiz okunması, gradyan
açıklaması; ve henüz yapılmamış üç test: gereklilik, guidance ayrımı, özgüllük. Çalışma
başlığı olarak "A bias per layer suffices: what few-step distillation LoRAs have in
common" önerilir; "are biases in disguise" fiili, önceden yazılmış kurallar tutarsa 24
Aralık'ta seçilir. Çeşitlilik iddiası özetten çıkarılsın.

## 4 Aralık'ta değişenler

1. **İddianın biçimi artık yeni değil.** arXiv 2611.26627 aynı biçimi RL post-training
   için, arXiv 2611.32991 LLM LoRA'ları için gösteriyor (aşağıdaki tablo). Few-step
   adaptörler için böyle bir çalışma, dokuz otomatik okuyucunun yaklaşık 250 aramasında
   bulunmadı; bu kanıt değil, arama.
2. **3 Aralık'taki RL makalesi tarifi eksikti.** O makalenin eğitimsiz bir baseline'ı
   var (kazancın %12–79'u), RL LoRA'sını rank 1'e kesiyor (%43 ve %63) ve bir attention
   özdeşliği veriyor. Bu projede eğitimsiz sabit %96–101, rank 1 %95–101 tutuyor. Bu
   karşıtlık makalenin en güçlü ayrıştırıcısı, ama şu an farklı model ve farklı
   prosedürlerden gelen sayıları karşılaştırıyor.
3. **Eldeki veri iki noktada farklı okunmalı** (aşağıda): kazanç guided base'e göre
   ölçülünce paylar değişiyor, ve recall artışı prompt'a bağlı kısmın atılmasından
   gelmiyor.
4. **Deneme hakemliği.** Plan, hakem rolü verilen beş otomatik okuyucuya okutuldu
   (few-step distillation, guidance şüphecisi, LoRA teorisi, activation steering, area
   chair); ardından bir meta-değerlendirme ve bir fizibilite kontrolü yapıldı. Beşi de
   makalenin bugünkü halini "weak reject", planlanan deneylerin hepsi ikna edici çıkarsa
   "accept" olarak puanladı; gerçekçi beklentileri, dürüst bir başlıkla "weak accept".
   Bunlar otomatik okuyucu tahminleri, ölçüm değil. İstekleri ve fizibilite kontrolünün
   düzeltmeleri aşağıdaki plana işlendi; ayrıntı "Beklenti" bölümünde.

## En yakın çalışmalar

arXiv numaraları 4 Aralık'ta arXiv listesinden, ilk iki satırın sayıları makale
metinlerinden kontrol edildi. Diğer satırlar otomatik okuyucudan; alıntılamadan önce
okunmalı.

| Çalışma | Gösterdiği | Bu proje için anlamı |
|---|---|---|
| arXiv 2611.26627 (19 Kasım 2026), RL post-training is activation steering | Block çıktılarına eklenen, prompt'tan bağımsız, **eğitilerek fit edilen** vektörler altı görüntü modelinde RL kazancının %90,0–96,3'ünü veriyor (model başına 17 H100 saate kadar). Eğitimsiz mean-difference vektörleri %12,2–79,0; RL LoRA'sı rank 1'e kesilince %43,1 ve %62,8. "No claim of necessity" diyor. Distillation yok, ağırlık karşılaştırması yok | ICML kuralına göre prior work (iki ay sınırını 3 günle aşıyor). Deneyle karşılaştırma zorunlu: aynı okuma, aynı checkpoint'ler |
| arXiv 2611.32991 (24 Kasım 2026, ICLR 2027 gönderimi), LLM LoRA'ları | LoRA çıktısının bütün girdilerde ortak kısmı tek başına kazancın %85'ini tutuyor; o kısım çıkarılınca hâlâ %61; layer başına tek sabit vektör rank-8 LoRA'ya eşit. Random bir LoRA'da bile ortak kısımla cosine 0,84 ve 0,66 | Concurrent. "Her LoRA zaten bias mı?" sorusunu zorunlu kılıyor; yeterlilik gerekliliği göstermiyor |
| ReSeed (2610.37110), ReDiverse (2611.18550), Gandikota ve Bau (2503.10637) | Distilled modellerde çeşitlilik kaybı ilk adımda; ilk adıma sabit bir bias ya da base model'in ilk adımı çeşitliliği geri getiriyor | Çeşitlilik gözlemi yeni değil; ölçü olarak aynı prompt'un seed'leri arasındaki DINO uzaklığı bekleniyor |
| Decoupled DMD (2511.22677, ICLR 2026), Guidance Matters (2602.22570, ICLR 2026) | DMD'nin few-step motoru "CFG augmentation" terimi; preference skorları guidance ile yükseliyor, karşılaştırma eşit guidance'ta yapılmalı | Beş SD 1.5 adaptörü, script ve makalelerinin söylediği kadarıyla, guided teacher'dan distill edilmiş (TCD'nin SD 1.5 adaptörü ve Hyper-SD için ayarlar tam belgelenmemiş) ve guidance'sız çalışıyor: "sabit, saklanmış guidance'tır" itirazı |
| S-Finish (2612.05142), PAS, LD3, S4S, DyWeight | SD 1.5'te guided DPM-Solver++ 4 adımda PickScore 20,46, 8 adımda 21,14 (8 ve 16 network evaluation) | Eşit evaluation sayısında solver baseline'ı zorunlu |
| MTEO (2603.22375), Glance (2512.02899) | Yalnızca time embedding eğiterek 3–4 adım; tek örnekten acceleration LoRA | Eğitilen bias'ın en yakın komşuları |
| LoRA-One (2502.01235), 2512.04299, MAC (2506.08464), 2605.06169 | LoRA ilk gradyanını izler (merkezlenmiş girdi varsayımıyla); ortalaması sıfır olmayan girdiler rank-1 bir sivri uç üretir | Mekanizmanın parçaları biliniyor; LoRA için birleştirilmiş ve test edilmiş hali bulunmadı |

## Eldeki verinin yeniden okunması

4 Aralık'ta kayıtlı skor ve embedding'lerden hesaplandı. `docs/RESULTS.md`'de değiller;
script ve çıktılar `runs/checks_2026-12-04/` altında (git-ignored).

**1. Kazanç neye göre ölçülüyor.** Bölüm 7'deki "tutulan kazanç" guidance'sız 4-step
base'e göre. Guidance 7,5 ile 4 DDIM adımı atan base (8 network evaluation) tek başına bu
ölçeğin %57–79'una ulaşıyor. Aynı veri iki referansa göre (A: guidance'sız base, B:
guided base; 5.000 caption, 3 seed):

| Yöntem | Tam adaptör − guided base | Tek sabit (A / B) | İki sabit (A / B) | Rank 1 (A / B) | Diğer dört yöntemden kurulan adaptör (A / B) |
|---|---:|---:|---:|---:|---:|
| LCM | 0,70 | %96 / %83 | %105 / %124 | %100 / %99 | %103 / %112 |
| TCD | 0,84 | %100 / %101 | %104 / %113 | %99 / %98 | %105 / %117 |
| PCM | 0,98 | %101 / %102 | %105 / %113 | %101 / %103 | %78 / %40 |
| Hyper-SD | 1,29 | %99 / %98 | %102 / %104 | %99 / %97 | %71 / %33 |
| Flash | 1,03 | %80 / %30 | %89 / %62 | %95 / %81 | %93 / %76 |

Son sütun 1.000 caption, tek seed. Dört yöntemde sabit sonucu ayakta kalıyor; Flash
"neredeyse" olmaktan çıkıyor, PCM ve Hyper-SD'ye aktarım zayıflıyor. Daha güçlü bir solver
(DPM-Solver++, UniPC) hiç koşulmadı.

**2. Çeşitlilik.** 3 Aralık'taki "prompt'a bağlı kısım atılınca recall artıyor" okuması
tutmuyor. Adım başına sabit de prompt'tan bağımsız, ama recall'u neredeyse tam adaptörle
aynı. Artış, bütün adımlarda tek sabit kullanılınca geliyor (CLIP feature uzayı, k = 5):

| Yöntem | Recall: tam | Adım başına sabit | Tek sabit | İki sabit | Density: tam / tek / iki sabit | Adaptörün 1. adımdaki gücü (ortalamaya oran) |
|---|---:|---:|---:|---:|---:|---:|
| LCM | 0,19 | 0,19 | 0,28 | 0,27 | 0,53 / 0,41 / 0,53 | 1,44 |
| TCD | 0,25 | 0,25 | 0,34 | 0,32 | 0,69 / 0,56 / 0,60 | 1,43 |
| PCM | 0,22 | 0,25 | 0,31 | 0,32 | 0,66 / 0,46 / 0,52 | 1,39 |
| Hyper-SD | 0,13 | 0,17 | 0,22 | 0,22 | 0,50 / 0,39 / 0,41 | 1,02 |
| Flash | 0,23 | 0,23 | 0,21 | 0,24 | 0,53 / 0,28 / 0,39 | 1,11 |

Tek sabit, LCM, TCD ve PCM'de ilk adımı yaklaşık %30 daha zayıf sürüyor; literatür de
çeşitlilik kaybını ilk adıma koyuyor. Density çoğu yöntemde düşüyor. Çeşitlilik bu yüzden
bir katkı olarak değil, "tek sabit aynı kalitede ama farklı bir sampler veriyor" notu
olarak raporlanmalı.

**3. Mekanizma ve özgüllük (3 Aralık'taki 16 prompt'luk kontrolün tamamı).** Gradyanların
giriş yönü ile ortalama aktivasyon arasındaki 0,80–0,90 cosine, 39 up-block convolution
için. 278 layer'ın tamamında (enerji ağırlıklı) gradyanlar 0,63–0,68, adaptörler
0,20–0,58 (PCM 0,20, Flash 0,22); cross-attention'da gradyan 0,23. Ayrıca style
LoRA'larının rank-1 katsayısı da büyük ölçüde sabit: 0,47–0,79 (acceleration 0,62–0,85,
random yön 0,18–0,22). Yani rank 1 ve sabite yakın katsayı LoRA'ya özgü olabilir;
acceleration'a özgü olan, yöntemlerin paylaştığı çıktı yönü ve sabitin function'da
yetmesi. Style LoRA'ları henüz function testinden geçmedi.

## Makalenin üç iddiası

Sekiz sayfa için üç iddia ve her birine tek belirleyici tablo önerilir. `RESULTS.md`'deki
25 bulgunun geri kalanı ek'e gider.

| İddia | Eldeki | Eksik (aşağıdaki deney numarası) |
|---|---|---|
| **1. Ayrı grupların few-step LoRA'ları kısmen aynı vektörü yazıyor** | Cosine 0,29–0,76 (SD 1.5), dört base model; leave-one-out adaptör (guided base'e göre yalnızca LCM ve TCD'de tam) | Anizotropiyi hesaba katan null (0.5), seed tavanı (1.10, 2.7). "Bağımsız yöntemler" yerine "ayrı gruplar, akraba recipe'ler": LCM-LoRA, TCD, PCM ve Hyper-SD aynı 278 modülü ve rank 64'ü kullanıyor. Sonuçlar bu soydan olan ve olmayan çiftler için ayrı raporlanmalı; soy dışı adaptörler 1.9, 2.2 ve 2.5'te |
| **2. Layer başına sabit, kalite kazancı için yeterli; kurallar tutarsa gerekli** | Yeterlilik: 5.000 caption × 3 seed, dört yöntem | Gereklilik (1.1); önceden sabitlenmiş marj ve iki referans (0.1); PickScore dışı skorlar ve GenEval (1.8, 2.1); adaptörün çıktı değişiminin ne kadarını ürettiği (0.7); 4 dışındaki adım sayıları (2.6) |
| **3. Bu yalnızca guidance değil; ve LoRA ailelerine göre ne kadarının sabit olduğu** | Kısmi: guidance yönüyle cosine 0,20–0,61 (ilk adım); style LoRA'ları yalnızca ağırlıkta | Eşit evaluation'da baseline (1.2), guidance'ı dışarıda bırakan adaptörler (0.3, 1.3), guidance × adım ayrımı (1.4), özgüllük paneli (1.5), RL LoRA'larıyla aynı okuma (2.2) |
| Mekanizma (bir önerme, bir şekil; "hipotez" olarak) | Dört loss'un ilk gradyanı; ortalama aktivasyon kontrolü | Tanımlar ve ortalama–kovaryans ayrımı (0.2), ilgisiz loss'ların gradyanı (1.7), aynı recipe ile eğitilen LoRA'lar (1.10, 2.7) |

## Beklenti

Beş hakem raporu, bir meta-değerlendirme ve bir fizibilite kontrolü; hepsi otomatik
okuyucu, yani tahmin, ölçüm değil.

- **Bugünkü haliyle:** beş hakemin beşi de weak reject. Ortak nedenler: paylar
  guidance'sız 4-step base'e göre, tek bir öğrenilmiş skor, yalnızca yeterlilik, guidance
  karışıklığı, SD 1.5 dışında az kanıt, 2611.26627 ile ölçülmüş bir karşılaştırma yok.
  Kabul olasılığı %5'in altında görülüyor.
- **En küçük set** (0.1, 0.5, 1.1, 1.2, 1.3, 1.5, 2.1; 1.4 ile birlikte önerilir) ikna
  edici çıkarsa: çoğunluk weak accept, kabul yaklaşık %10–15.
- **Aşağıdaki planın zorunluları ve sıradakilerin yarısı** biterse: yaklaşık %20–25, yani
  venue'nün taban oranı. En olası sonuç: kapsamı dürüstçe yazılmış, guidance oranı karışık
  çıkan, sınırda bir makale; sonucu yazım ve atanan hakemler belirler.
- **"Are biases" fiili** için gereken koşulların (gereklilik, çıktı değişiminin büyük
  kısmı, guidance "çoğunlukla" değil, diğer LoRA aileleri belirgin daha az) birlikte tutma
  olasılığı %10–15 görülüyor. Bu yüzden çalışma başlığı olarak "A bias per layer suffices:
  what few-step distillation LoRAs have in common" önerilir; daha güçlü fiil aşağıdaki
  yazılı kurallarla kazanılır.
- Bu tahminleri en çok oynatacak olan, ilk haftadaki üç laptop testi (0.9).

## Deney planı

Sıra iki şeye göre kuruldu: başlığı belirleyen cevaplar 24 Aralık'tan önce gelsin, ve
çerçeveyi değiştirebilecek ucuz testler para harcanmadan önce yapılsın. GPU saatleri
fizibilite kontrolünün son koşudaki ölçülmüş hızlardan hesabı. Öncelik: **Z** zorunlu,
**S** sıradaki (aşağıdaki sırayla yapılır, zamanın bittiği yerde durulur). "İkna eden
sonuç" sütunundaki eşikler hakem raporlarının önerileri; koşulardan önce onaylanıp
tarihlenmeleri gerekiyor.

### Faz 0: laptop, 5–12 Aralık (GPU yok)

| No | | Deney | Cevapladığı soru | İkna eden sonuç | Ne zaman |
|---|---|---|---|---|---|
| 0.1 | Z | **Analiz planı ve yeniden analiz.** Birincil ölçü: önceden adı konmuş indirgenmiş biçim ile tam adaptör arasındaki eşli PickScore farkı, non-inferiority marjıyla. Paylar ikincil. Kurallar aşağıda | "Tutulan kazanç" keyfi bir paydaya bölünmüş bir oran | Dört yöntem marj içinde | Sayılar 6 Aralık; imzalı plan 12 Aralık |
| 0.9 | Z | **Para harcanmadan üç erken test.** (a) Sabiti çıkarılmış adaptör, 200 caption, beş yöntem. (b) Base model, guided DPM-Solver++ ve UniPC, 4 ve 8 adım, guidance 3, 5, 7,5, 200 caption. (c) Bir style LoRA ve SPO LoRA'sı sabit olarak, 16–50 prompt, 25 guided adım | Başlıktaki fiil; bütün tabloların referansı; özgüllük | (a) kazancın en çok %25'i kalır. (b) 8 evaluation'lık en iyi kol adaptörlerin ≥ 0,4 puan altında. (c) style LoRA sabit olarak belirgin daha az tutar | 8, 9 ve 10 Aralık |
| 0.3 | Z | **Guidance ağırlıklarda.** PCM "normalcfg" ile "smallcfg" (4 ve 8 adım), Hyper-SD "CFG" ile düz 8-step: üst yön enerjisi, ikiziyle ve ortak yönle cosine, farkın spektrumu | Sabit, saklanmış guidance mı; 1.3 saatlerine değer mi | Guidance'ı dışarıda bırakan adaptörler de rank 1 ve aynı yönde (≥ 0,5) | 10 Aralık |
| 0.5 | Z | **Null modeller** (bir gün). İma edilen bias'ın (ağırlık değişimi × ortalama girdi) işaretli cosine'i; her layer'ın çıktı kovaryansından çekilen yönlerle bir null | 0,29–0,76 neye göre yüksek | On SD 1.5 çiftinin hepsi, enerjinin %90'ını taşıyan layer'larda null'un %99'luk diliminin üstünde | 9 Aralık |
| 0.8 | Z | **Guidance × adım pilotu.** 1.4'ün hücreleri 50–200 caption'da; önce cache adları ve etiketler düzeltilir | Düzenek değişikliklerinin testi; ayrımın ilk okuması | | 11 Aralık (iki gece, 5–6 saat) |
| 0.2 | Z / S | **Tanımlar** (yarım gün, 1.1'in kodundan önce): hangi ortalama, ima edilen bias, üç önerme. **Ölçüm** (S, pod çalışırken): iki loss'un ilk gradyanının (ortalama hata) × (ortalama girdi) ve kovaryans terimlerine ayrımı, 278 layer, 200 caption, her layer tipi | Mekanizma 16 prompt ve 39 layer'da bir korelasyon | Adaptörün etkisinin %80'ini taşıyan layer'larda ortalama terimi çoğunlukta | Tanımlar 12 Aralık |
| 0.4 | S | **Ağırlık haritası.** SPO LoRA'sı laptop'ta; DPO ve SD3.5 Medium (2.2'de kullanılacak few-step ve Flow-GRPO LoRA'ları, üç style LoRA) pod'un CPU'sunda | Ortak yön bir "beğeni" yönü mü; 2.2'ye değer mi | RL ve preference LoRA'ları acceleration yönüyle kontrol düzeyinde (≤ 0,10) | SPO şimdi; gerisi 16 Aralık |
| 0.7 | S | **Function düzeyinde sadakat.** Adaptörün kendi trajectory'sinde, adım adım, indirgenmiş biçimin adaptörün çıktı değişiminin ne kadarını ürettiği; 200 caption, üç yöntem | Aynı skor, aynı function demek değil (LPIPS 0,4–0,5). "Suffices"ten güçlü her fiil için gerekli | Adım başına sabit her adımda ≥ %70, random kontrol sıfıra yakın | Pod koşusu 1 sırasında, bir gece |

### Pod koşusu 1: 13–19 Aralık (yaklaşık 60–85 GPU saat hesaplama)

| No | | Deney ve en küçük hali | Cevapladığı soru | İkna eden sonuç; tutmazsa | GPU saat |
|---|---|---|---|---|---:|
| 1.8 | Z | **Skorlar üretim sırasında, ve GenEval pilotu.** İlk iki gün ayrı bir ortam (HPSv2.1, ImageReward, GenEval dedektörü; 1,5 gün bütçe). Koşu 1'in her kolu üretilirken skorlanır; feature'lar ve ana kolların görüntüleri saklanır. GenEval 553 prompt × 2 seed, beş kol | Başlıktaki fiil yalnızca PickScore'a bakılarak seçilmesin; sabitin en olası kırılma yeri kompozisyon | GenEval'da tam adaptörden en çok 0,03 düşük | 3–5 |
| 1.1 | Z | **Gereklilik ve kontroller**, iki kademe. İlk akşam altı kol: sabiti çıkarılmış adaptör (rank 64 ve rank 1; layer ve adım başına, cross-attention'da token tipine göre; ortalamalar o kolun kendi trajectory'sinde, kalan ortalama sıfıra yaklaşana kadar yinelenerek), yalnızca ortalama girdiye uygulanan adaptör, norm'u eşit random, layer'ları karıştırılmış ve işareti çevrilmiş sabitler. Sonra: tam adaptörün 0,7–1,3 ölçekleri, sabitin güç taraması, farklı prompt setlerinden okuma, diğer dört yöntemden kurulan sabit, yalnızca time embedding'in eklendiği 22 yerdeki sabitler (MTEO karşılaştırması), acceleration norm'una ölçeklenmiş bir style LoRA sabiti. 1.000 caption, tek seed, beş yöntem | Yalnızca yeterlilik gösterildi; iki yakın makale de gereklilik iddia etmiyor. İki sabitin tam adaptörü geçmesi yalnızca başka bir güç mü | Sabiti çıkarılmış adaptör kazancın en çok %25'ini tutar (üst sınır %35), kontroller %10'un altında. %25–50: "ana yol". %50 üstü: başlık "suffices" kalır | 8–15 |
| 1.2 | Z | **Eşit network evaluation'da baseline'lar.** DDIM, DPM-Solver++(2M) ve UniPC, guidance 3, 5, 7,5, 2 ve 4 adım; 8 adımda guidance 5; 1.000 caption. En iyi 8 ve 16 evaluation'lık kollar 5.000 caption'da. Base 25 adımda guidance 1, 2, 3, 5, 10 (1.000 caption). Her adaptör kolunun effective guidance scale'i. Solver ayarları, 25-step referansa ve yayımlanmış 20,46 ile 21,14'e karşı doğrulanmadan payda olarak kullanılmaz. Her tabloda evaluation sayısı sütunu | Referans kol kimsenin kullanmadığı guidance'sız 4-step | En iyi 8 evaluation'lık kol adaptörlerin ≥ 0,4 puan altında (dört yöntem), sabitler farkın ≥ %90'ını tutuyor. Guided bir solver 0,2 puan içine gelirse makale "bias unconditional pass'in yerini tutuyor" makalesi olur | 10–12 |
| 1.3 | Z | **Guidance'ı dışarıda bırakan adaptörler.** Sıra: SD3 Medium'da Hyper-SD (4 adım, guidance 3,0, T5 açık), Hyper-SD15 8-step CFG (guidance 5), PCM normalcfg 4-step (guidance 3). Önce 200 caption'lık yer kontrolü: adaptör aynı solver, adım ve scale'deki base'e göre ≥ 0,5 puan kazanmıyorsa o ayar sayılmaz (PCM'in kendi kartı 4-step normalcfg'nin iyi çalışmadığını yazıyor). Sonra tam, rank 1, tek ve iki sabit; iki pass'e ortak sabit birincil, pass başına sabit ikincil; 1.000 caption, geçenlerde 2.000 | Adım atlama kısmı da bir sabit mi | Sabitler ≥ %90 (alt sınır %80), PickScore ve HPSv2.1'de. < %70: başlık "distilled guidance is a bias". Hiçbir ayarda yer yoksa iddiayı 1.4 tek başına taşır | 8–11 |
| 1.4 | Z | **Guidance × adım ayrımı, eğitilen sabitlerle.** Bölüm 8'in düzeneğinde serbest vektör ve ortak yön üzerinde strength'ler: (ii) guidance'sız teacher → 4-step; (iii) guided teacher → aynı 20 adımda guidance'sız student; (iv) guided teacher → guided 4-step student. Tek eğitim seed'i; random yön kontrolü yalnızca (ii)'de. Çapraz takma: (iii) 4 adımda, (ii)+(iii) birlikte. Eğitim caption'ları 10.000'den sonraki öğelerden | Public sabitin ne kadarı guidance, ne kadarı adım atlama; özete girecek sayı | (ii) ve (iv) aynı guidance'taki base'e göre ≥ 0,6 puan kazanır; yalnızca-guidance sabiti 4 adımda adaptör kazancının < %40'ını verir. ≥ %70 verirse makale guidance makalesi olur | 11–14 |
| 1.5 | Z | **Özgüllük paneli.** İki public style, bir-iki subject, SPO LoRA'sı, ve LCM-LoRA'nın rank'i ile 278 layer'ında eğitilen bir style LoRA. Kendi ayarlarında (25 guided adım): tam, rank 1, sabit (acceleration ile aynı okuma basamakları), sabiti çıkarılmış. Her aile için aynı ölçü: görüntü kümesinin tam LoRA'nınkine DINOv2 uzaklığı, base'e ve seed tabanına göre. 200 prompt | "Her LoRA bir bias" (2611.32991). Fark aile farkı mı, layer kapsamı farkı mı | Acceleration en üstte, aralıklar ayrık; subject en altta. Temiz ayrışma olasılığı %40–50 görülüyor, bu yüzden tablo her sonuçta yayımlanabilir olmalı | 6–9 |
| 1.6 | S | **Sabitler 25 guided adımın üstünde.** LCM ve Hyper-SD: tek sabit, iki sabit, tam adaptör; 25 adım, guidance 7,5 ve 1; 500 caption | Sabit few-step'e mi ait, yoksa genel bir preference ya da guidance vektörü mü | 25 guided adımın üstüne < 0,3 puan ekler | 2–3 |
| 1.9 | S | **SD3 Medium, T5 açık, üç adaptör.** 1.3'teki Hyper-SD'nin yanına PCM ve Flash: adaptörsüz, tam, rank 1, tek ve iki sabit; 1.000 caption | Gerçek örnek boyutunda bir flow transformer; recipe'leri LCM-LoRA script'inden gelmeyen üç grup | Kazanç ≥ 1,5 puan, sabit ≥ %85 (alt sınır %75) | 6–7 |
| 1.10 | S | **Aynı recipe ile bir rank-64 LoRA**, bölüm 8'in düzeneğinde (aynı loss, teacher, caption, bütçe); 1.4'ün hemen ardından | Eğitilen sabitler (21,0–21,1) her public adaptörün altında: fark recipe'den mi, bias'tan mı | LoRA serbest vektörün 0,1–0,2 puan içinde | 1–2 |
| 1.7 | S | **SD3.5 Medium pilotu ve ilgisiz loss'ların gradyanı.** Stok pipeline'da yüklenen iki 4-step LoRA ve bir Flow-GRPO PickScore LoRA'sı, 200 prompt; 0.4'ün ağırlık haritası pod CPU'sunda. Ayrıca base ağırlıklarında üç kontrol loss'unun gradyanı (COCO'da düz denoising, bir style loss'u, guidance'sız teacher) ve split-half güvenilirliği düşük üç loss'un tekrarı, 1.600–2.000 caption (laptop bu sayıya yetmiyor) | 2.2 yapılabilir mi; RL LoRA'sına karşı ilk aynı-okuma sonucu; dört loss'un uyumu ağın geometrisi mi | İlgisiz loss'lar ≤ 0,15 | 5–8 |

### 24 Aralık: devam ya da workshop

Önceden yazılmış ölçütlerle. "Çoğunlukla guidance", "özgül değil" ve "guided solver
yetişiyor" sonuçlarından ikisi birlikte çıkarsa main track'e gönderilmez; workshop ve
sonraki bir venue.

### Pod koşusu 2: 26–30 Aralık (yaklaşık 55–65 GPU saat hesaplama; 2.3 koşarsa 10–20 daha)

| No | | Deney ve en küçük hali | Cevapladığı soru | İkna eden sonuç; tutmazsa | GPU saat |
|---|---|---|---|---|---:|
| 2.1 | Z | **Yeni caption'larda değerlendirme.** COCO öğeleri 5.000–9.999, tek seed: beş yöntem × tam ve iki sabit; iki yöntemde tek sabit ve adım başına sabit; iki yöntemde tam adaptörün ikinci seed'i (seed tabanı); guidance'sız base, 8 ve 16 evaluation'lık en iyi guided kollar, 25-step base. HPSv2.1, ImageReward, FD-DINOv2; görüntü kümesinin tam adaptöre ve 25-step guided base'e uzaklığı; doygunluk ve kontrast. GenEval 553 prompt × 4 seed, tam–sabit karşılaştırmasında 8 seed. Fotoğraf dışı 800 prompt | Bütün function iddiaları tek bir preference skoruna dayanıyor; sabit prompt'a özgü içeriği kaybediyor mu | Marjlar içinde; GenEval toplamda tam adaptörden en çok 0,03 düşük; küme uzaklığı seed tabanının 1,5 katı içinde. GenEval düşerse iddia "fotoğraf prompt'larında bütünsel kalite" ile sınırlanır | 24–28 |
| 2.5 | S | **SDXL paneli.** LCM, Hyper-SD, DMD2 ve Lightning × tam, rank 1, sabit; guidance'sız base, guided 4-step base, 30-step referans; 1.000 caption; PickScore, HPSv2.1, ImageReward; DMD2 ve Lightning için GenEval | SD 1.5'te beş yöntemin dördü aynı soydan, soy dışı olan istisna. Distribution-matching ve adversarial LoRA'ların tek function testi | Sabitler en az üç yöntemde marj içinde. DMD2 ya da Lightning'de tutmazsa iddia consistency ailesiyle sınırlanır | 8–10 |
| 2.6 | S | **Adım sayıları.** Sabitler her release'in kendi adım sayısından okunup orada çalıştırılır: Hyper-SD15 1, 2 ve 8 adım; PCM smallcfg 2 ve 8; LCM-LoRA ve TCD 2 ve 8. Beş kol, 1.000 caption | Sabit yalnızca 4 adımda denendi; başlık "few-step" diyor | 2 adımda dört yöntemin üçünde ≥ %85. Her sonuç raporlanır; yapılmazsa başlık "4-step" der | 4 |
| 2.7 | S | **Aynı recipe ile LoRA'ların devamı** (1.10 olumluysa): ikinci seed (seed tavanı), guidance'sız teacher ile LoRA, katsayıları merkezlenmiş LoRA; faktörler 25. adımdan itibaren saklanır; her kolda layer ortalamalarının kayması okunur | Cosine'lerin tavanı; mekanizmanın ucuz nedensel testi; guidance'sız eğitilen bir LoRA da rank 1 ve aynı yönde mi | İki seed ≥ 0,8; merkezlenmiş LoRA belirgin kötü ya da aynı kaymayı başka yoldan kuruyor | 4–6 |
| 2.2 | S | **SD3.5 Medium'da aynı okuma, iki adaptör ailesi.** (a) Stok pipeline'da çalışan iki 4-step LoRA: adaptörsüz, tam, rank 1, layer başına sabit, block çıktısında mean difference; 500 prompt, T5 açık. (b) Bir Flow-GRPO PickScore LoRA'sı, aynı kollar, ortak ve pass başına sabit; 300 prompt, 40 adım, guidance 4,5. İki iş günü içinde pipeline çalışmazsa durulur ve karşıtlık "makaleler arası, yalnızca ağırlıkta" diye yazılır | "Bu, 2611.26627'nin distillation'a uygulanması" itirazına ölçülmüş tek cevap | Few-step LoRA'larda ≥ %90, RL LoRA'sında ≤ %65–80. RL'de de ≥ %85 çıkarsa makale ortak bir ifadeye döner | 12–15 |
| 2.4 | S | **Fit edilen ile okunan sabit.** 2611.26627'nin çıktı eşleme prosedürü Flash ve LCM-LoRA'da, 278 layer çıktısında, 1.4'ün düzeneğinde; random vektör kontrolü 1.1'den | Flash, okumanın kaçırdığı bir sabit mi, gerçek bir istisna mı | Fit, Flash'i ≥ %95'e çıkarır; LCM'de okunan sabit fit edilenin gürültü payı içinde | 2–3 |
| 2.3 | kapılı | **LCM consistency loss ile eğitim** (LoRA rank 64, yalnızca bias, katsayıları merkezlenmiş LoRA). Yalnızca 2.7 olumluysa, eğitim döngüsü 25 Aralık'a kadar laptop testini geçtiyse ve 2.1, 2.2, 2.5 kuyruğa girdiyse. Repo'da bu loss için bir eğitim döngüsü yok | "İndirgenmiş biçim yöntemin kendi loss'uyla eğitilmedi"; yalnızca "accept" için gerekli | Bias, aynı recipe'li LoRA'nın 0,15 puan içinde | 10–20 |

### Yalnızca zaman kalırsa

FLUX.1-dev 4 adımda 50 caption'lık yer pilotu (base ile TDD arasında ≥ 1,5 puan varsa iki
adaptör × beş kol × 300 caption, 7–8 GPU saat; iki kartı da meşgul eder). SD3 Medium'da
OCR ile text rendering. Base model'in guidance vektörlerinin sabit olarak takılması.
Sabitlerin yaklaşık 40 block çıktısına konması. YOSO. Çeşitlilik için ek'te tek paragraf.

### Maliyet ve bırakma sırası

Hesaplama yaklaşık 115–150 GPU saat (2.3 hariç). Faturalanan süre daha yüksek, tekrarlarla
birlikte yaklaşık 180–210 GPU saat: pod iki kartı boşta da saat başı faturalıyor. Son koşunun
fiyatıyla (82 GPU saat 73 dolar) yaklaşık 160–190 dolar. Kuyruk boşalınca pod durdurulur,
volume saklanır.

Fizibilite kontrolünün vardığı sonuç: GPU bütçesi ve takvim yetiyor, yetmeyen tek
öğrencinin mühendislik zamanı (yaklaşık on iki yeni script, ikinci bir yazılım ortamı,
yeni ve lisanslı bir base model). Bu yüzden sıradakiler şu sırayla yapılır, zamanın
bittiği yerde durulur: 1.6, 1.9, 0.7, 2.6, 1.10 ve 2.7, 2.5, 0.4 ile 1.7 ve 2.2, 2.4,
0.2'nin ölçümü, 1.7'deki gradyanlar. Hiç bırakılmayacaklar: 0.1, 1.1'in gereklilik kolları, 1.2, 1.3'ün
SD 1.5 kısmı, 1.4'ün üç hücresi, public LoRA'larla 1.5, ve 2.1 (en az iki yeni skor ve
GenEval ile). Sonuçlar 5 Ocak'ta dondurulur; o tarihten sonra yeni görüntü üretilmez.

## Koşulardan önce yazılıp tarihlenecekler

`RESULTS.md`, 5.000 caption'lık koşunun eşiklerinin geç önerildiğini ve hâlâ
onaylanmadığını kaydediyor. Aynı şeyin tekrarlanmaması için 12 Aralık'a kadar, danışmanla,
tek bir dosyada:

- **Birincil indirgenmiş biçim:** iki sabitli biçim (yeni caption'larda test edildiği için
  önceden adlandırılabilir).
- **Marj:** iki öneri var. 0,2 puan: model kartına göre PickScore bir logit, tercih
  olasılığı skorların softmax'i, yani 0,2 puan yaklaşık 55'e 45'lik bir tercih. 0,1 puan:
  yayımlanmış iki yöntem (LCM-LoRA ve TCD) arasındaki fark 0,13, yani 0,2'lik bir marj
  onları eşdeğer sayardı. Meta-değerlendirmenin önerisi 0,1, yanında 0,2 duyarlılık
  okuması olarak. Bugünkü veride tam adaptörle fark: iki sabit +0,17, +0,11, +0,13, +0,05
  (LCM, TCD, PCM, Hyper-SD) ve Flash'te −0,39; tek sabit −0,12, +0,01, +0,02, −0,03 ve
  −0,72. Yani 0,1'de iki sabit dört yöntemde geçiyor, tek sabit LCM'de geçmiyor; makale
  bunu söylemeli.
- **Tek bir adaptörsüz referans.** Bölüm 7'de LCM-LoRA ve Flash'in "adaptörsüz" kolu base
  model üzerinde LCM sampler'ı çalıştırıyor (17,85); DDIM ile aynı kol 18,71. Bu, o iki
  yöntemin kazancını 0,86 puan büyütüyor (Flash'in tek sabit payı %80 yerine %74).
- **Paylar** ikincil; payda sıfırdan 10 standart hatadan az uzaksa pay yazılmaz.
- **Yeni skorların marjları** tek formülle, indirgenmiş biçimler skorlanmadan önce (öneri:
  beş tam adaptörün yayılımının yaklaşık altıda biri). GenEval toplam skorunda 0,03;
  görev başına sonuçlar yalnızca betimleyici. İkincil skorlar için Holm düzeltmesi.
- **Gereklilik bantları:** sabiti çıkarılmış adaptör kazancın en çok %25'ini tutarsa (üst
  sınır %35) "act as"; %25–50 "ana yol"; %50'nin üstü "suffices". "Are" için ayrıca: adım
  başına sabit çıktı değişiminin ≥ %70'ini üretir, guidance kararı "çoğunlukla" değildir,
  diğer LoRA aileleri belirgin daha az indirgenir.
- **Guidance kararı:** yalnızca-guidance sabiti 4 adımda kazancın ≥ %70'ini verirse ya da
  guidance'ı dışarıda bırakan adaptörler sabit olarak < %70 tutarsa "çoğunlukla guidance";
  yalnızca-adım sabitleri sabit guidance'ta ≥ 0,6 puan kazanır ve o adaptörler ≥ %90
  tutarsa "küçük"; arası "karışık", oran özete yazılır. 1.3'te bir ayarın sayılması için
  adaptörün en az 0,5 puan kazanması; guidance scale'leri model kartlarından.
- **Caption aralıkları:** değerlendirme 0–4.999, yeni değerlendirme 5.000–9.999, her türlü
  fit ve eğitim 10.000'den sonraki öğelerden; kodda assert ile.
- **24 Aralık kararının ölçütleri** ve 1.5, 2.2, 2.4 için bantlar.

## Mühendislik riskleri

Fizibilite kontrolünün plana eklediği, planda adı geçmeyen riskler:

- **Pod'un durumu bilinmiyor.** Eski volume silindiyse Inception feature'ları, saklanan
  görüntüler, teacher cache'i ve model cache'leri de gitti. 5 Aralık'ta bakılmalı; her yeni
  işten önce 100 caption'lık yeniden üretim kontrolü (ortalama PickScore 0,006 içinde).
- **Laptop testinden geçmemiş hiçbir şey pod'a konmaz.** Geçen sefer bütün script'ler
  başlamadan kuyruktaydı; bu sefer yedi yeni script var.
- **GenEval'ın ortamı eski** (Python 3.9, torch 1.12.1, mmcv-full 1.7.1) ve repo'nun
  ortamıyla aynı yerde duramaz; CUDA sürümü RTX 4090'dan eski. Ayrı ortam, koşu 1'in
  başında, 1,5 gün bütçeyle. HPSv2.1 ve ImageReward paketleri de eski kod taşıyor.
- **Bölüm 8 düzeneğinde teacher cache'i yalnızca caption sayısıyla adlandırılıyor.**
  Guidance'sız ya da 20 adımlı bir teacher sessizce eski cache'i yükler; guidance, grid ve
  student adımı önce cache adına, etikete ve sonuç anahtarına girmeli.
- **Sabiti çıkarmak trajectory'yi değiştiriyor;** kalan ortalama bir sabit nokta, bu yüzden
  iki-üç kez yinelenip kalan ortalama kaydedilmeli. Birim testi: yalnızca sabit + sabiti
  çıkarılmış = tam adaptör.
- **Guidance altında sabitler pass'e göre farklı** (unconditional pass boş prompt'u okuyor)
  ve pass'ler arasındaki fark guidance scale ile çarpılıyor. Kontrol: guidance 1'de yeni
  kod mevcut bir kolu piksel piksel üretmeli.
- **SD3.5 Medium** ayrı ve lisanslı bir model; LoRA'ları beş farklı dosya biçiminde ve
  bazıları kendi pipeline'ını istiyor. Yalnızca stok pipeline'da çalışanlar function
  testine alınır.
- **Üçüncü taraf `.pt` dosyaları** yüklenirken kod çalıştırabilir: önce safetensors, yoksa
  `weights_only=True`.
- **Public style ve subject LoRA'larının text encoder kısmı** bugünkü yükleyicide sessizce
  atlanıyor; "tam" kol ya bu kısmı da yüklemeli ya da "yalnızca UNet" diye belirtilmeli.
- **Disk.** Pod'da 200 GB volume ve skorla–buda düzeni; saklanacaklar: bütün görüntü başı
  skor ve feature'lar, 2.1'in yaklaşık 15 ana kolunun ve GenEval'ın görüntüleri, eğitilen
  ağırlıklar. Laptop'ta küme metrikleri hesaplanmaz, yalnızca skalerler geri getirilir.

## Sonuca göre çerçeve

| Sonuç | Makale |
|---|---|
| Varsayılan: yeterlilik tutar | "A bias per layer suffices: what few-step distillation LoRAs have in common". "Adapters" değil "LoRAs": tam fine-tune'lar ve 1-step adaptör kapsam dışı |
| Gereklilik de tutar | Fiil "act as" olur; ayrıca çıktı değişimi, guidance ve özgüllük koşulları tutarsa "Few-step LoRAs are biases in disguise" |
| Guidance oranı karışık (en olası görülen) | Aynı başlık; özet, ne kadarının distilled guidance ne kadarının adım atlama olduğunu sayıyla verir; kazançlar guided base'e göre yazılır (0,7–1,3 puan; 2,7–3,6 değil) |
| Guidance çoğunu açıklar | "Distilled guidance is a prompt-independent bias". "Few-step" başlıktan çıkar; ilginç kalan, ağın içindeki prompt'tan bağımsız bir vektörün prompt'a özgü bir guidance etkisi üretmesi. Daha dar bir katkı |
| Guided bir solver 8 evaluation'da 0,2 puan içine gelir | "Bias unconditional pass'in yerini tutuyor: yarı evaluation'da eşit kalite" |
| Style ya da preference LoRA'ları da sabit | "Few-step LoRAs from different methods write (partly) the same bias". LoRA ailelerine göre tablo ayrı bir katkı olur; birinci iddia öne geçer |
| GenEval'da ya da fotoğraf dışı prompt'larda kayıp | "Fotoğraf prompt'larında bütünsel kalite"; kayıp, prompt'a bağlı kalanın taşıdığı şey olarak raporlanır |
| RL LoRA'ları da aynı okumayla indirgenir | 2611.26627 ile ortak bir ifade; yenilik yöntemler arası uyum ve gereklilikte |
| SD3.5 Medium koşmaz ya da tutmaz | UNet modelleri ve SD3 Medium; RL karşıtlığı "makaleler arası" diye yazılır |

Her durumda özet şunları söylemeli: tek sabit aynı kalitede ama farklı bir sampler veriyor
(aynı görüntüler değil); Flash Diffusion istisna; iddianın biçimi 2611.26627 ve
2611.32991'den, cross-attention'daki key ve value gözlemi ilkinin attention özdeşliğinden.
"Indistinguishable" ve çeşitlilik hakkında bir şey söylememeli.

## Plandan çıkarılanlar

- **Çeşitlilik ayarı** (3 Aralık planında ayrı bir yöndü: adaptör ile sabit arasında bir
  ayar). Yukarıdaki yeniden okuma ve ReSeed ile ReDiverse yüzünden katkı olmaktan çıktı.
- **Position paper** ve **bias'ı açıkça veren yeni bir LoRA türü** (3 Aralık planındaki
  diğer iki yön).
- **İnsan çalışması.** Bu venue'de şart değil; etik onayı ve katılımcı bulmak yazım
  haftalarına düşüyor. Makale bu yüzden "ayırt edilemez" dememeli.
- **SD 1.5 ve SDXL'de daha çok caption.** Genellemeyi sınırlayan caption sayısı değil,
  adaptör sayısı.
- **Tam fine-tune'ların bias kısmı.** Başlık "LoRAs" diyor; tam fine-tune'lar kapsam dışı
  olarak yazılır.
- **RL makalesinin fit prosedürünü SD3.5 Medium'da yeniden kurmak.** Kodu yayımlanmadı;
  SD 1.5'teki 2.4 yeter.
- **Üçüncü taraf LCM-LoRA checkpoint'leri, toy model, Qwen-Image ve video modelleri,
  30.000 görüntülük FID, parameter-efficient baseline koleksiyonu.**

## Takvim

| Tarih | İş | Yazarın kendisinin yapacağı |
|---|---|---|
| 5–7 Aralık | 0.1'in sayıları; 0.3 ve SPO ağırlıkları; 0.9'un gereklilik testi | Marj ve karar kurallarını yazıp danışmana göndermek. Pod volume'ü duruyor mu bakmak. SD3.5 Medium lisansı. Laptop'ta disk açmak. OpenReview profilleri |
| 8–12 Aralık | 0.9'un solver ve style testleri; 0.5; 0.8; koşu 1 script'leri ve laptop testleri (sıra: 1.1, 1.2, 1.4, 1.3, 1.5) | 2611.26627 ve 2611.32991'i tam okumak. Danışmanın onayı ve analiz planının commit'i (12 Aralık) |
| 13–16 Aralık | Pod koşusu 1, ilk kısım: kurulum, 1.8'in ortamı, 1.1 (sonuç aynı akşam), 1.2, 1.4, 1.3'ün SD 1.5 kısmı | Pod'u kiralamak; gereklilik ve solver sonuçlarını danışmana iletmek |
| 17–19 Aralık | Koşu 1, ikinci kısım: 1.5, 1.3 ve 1.9 (SD3 Medium), 1.7, 1.6, GenEval pilotu | Pod'u durdurmak (volume kalır); faturayı plana karşı kontrol etmek |
| 20–23 Aralık | Sonuçların yazılı kurallara göre okunması; makale iskeleti; koşu 2'nin kodu | Diğer yakın makaleleri okumak; danışmana iki sayfalık karar notu |
| 24 Aralık | Devam ya da workshop; başlıktaki fiil; koşu 2'nin listesi | Danışmanla görüşme |
| 26–30 Aralık | Pod koşusu 2 | Pod'u yeniden başlatmak |
| 31 Aralık | | Bütün yazarların OpenReview profili açılmış olmalı |
| 31 Aralık–5 Ocak | Yalnızca tekrarlar ve eksikler; **5 Ocak'ta sonuçlar dondurulur** | Volume hakem süreci boyunca saklanacak mı karar vermek |
| 6–13 Ocak | Yazım ve şekiller; tam taslak 10 Ocak'ta danışmana | 14 Ocak: abstract (yazar listesi bu tarihten sonra değişmez) |
| 14–22 Ocak | Düzeltme, ek, anonim kod ve sonuç dosyaları; hedef 21 Ocak | Anonimlik ve sayfa sınırı kontrolü; gönderim |

## Yazarın kendisinin yapması gerekenler

- **Tam okuma:** 2611.26627 ve 2611.32991 analiz planı imzalanmadan önce (12 Aralık);
  ReSeed, Decoupled DMD, MTEO, Guidance Matters 23 Aralık'a kadar
  ([study guide](study-guide.md), 4 Aralık'ta eklenen yedi okuma). Konumlandırma şu an
  otomatik özetlere dayanıyor; 3 Aralık'taki tarif bir noktada yanlış çıktı, ve iki
  makaleden iki sayı okumalar arasında tutarsız çıktı.
- **ReSeed ve 2611.32991'in ICLR 2027 hakem yorumları** (OpenReview). Sayfalar tarayıcı
  kontrolü istediği için otomatik okuyucu açamadı.
- **Ana sayıların tek bir script ile yeniden üretimi** (0.1'in script'i bu olabilir) ve
  **AI Disclosure Statement**.
- **Kaynakça kontrolü.** ICML 2027 uydurma kaynakçayı desk rejection nedeni sayıyor.
- **Public repo ve anonimlik.** Repo arama motorlarında ana sayılarıyla birlikte çıkıyor;
  gönderim için anonim kopyanın nasıl hazırlanacağı 14 Ocak'tan önce danışmanla
  kararlaştırılmalı.

## ICML 2027: bu gönderimi etkileyen kurallar

Resmi sayfalardan 3 ve 4 Aralık 2026'da okundu.

- **Tarihler:** abstract 14 Ocak, makale 22 Ocak 2027; uzatma yok. İlk aşama retleri 23
  Şubat, kararlar 3 Mayıs, konferans 31 Temmuz–6 Ağustos, Rio; workshop'lar 5–6 Ağustos.
- **Concurrent work:** makale deadline'ından iki aydan kısa süre önce yayımlanan işler
  concurrent sayılıyor. Sınır 22 Kasım 2026: 2611.26627 (19 Kasım), ReSeed ve ReDiverse
  prior work; 2611.32991 (24 Kasım) concurrent.
- **OpenReview:** hesap için önerilen son tarih 31 Aralık 2026; kurumsal e-posta olmadan
  açılan profillerin etkinleşmesi iki haftayı bulabiliyor.
- **Desk rejection nedenleri** arasında: yer tutucu abstract, abstract ile makale arasında
  büyük fark, uydurma kaynakça.
- **Tek gönderim:** listelenen venue'lerde makalesi olmayan yazarlar en fazla bir makale
  gönderebilir. Danışman uygunsa reciprocal reviewer olarak atanmalı.
- **AI Disclosure Statement zorunlu:** fikir, deney tasarımı, kod, analiz ve metinde
  yapay zekâ kullanımı ve çıktıların nasıl doğrulandığı yazılmalı. Sorumluluk yazarda.
- **Biçim:** 8 sayfa (kabulde 9); arXiv preprint serbest; gönderimde anonim bir kod linki
  kullanılmalı, makale public repo'ya atıf yapmamalı.

Main track yetişmezse yedek: ICML workshop'u ve NeurIPS 2027 (tarihleri doğrulanmadı).

## Açık kararlar

1. Main track mi, yoksa workshop ve NeurIPS mi? Öneri: main track hedeflensin, karar 24
   Aralık'ta yukarıdaki ölçütlerle verilsin.
2. Çalışma başlığı "suffices" mi olsun, yoksa "biases in disguise" mı kalsın? Hakem
   rolündeki beş okuyucunun hiçbiri ikincisini bugünkü kanıtla kabul etmiyor.
3. Pod bütçesi (yaklaşık 160–190 dolar) uygun mu, ve eski volume duruyor mu?
4. Marj (0,1 mi 0,2 mi), birincil indirgenmiş biçim ve karar bantları danışmanla
   onaylanacak mı? Bölüm 7'nin eşikleri hâlâ onaylanmadı.
5. 3 ve 4 Aralık'taki kontroller (çeşitlilik, mekanizma, iki referans) düzgün script'lerle
   bölüm 19–21 olarak `RESULTS.md`'ye eklenecek mi? Faz 0 bunu zaten gerektiriyor.
6. SD3.5 Medium lisansı Hugging Face'te kabul edilecek mi? 2.2 ve 1.7 buna bağlı; kabul
   edilmezse transformer kanıtı SD3 Medium'a (1.3, 1.9) dayanır.

## Kaynaklar

- [RL Post-Training in Diffusion Transformers Is Activation Steering (arXiv 2611.26627)](https://arxiv.org/abs/2611.26627)
- [On Potentiality and Actuality of Foundation Models (arXiv 2611.32991)](https://arxiv.org/abs/2611.32991)
- [ReSeed: A First-Step Bias Restores Lost Diversity in Diffusion Model Distillation (arXiv 2610.37110)](https://arxiv.org/abs/2610.37110)
- [ReDiverse: Restoring Diversity in Distilled Image and Video Generators by Probing Activations (arXiv 2611.18550)](https://arxiv.org/abs/2611.18550)
- [Distilling Diversity and Control in Diffusion Models (arXiv 2503.10637)](https://arxiv.org/abs/2503.10637)
- [Decoupled DMD (arXiv 2511.22677)](https://arxiv.org/abs/2511.22677)
- [Guidance Matters (arXiv 2602.22570)](https://arxiv.org/abs/2602.22570)
- [S-Finish: Rethinking the Final Update (arXiv 2612.05142)](https://arxiv.org/abs/2612.05142)
- [MTEO: Three Creates All (arXiv 2603.22375)](https://arxiv.org/abs/2603.22375)
- [Glance: Accelerating Diffusion Models with 1 Sample (arXiv 2512.02899)](https://arxiv.org/abs/2512.02899)
- [LoRA-One (arXiv 2502.01235)](https://arxiv.org/abs/2502.01235)
- [When do spectral gradient updates help in deep learning? (arXiv 2512.04299)](https://arxiv.org/abs/2512.04299)
- [MAC: Mean Activation Approximated Curvature (arXiv 2506.08464)](https://arxiv.org/abs/2506.08464)
- [Mean Mode Screaming (arXiv 2605.06169)](https://arxiv.org/abs/2605.06169)
- [Flow-GRPO (arXiv 2505.05470)](https://arxiv.org/abs/2505.05470)
- [SPO: Step-by-step Preference Optimization (arXiv 2406.04314)](https://arxiv.org/abs/2406.04314)
- [ICML 2027 Dates](https://icml.cc/Conferences/2027/Dates)
- [ICML 2027 Call for Papers](https://icml.cc/Conferences/2027/CallForPapers)
- [ICML 2027 Peer-review Ethics](https://icml.cc/Conferences/2027/PeerReviewEthics)
- [ICML 2027 Author Instructions](https://icml.cc/Conferences/2027/AuthorInstructions)
- [ICML 2027 Reviewer Instructions](https://icml.cc/Conferences/2027/ReviewerInstructions)
- [ICML 2027 Reciprocal Reviewing and Submission Quotas](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas)
- [ICML 2027 Use of Generative AI by Authors](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)
- [New Peer Review Policies for ICML 2027](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/)
