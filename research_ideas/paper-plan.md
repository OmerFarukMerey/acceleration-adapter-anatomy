# Makale planı: ICML 2027

3 Aralık 2026'da yazıldı. 4 Aralık'ta, en yakın çalışmalar için yapılan bir taramadan ve
taslak planın deneme hakemliğinden sonra yeniden düzenlendi; durum notları 14 Aralık'a
kadar güncel. Bu bir öneridir; sondaki kararlar açık. Sonuçların tamamı
[`../docs/RESULTS.md`](../docs/RESULTS.md) içinde,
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

## 5–6 Aralık: laptop koşuları

Faz 0'ın ve sonraki koşuların laptop'a sığan kısımları 5 Aralık'ta kuyruğa alındı ve
6 Aralık gecesi durduruldu: kalan maddeler kiralık bir GPU'da, planın boyutlarında
koşulacak. Sonuçlar [`RESULTS.md`](../docs/RESULTS.md) bölüm 19–30'da. Laptop koşuları
pilot sayılmalı (50–500 caption, tek seed). İki makinenin aynı skoru verdiği ölçüldü
(bölüm 30), yani pilotlar GPU koşularıyla karşılaştırılabilir. Aşağıdaki plan metni
4 Aralık'taki haliyle duruyor; bu not yalnızca durumu kaydeder. Eşikler ve marjlar bu
koşular okunurken öneriydi; danışman 10 Aralık'ta onayladı
([analiz planı](../docs/ANALYSIS_PLAN.md): marj 0,1, birincil biçim iki sabit).

**7 Aralık kararı:** planın kalan bütün maddeleri iki ayrı pod koşusu yerine tek bir son
GPU koşusunda yapılacak. Makalenin iddiası ve başlığı o koşunun sonunda kararlaştırılacak;
çalışma tezi değişmedi ("few-step adaptörler kılık değiştirmiş bias'tır"). Kuyruk
[`gpu-plan.md`](gpu-plan.md) içinde, "A second run" başlığında.

**9 Aralık durumu:** o koşunun script'leri yazıldı; hiçbirinin sonucu yok. Yeni
çalışmalar: 43 (0.3), 44 (1.3, SD 1.5; pass başına bias dahil), 45 (2.1: ayrılmış
caption'lar ve fotoğraf dışı prompt'lar), 46 (1.8: HPS v2.1, ImageReward, DINOv2, renk),
47 (GenEval), 48 (0.4, SD 1.5 kısmı), 49 (1.7'nin gradyan kısmı). Eklenenler: çalışma 28'e
ortak yön ve random yön (1.4), çalışma 35'e ikinci seed, eğitim sırasındaki ağırlıklar
ve block ortalamaları (2.7), çalışma 20'ye T5 ve pass başına sabit (1.9, 1.3), çalışma
11'e SDXL-Lightning ve guided referanslar (2.5), çalışma 25'e PCM'in 2 ve 8 adımı (2.6),
çalışma 24'e SPO ve dosyayla eklenen LoRA'lar ile DINOv2 ölçüsü (1.5). Aynı gün
kalanlar da yazıldı: çalışma 50 (2.3: consistency loss ile LoRA, merkezlenmiş LoRA ve
iki tür bias), çalışma 51 (1.5'teki eğitilen style LoRA; varsayılan verisi pixel-art
LoRA'sıyla üretilen görüntüler), çalışma 8 ve 20'de SD3.5 Medium (0.4, 1.7, 2.2;
adaptör listesi `scripts/study/sd35_default.json`, bir öneri), ve çalışma 52: planın
bütün kurallarını sonuç dosyalarına karşı okuyan tek tablo. SD3.5 Medium lisansı, adaptör
listesinin onayı ve indirmeler hâlâ bir kişiyi bekliyor. Hangisinin nerede denendiği
`gpu-plan.md` içinde.

**13 Aralık durumu:** hiçbir şey koşmadı, yeni bir sayı yok. Analiz planı
([`ANALYSIS_PLAN.md`](../docs/ANALYSIS_PLAN.md)) 10 Aralık'ta danışmanla kararlaştırıldı;
"Added on 12 December 2026" bölümü o görüşmeden sonra ve commit'ten önce yazıldı (aşağıda,
"Koşulardan önce yazılıp tarihlenecekler"). 10 Aralık'ta alınan kararlar: fotoğraf dışı
prompt'lar HPS v2 benchmark'ının anime, concept-art ve paintings prompt'ları (800);
subject LoRA'ları burada eğitiliyor (çalışma 51, DreamBooth veri setinin köpeği, 5
fotoğraf, ve sırt çantası, 6 fotoğraf; çalışma 24'te `trained-dog` ve
`trained-backpack`); ayrılmış caption'lardaki ek seed'ler LCM-LoRA ve Hyper-SD'de.
FLUX.1-dev tek bir RTX 4090'a bu testler için sığmıyor; bu koşuda yalnızca ağırlıklarıyla
(çalışma 58) yer alıyor. Aynı gün seçmeli listenin kalan üç deneyi de yazıldı (çalışma
60–62); kuralları analiz planının "Added on 13 December 2026" bölümünde.

**14 Aralık durumu:** kod, analiz planına karşı baştan okundu (13 Aralık'ta otomatik bir
incelemenin işaret ettiği yerler tek tek doğrulanarak). Bulunanlar düzeltildi ve planın
"Added on 14 December 2026" bölümüne yazıldı; hiçbir kural değişmedi. Kural okuyucu
artık yalnızca tam tabloda "holds" diyor (beş yöntem, planlanan caption sayısı, adı
geçen kontroller); ayrılmış caption'lar yalnızca `WSP_HELDOUT=1` ile açılıyor; çalışma
28'in eğitilmiş vektörü eğitim kaydını yanında taşıyor; çalışma 57 caption çiftlerini
yeniden örnekliyor. Çalışma 40'a raporlanan bir kol eklendi: tek başına yeten vektörün
aynısı adaptörden çıkarılıyor (`nc64o`). Karara bağlanmamış iki okuma "Açık kararlar"da
(7 ve 8). Ana makaleye sığmayan yan sonuçlar için not:
[`workshop-ideas.md`](workshop-ideas.md).

**19 Aralık durumu:** GPU koşusu 14–19 Aralık'ta yapıldı (kiralık bir makine, iki RTX
4090; 14 Aralık 20:05 UTC – 19 Aralık 02:23 UTC). Kuyruğun 51 işinin 51'i bitti, seçmeli
üç deney dahil. Koşunun başında alınan kararlar ve koşu sırasında yapılan kod
düzeltmeleri analiz planının "Deviations" bölümünde tarihli olarak duruyor. Sonuç
tabloları `results/study/` altında, kural tablosu `results/study/s52_rules.json`. Bu
belgedeki durum sütunları ve aşağıdaki notlar o sonuçlarla henüz güncellenmedi.

Yeni çalışmalar (14–19 Aralık koşusunda koşuldu; sonuçları buraya henüz yazılmadı):

| Çalışma | Ne soruyor | Hizmet ettiği plan maddesi | İş |
|---|---|---|---|
| 53 | Base model, guidance ile daha çok sampler ve schedule'da (Align Your Steps, adımların bir kısmında guidance, rescaled guidance), 8 ve 16 evaluation'da; kollar caption 0–199'da seçilir, 200–999'da okunur | 1.2'nin ikinci kısmı; 0.9b kuralı artık çalışma 23 ile 53'ün daha iyi koluna karşı okunuyor | a/14 |
| 54 | Kazancı global renk, ton ya da keskinlik mi açıklıyor: base görüntüye adaptör görüntüsünün renk istatistikleri ve spektrumu verilir, tersi de | Bütün payların dayandığı PickScore kazancı (iddia 2); tutmazsa her pay bu null'dan arındırılarak verilir | a/13 |
| 55 | Bias, base model'in kendi guidance, timestep ve trajectory tepkilerine karşı; layer'ların dışında prompt'tan bağımsız düzeltmeler (eğitimsiz); text embedding'in eğitilmiş bir kayması | İddia 3 ve 1.4 (guidance kararı); sabitin ağın içinde mi durması gerektiği | b/09; text embedding kolu wait/24 |
| 56 | Bias'ın diğer yöntemlerin bias'larıyla paylaştığı kısım ve geri kalanı; döndürülmüş, işareti çevrilmiş ve style LoRA bias'ı kontrol olarak | İddia 1 (ortak kısım function'da iş görüyor mu); 1.1'deki "acceleration norm'una ölçeklenmiş style LoRA sabiti" | b/10 |
| 57 | Adaptörün branch çıktısı bir çiftin iki görüntüsü arasında her layer ve adımda değiştirilir: ortalama alınmadan da çalışıyor mu | 1.1 (ortalamasız gereklilik okuması) | b/11 |
| 58 | 29 ilgisiz public SD 1.5 LoRA'sı uyumun referansı (hub listesinden, 12 Aralık 2026'da sabit bir kuralla seçildi); dört few-step grubu daha (SLAM, TLCM, TDM, FLUX.1-dev için TLCM), yalnızca ağırlık; WaDi'nin yön ve norm istatistikleri | İddia 1 ve 0.5'in sorusu (0,29–0,76 neye göre yüksek) | wait/18 |
| 59 | Görüntü düzeyinde okumalar: her kolun görüntüsünün tam adaptörünkine DINOv2 ve CLIP uzaklığı, seed'ler arası tabana karşı; parlaklık ve yüksek frekans payı | 1.5'in DINOv2 ölçüsü, 2.1'in görüntü uzaklıkları; özetteki "aynı görüntüler değil" cümlesi | b/07 |
| 20 `--split` | SD3 Medium'da (T5 ile) bias tek başına, bias'sız adaptör ve random kontrol | 1.9 ve 1.1'in transformer'daki karşılığı | wait/19 |
| 35, rank 1 ve 256 | Aynı recipe'le rank merdiveni | 1.10 ve 2.7 | wait/21 |
| 60 (seçmeli) | Tam fine-tune edilmiş iki 4-step SDXL student'ı (SDXL-Lightning ve DMD2 UNet'leri): her değişen modülün ortalama kayması base ağırlıklarda tek başına, student'tan çıkarılmış hali ve random kontrol; LoRA ikizleri çalışma 33'ten | Başlıktaki "LoRAs": iddia tam student'lara da uzuyor mu | wait/20 |
| 61 (seçmeli) | Yerleştirilmiş sabitli teacher'lardan (LCM-LoRA'nın bias'ı ya da onun boyunda 90 derece döndürülmüş bir sabit) ve ortalaması olmayan bir teacher'dan distill edilen LoRA'lar; ayrıştırma cevabı bilinen durumda kalibre ediliyor | Ana ölçümün kalibrasyonu; "okuma her şeyde bias bulur" itirazı | wait/22 |
| 62 (seçmeli) | Base model'de okunan bias DreamShaper 8 ve Counterfeit V2.5'te; fine-tune'ların kendi referans kolları ve her birinde yeniden okunan bias | Bias da adaptör gibi fine-tune'lara taşınıyor mu | wait/23 |

Mevcut çalışmalardaki değişiklikler: çalışma 35 eğitim caption'larının iki yarısında iki
LoRA daha eğitiyor ve hiçbir varyantı ortalamaların okunduğu 64 caption'da eğitilmiyor
(eğitim 10.064. öğeden başlıyor); çalışma 20'ye `--split` ve 500 caption'da guidance'lı
iki 4-step base kolu (wait/03); çalışma 45'e bias kolları (`b64`, `nc64` ve çalışma 28'in
eğitilmiş vektörü `vec_full`), ayrılmış caption'larda ve fotoğraf dışı prompt'larda;
çalışma 47'de GenEval 4 seed'le (tam adaptör, `const2` ve `b64` için 8) ve pass@k;
çalışma 46'ya iki istatistik (parlaklık, yüksek frekans payı); çalışma 50'ye learning rate
araması ve saklanan vektörler ile ara kayıtlar; çalışma 11'e `--solvers` (eşit maliyette
SDXL base). 25, 33, 36, 39 ve 44'ün bias ve kalan ortalamaları, çalışma 40'ınki gibi COCO
öğeleri 10.000–10.063'ten okunuyor. Çalışma 52 planın her kuralını okuyup karar bloğunu
yazdırıyor ("Sonuca göre çerçeve"nin altında).

Kuyruk `runs/pod/queue_dec` içinde (git'te değil; giriş noktası `pipeline.sh`): lane a'da
14, lane b'de 11 iş, 24 bekleyen iş (49 iş dosyası). Bekleyen bir iş, koşulu sağlanınca
(yazarın onayladığı bir indirme, bir lisans, analiz planının commit'i) elle bir lane'e
alınır. İndirmeler makine kiralandığında yazarın onayını bekliyor; `fetch.py` grupları
listeliyor (yeni: `prompts`, `subjects`, `lora_pool`, `lora_pool_optional`, `full_twins`
ve `finetunes`; `lora_pool` 58 dosya, 29'u havuz, havuzun listesini ve lisanslarını yazar
onaylıyor; `full_twins` 5,14 GB'lık iki UNet, DMD2'ninki ticari olmayan lisanslı). GPU
saati tahmini "Maliyet ve bırakma sırası"nda. Planın maddeleri ve işleri:

| Plan maddesi | Çalışma | İş (`queue_dec`) |
|---|---|---|
| 0.2'nin ölçümü | 31 | b/05 |
| 0.3 | 43 | wait/01 |
| 0.4 | 48 (SD 1.5); 8 (SD3.5 Medium) | wait/07; wait/15 |
| 0.5 | 27; havuz referansı 58 | a/12; wait/18 |
| 0.7 | 26 | a/11 |
| 0.8 ve 1.4 | 28; guidance tarafı 55 | b/02; b/09, wait/24 |
| 0.9a ve 1.1 | 22, 40; ikinci kademe 32; 57 | a/02, a/03; a/08; b/11 |
| 0.9b ve 1.2 | 23, 53 | a/05, a/14 |
| 0.9c ve 1.5 | 24; eğitilen style LoRA 51; subject LoRA'ları 51 ve 24; SPO ve diğerleri 24 | b/01; b/08; wait/17; wait/12 |
| 1.3 | 44 (SD 1.5); 20 (SD3 Medium) | wait/02; wait/03 |
| 1.6 | 30 | a/10 |
| 1.7 | 49 (gradyanlar); 20 (SD3.5 Medium pilotu) | wait/13; wait/16 |
| 1.8 | 46, 47 | wait/04, wait/05 |
| 1.9 | 20; split | wait/03; wait/19 |
| 1.10 ve 2.7 | 35; rank merdiveni | b/03; wait/21 |
| 2.1 | 45 (ayrılmış caption'lar; fotoğraf dışı prompt'lar), 47 | wait/06, wait/08, wait/05 |
| 2.2 | 8 ve 20 (SD3.5 Medium) | wait/15, wait/16 |
| 2.3 | 50 | wait/14 |
| 2.4 | 34 | b/04 |
| 2.5 | 11, 33, 47 (SDXL) | wait/10, b/06, wait/11 |
| 2.6 | 25 | a/07, wait/09 |
| Numaralı bir madde değil | referans kollar; 36 (YOSO), 39, 37 (block çıktıları), 54, 56, 59 ve yeniden okumalar; seçmeli 60, 61, 62 | a/01; a/04, a/06, a/09, a/13, b/10, b/07; wait/20, wait/22, wait/23 |

| Plan maddesi | Durum (6 Aralık) | Sonuç |
|---|---|---|
| 0.1 yeniden analiz | Sayılar hazır (bölüm 19); analiz planı 10 Aralık'ta danışmanla kararlaştırıldı, 12 Aralık'ta eklendi | 0,1 marjında iki sabit dört yöntemde geçiyor, tek sabit LCM-LoRA'da geçmiyor; Flash hiçbirinde geçmiyor |
| 0.9a gereklilik | Bitti, 500 caption (bölüm 20; kontroller 200 caption); ikinci seed ilk 200 caption'da bitti (6 Aralık) | Sabiti çıkarılmış adaptör kazancın %0–12'sini tutuyor (kural: en çok %25); ortalama oturana kadar yeniden ölçülünce de aynı (PCM %7, Hyper-SD %12). Kontroller %8'in altında (kural: %10). Yalnız bias %97–101; ilk koşuda olmayan 300 caption'da %97–100. Bias eksi tam adaptör 0,1 marjını üç yöntemde, 0,2 marjını beşinde de geçiyor. Diğer dört yöntemin ortalama bias'ı LCM-LoRA ve TCD'de kendi adaptörlerinin 0,25 ve 0,11 puan üstünde. **İkinci noise seed'i (ilk 200 caption):** yalnız bias %95–101, sabiti çıkarılmış adaptör %0–11; iki seed'in caption başına ortalamasıyla %96–101 ve %0–12. Bias eksi tam adaptör iki seed'le 0,1 marjını dört yöntemde geçiyor (alt uçlar −0,01, −0,08, −0,09, −0,05), Flash Diffusion'da geçmiyor (−0,16 [−0,21, −0,11]; 0,2 marjında alt ucu çizginin hemen dışında, 500 caption ve tek seed'de −0,16 idi). PCM'de ilk seed bu 200 caption'da tam adaptör için şanslı bir çekilişmiş: bias eksi tam adaptör ilk seed'de −0,13, ikincide +0,03; GPU koşusunun üç seed'i aynı 200 caption'da aynı şeyi gösteriyor (bölüm 7'nin üç formu ilk seed'de 0,10–0,19 puan daha düşük). Yani 200 caption ve tek seed'de 0,1–0,2'lik bir fark seed'den gelebilir |
| 0.9b guided solver'lar | Bitti, 200 caption; seçilen kollar 300 caption daha (bölüm 22). 25 adımlık guidance eğrisi laptop'ta koşulmadı, GPU'ya kaldı | 8 evaluation'lık en iyi kol (UniPC, 4 adım, guidance 5) adaptörlerin 0,69–1,29 puan altında, seçimde kullanılmayan caption'larda 0,64–1,20 (kural: en az 0,4). 16 evaluation'da base model LCM-LoRA ve TCD'ye yetişiyor; 50'de yalnızca Hyper-SD üstte. Bias tek başına 8 evaluation'lık farkın %86–106'sını tutuyor (diğer 300 caption'da %88–101) |
| Plan dışı ek: caption bazında okuma (yeni görüntü yok) | Bitti, 5.000 caption × 3 seed (bölüm 23) | Rank 1'in kaybı seed gürültüsü (seed'ler arası korelasyon 0,02–0,08). Sabitlerin kaybının küçük bir kısmı caption'a bağlı (0,05–0,12) ve yöntemler arasında ortak: insan içeren caption'lar diğerlerinin 0,07–0,18 puan gerisinde, beş yöntemde de. İki sabit o caption'larda da tam adaptörün altında değil. Bias (500 caption, tek seed) PickScore'da böyle bir fark göstermiyor (−0,03 [−0,07, +0,02]); CLIP score'da o koşu ayırt edemiyor. İki seed'i olan 200 caption'da bias'ın caption bazındaki kaybı seed'ler arasında tekrar etmiyor (korelasyon −0,03 ile +0,12 arası, bütün aralıklar sıfırı içeriyor); diğer dört yöntemin bias'ının geride kaldığı caption'lar ise tekrar ediyor (PCM, Hyper-SD ve Flash Diffusion'da 0,30–0,40). Risk tablosundaki "prompt'a bağlı kalanın taşıdığı şey" satırının ilk sayısı |
| Plan dışı ek: ortalamalar COCO caption'larından (çalışma 40) | Bitti: 500 caption; görüntü başına ortalama kolları 200 caption (bölüm 20, son alt bölüm) | Ortalamalar 16 geliştirme prompt'u yerine hiçbir tabloda skorlanmayan 64 COCO caption'ından okundu. Yalnız bias aynı kalıyor (%95–100; iki okuma arasındaki fark en çok 0,07 puan). Bias'ı çıkarılmış adaptör daha az değil daha fazla tutuyor: LCM-LoRA %2, TCD %8, PCM %19 [17, 21], Hyper-SD %15, Flash %2 (aynı 500 caption'da geliştirme prompt'larının ortalamasıyla %1, %0, %7, %12, %1); ilk koşuda olmayan 300 caption tek başına aynı sayıları veriyor (%2, %8, %20, %15, %2). Kural (PickScore kazancının en çok %25'i) tutuyor ama pay daraldı; ikincil ölçülerde PCM'in kalanı o çizgide (CLIP score'da %27 [24, 30], CMMD'de %25). Geliştirme prompt'larının ortalaması COCO caption'larında bias'ın %11–21'i büyüklüğünde, bias'a dik bir sabit bırakıyormuş ve bu, kalanın skorunu 0,09–0,33 puan düşürüyormuş. **Kalanın tuttuğu şey caption'ı izleyen bir sabit de değil:** ortalama her görüntü, katman ve adım için pozisyonlar üzerinden yeniden alınıp çıkarıldığında (önceden hiçbir şey okunmuyor, geriye ortalama kalmıyor) adaptör %2, %6, %16, %15, %2 tutuyor; tek ortalamayla aynı 200 caption'da %1, %8, %18, %15, %2. Fark en çok 0,06 puan, yani kazancın yaklaşık iki puanı. Kalanın taşıdığı kısım pozisyondan pozisyona değişen kısım. Görüntü başına ortalama tek başına %95–102 tutuyor ve tam adaptörün görüntüsüne biraz daha yakın (LPIPS 0,11–0,21; tek ortalamayla 0,16–0,27). Yani gereklilik sayısı ortalamanın nereden okunduğuna bağlı; ana tabloda COCO caption'larından okunan ortalamayı kullanmak öneri olarak duruyor |
| "Zaman kalırsa": YOSO | Bitti, 200 caption (bölüm 21) | Altıncı yöntem de rank 1 (%99); bias tek başına %96–100, bias'sız LoRA %1–3 |
| 0.9c özgüllük (style kısmı) | Bitti (6 Aralık), 50 caption, üç style LoRA (bölüm 24): 25 guided adım, guidance'sız 25 adım ve LCM-LoRA üstünde 4 adım. LCM-LoRA üstündeki koşunun 200 caption'a uzatılması, Monet B'nin guidance'sız koşusu ve yarı ile çeyrek güçteki koşular laptop'ta koşulmadı, GPU'ya kaldı | Aynı ayrım üç public style LoRA'sında (pixel art ve Monet A her koşuda, Monet B son koşuda). Ölçü: LoRA'nın her caption'da aynı olan CLIP embedding kayması ("consistent shift"); yalnızca farklı bir görüntü bu ölçüde ortalamada sıfır alır (farklı noise seed'li kontrol −%5 ile +%8 arasında). **Yalnız bias** kaymanın %70–108'ini tutuyor (few-step: %96–100). **Bias'ı çıkarılmış LoRA**, bias COCO caption'larından okununca: 25 guided adımda %28 ve %19, guidance'sız 25 adımda %38 ve %26, LCM-LoRA üstünde 4 adımda %29, %26 ve %17; beş few-step adaptörde %3–12. Development prompt'larından okunan bias style LoRA'nın ortalamasını daha kötü çıkarıyor (kalan pay %35–67); few-step adaptörlerde böyle bir fark yok (%0–6). Ortalama her görüntü için yeniden alınınca (fit yok): pixel art %21–38, Monet A guidance'lı %3 ve guidance'sız %17–18, Monet B %8; few-step %3–10. Yani fark ayardan (guidance, adım sayısı, sampler) ya da fit'ten gelmiyor, ama bir derece farkı: pixel art her koşuda açıkça ayrılıyor, iki Monet LoRA'sı daha az; görüntü başına ortalamayla Monet A guidance altında, Monet B de tek koşusunda few-step aralığının içinde. Boyut olarak style LoRA da sabit bir bias (eklediğinin %95 ve %97'si her caption'da aynı; few-step %77–90). Flash Diffusion'ın sabit olmayan kısmı, layer çıktılarına oranla bir style LoRA'nınki kadar büyük olduğu halde %3 tutuyor: kalanın boyutu farkı açıklamıyor. **Kural** ("style LoRA'nın bias'ı belirgin daha az tutar"): pixel art'ta her koşuda tutuyor (%64–77), Monet B'de tek koşusunda tutuyor (%77 [68, 89]), Monet A'da tutmuyor (%96–108). LCM-LoRA koşusunun okuma kuralı koşudan önce yazıldı (bias'sız kalan pay üç LoRA'nın en az ikisinde %12'nin belirgin üstündeyse "LoRA türü fark ediyor"): ikisinde üstünde, Monet B'de değil. Rank 1, style LoRA'larında da kaymanın %89 ve %102'sini taşıyor, yani özgül olan rank 1 değil. **Sonuç (öneri; danışmanla teyit edilmedi):** "few-step adaptörler bias'tır, başka LoRA'lar değildir" iddiası tutmuyor. Tutan: few-step adaptörler bias'ına en yakın olan LoRA'lar (derece farkı; üç style LoRA, 50 caption, tek seed). Başlık tablosundaki "Style ya da preference LoRA'ları da sabit" satırı bu haliyle büyük ölçüde geçerli. Not: caption başına projeksiyon 25 guided adımda ölçü olarak kullanılamıyor (her kol kompozisyonu değiştiriyor, ilgisiz bir görüntü %50 alıyor); 1.5'te planlanan DINOv2 uzaklığında da aynı taban sorunu beklenir, seed tabanı şart |
| Açık karar 5'in çeşitlilik kısmı: 3 Aralık kontrolü script'le (çalışma 41; yeni görüntü yok) | Bitti (6 Aralık), 5.000 caption × 3 seed, saklı CLIP embedding'lerinden (bölüm 25) | Script aşağıdaki "2. Çeşitlilik" tablosundaki recall ve density değerlerini yeniden üretiyor (üç seed'in ortalaması; seed'ler arası fark en çok 0,03). Yeni ölçü: aynı caption'ın üç seed'i arasındaki embedding uzaklığı. Rank 1 tam adaptör gibi örnekliyor (1,00–1,07 kat). Bütün adımlarda aynı olan sabit daha çeşitli: tek sabit 1,16–1,28 kat, iki sabit 1,08–1,14 kat; recall dört yöntemde 0,08–0,10 artıyor, Flash'ta artmıyor. Adım başına sabit (tek seed) recall'da tam adaptörle aynı ya da 0,04 üstünde: artış prompt'a bağlı kısmın atılmasından değil, tek sabitin bütün adımlarda kullanılmasından. Tek sabit precision'da 0,04–0,16, density'de 0,10–0,24 kaybediyor; iki sabit LCM-LoRA'da kaybetmiyor. 25-step guided base'e göre tam adaptörlerin seed'ler arası uzaklığı düşük değil (0,91–1,13 kat), recall'ları düşük (0,13–0,24'e karşı 0,27). Bölüm 20'nin bias'ı (adım başına bir vektör; 200 caption, iki seed) tam adaptör gibi örnekliyor: dört yöntemde 1,01–1,03 kat, Flash Diffusion'da 1,09 kat. Sınır: CLIP embedding'i ve üç seed; literatür DINO ve 8–10 seed kullanıyor. Plandaki karar değişmiyor: çeşitlilik özete girmez, ek'te bir paragraf |
| 0.5 null modeller | Bitti (6 Aralık): ağırlıklar ve base model aktivasyonları, 16 prompt, görüntü yok (bölüm 26) | **Kural tutmadı.** Bir layer'ın çıktı kovaryansını izleyen iki yönün mutlak cosine'i ortalama 0,16–0,21, %99'luk dilimi 0,45–0,59 (rastgele vektörler 0,02–0,03). Enerjinin %90'ını taşıyan layer'ların çoğunda %99'luk dilimin üstünde olan yalnızca LCM-LoRA, TCD ve PCM arasındaki üç çift (%77–94); Hyper-SD'li çiftlerde %39–63, Flash Diffusion'lı çiftlerde %14–36. Önceden yazılmamış ek okuma: layer'lar üzerinde ağırlıklı ortalama olarak on çiftin hepsi null'un üstünde (4,4–32,6 standart sapma; 2.000 çekimin en büyüğünün de üstünde). Ortalama çıktı null'a katılınca üç çift (LCM-LoRA–Hyper-SD, PCM–Flash, Hyper-SD–Flash) üstünde değil; ama adaptörlerin top direction'ı layer'ın ortalama çıktısıyla yalnızca 0,08–0,14 cosine veriyor, yani o null onları tarif etmiyor. Üç style LoRA yöntemlerle 0,02–0,07 uyum veriyor: aktivasyon null'unun altında (3,1–7,3 standart sapma), yani bu null ilgisiz eğitilmiş LoRA'ların gösterdiğinden daha sert bir referans. **İşaretli bias cosine'i:** yöntemler arasında +0,22 ile +0,79 (layer'ların %87–99'unda aynı işaret; base model yolunda +0,15 ile +0,80), style LoRA ile yöntem arasında −0,02 ile +0,04 (%36–64, şans düzeyi). LCM-LoRA, TCD ve PCM içinde yanlış eşlenmiş layer kontrolü sıfır değil (+0,12 ile +0,26): uyumun bir kısmı layer'a bağlı değil. Birinci iddia "ayrı gruplar, akraba recipe'ler" diye yazılmalı; aileler arası ortak kısım küçük olan |
| 0.7 function düzeyinde sadakat | Bitti (6 Aralık): 100 caption, beş yöntem, tek seed, görüntü yok (bölüm 27). Plan 200 caption ve üç yöntem diyordu | **Kural tuttu** (adım başına sabit her adımda en az %70, random kontrol sıfıra yakın). Adaptörün kendi trajectory'sinde, adaptörün gördüğü girdiler verilince bias (layer ve adım başına tek vektör) adaptörün çıktı değişiminin dört adımda %91–96'sını, her adımda en az %87'sini açıklıyor (cosine 0,93–0,98, boyut 0,90–1,05). Ortalamalar COCO caption'larından okununca aynı; görüntü başına ortalamayla %93–98. Random yön −%8 ile −%3. Her adımda aynı olan layer başına tek sabit %71–86 (ilk adımda %45–64: orada boyutu adaptörün değişiminin yarısı); iki sabit %74–92; rank 1 dört yöntemde %96–99, Hyper-SD'de %85. Bias'ı çıkarılmış adaptör LCM-LoRA'da %9, diğer dördünde sıfırın altında (−%8 ile −%58: çıktıyı adaptörün tersine itiyor). İki parçanın değişimleri toplanınca LCM-LoRA ve TCD'de %98 ve %97, PCM'de %90, Hyper-SD'de %82, Flash'te %77: kalan, iki parçanın ağ içindeki etkileşimi. Çıktının kendisine eklenen sabit bir offset hiçbir şey açıklamıyor (−%2): bias ağın içinde sabit, çıktıda değil. Diğer dört yöntemin bias ortalaması doğru yöne itiyor (cosine 0,58–0,94) ama boyutu tutmuyor (%15–66); TCD'de aynı biçim PickScore'da adaptörün üstünde olduğu halde değişimin %15'ini açıklıyor: skor, iki biçimin aynı function olduğunu söylemiyor |
| 2.6 adım sayıları (küçük hali) | Bitti (6 Aralık): 200 caption, tek seed, üç yöntem (bölüm 28). Plan 1.000 caption ve dört yöntem diyordu; PCM'in 2-step dosyası bu makinede yok | **Kural tuttu** (2 adımda dört yöntemin üçünde en az %85): bias, okunduğu adım sayısında çalıştırılınca 2 adımda kazancın %103'ünü (LCM-LoRA), %98'ini (TCD) ve %92'sini (Hyper-SD) tutuyor; PCM ne verirse versin kural sağlanıyor. 8 adımda %100, %103 ve %97. Hyper-SD'nin 2 adımdaki kaybı rank 1'in kaybı (o da %92). Hyper-SD'nin 1-step adaptöründe bias %86 [83, 88], tam adaptörün 0,52 puan altında (rank 1 %91): tek adımda layer başına tek vektör var. Adımlar üzerinde ortalaması alınmış bias (iki sabit) 8 adımda LCM-LoRA ve Hyper-SD'de tam adaptörün 0,21 ve 0,14 puan üstünde. Bias'ı çıkarılmış rank 1 her adım sayısında −%8 ile +%4. Not: bu rank 1'in bias'ı, bütün rank'lerinki değil; ortalamalar 16 geliştirme prompt'undan |
| Plan dışı ek: guidance ile iki adaptör (çalışma 39) | Bitti (6 Aralık): 100 caption, tek seed (bölüm 29); 200 caption'a uzatma GPU'ya kaldı | LCM-LoRA ve PCM (smallcfg), 4 adım, guidance 1,5 ve 2 (kartlarının verdiği aralık; 8 evaluation). O ayarda okunan bias, adaptörün aynı ayardaki base'e göre kazancının %100, %100, %106 ve %122'sini tutuyor; guidance'sız okunan bias da orada %92–101 tutuyor (iki bias arasında cosine 0,98–0,99). Bias'ı çıkarılmış adaptör LCM-LoRA'da %2 ve %8, PCM'de %20 ve %26 (daha küçük bir kazancın payı; ortalamalar geliştirme prompt'larından, PCM'de kalanı olduğundan küçük gösteriyor). Guidance bu adaptörlere 4 adımda yaramıyor: guidance'sız hallerinin 0,18–0,75 puan altında, iki kat evaluation'la. Base model'in 8 evaluation'lık en iyi koluna göre LCM-LoRA +0,48 ve −0,10, PCM +0,80 ve +0,42 |
| Plan dışı ek: iki makine aynı skoru veriyor mu (çalışma 42; yeni görüntü yok) | Bitti (6 Aralık), saklı skor ve embedding'lerden (bölüm 30) | Aynı kollar, caption'lar ve seed'ler hem laptop'ta hem kiralık RTX 4090'da: 500 caption'da 25 kolun hiçbirinde PickScore farkı 0,003 puanı geçmiyor ve hiçbir aralık sıfırı dışlamıyor; SDXL ve iki fine-tune dahil dört 100 caption'lık sette en büyük fark 0,027 puan (127 aralığın 5'i sıfırı dışlıyor, şans düzeyi). İki makinenin görüntülerinin CLIP embedding'leri arasında cosine en az 0,99; aynı makinede iki noise seed'i 0,76–0,86. Yani laptop pilotları ile GPU koşuları karşılaştırılabilir ve caption bazında eşlenebilir |
| 0.8, 0.2'nin ölçümü; 1.1'in ikinci kademesi, 1.6, 1.10, 2.4, 2.5, 2.7'nin küçük halleri | Laptop'ta koşulmadı: kuyruk 6 Aralık'ta durduruldu (0.8'in eğitimi yarıda kaldı). Script'leri yazılı ve küçük geçişlerle denendi; GPU koşusunda yapılacak. 13 Aralık: işleri kuyrukta (yukarıdaki tablo), koşulmadı | |
| 0.3, 0.4 ve 0.9c'nin SPO kısmı | Script'leri yazıldı (çalışma 43, 48, 24; 9 Aralık); yeni adaptör dosyaları indirilmedi, GPU koşusunu bekliyor. 13 Aralık: işleri wait/01, wait/07, wait/15 ve wait/12, indirme onayını bekliyor | |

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
| arXiv 2611.39674 (29 Kasım 2026), One Offset, Many Models | 31 fine-tune edilmiş karar modelinde (dil modeli) aynı ayrıştırma: offset tek başına kazancın büyük kısmını veriyor ve gruplar arasında değiştirilebiliyor; offset çıkarılınca bir sürüm kazancının medyan %94'ünü koruyor, yani "sufficient, not necessary" (özetinden; 14 Aralık'ta arXiv sayfasından kontrol edildi) | En yakın deney tasarımı; 22 Kasım sınırından sonra yayımlandığı için concurrent. Bizim pilotlarda tersi görülüyor: bias'ı çıkarılmış few-step adaptör kazancın %2–19'unu tutuyor. Nesne, ölçü ve çıkarma biçimi farklı olduğundan iki sayı tek bir karşılaştırma değil; ama gereklilik bulgusunu bu makaleden ayıran şey tam olarak bu, ve çalışma 40'ın iki çıkarma kolu ile çalışma 24'ün LoRA aileleri karşılaştırmayı aynı ölçüye getirir |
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
yetmesi. Style LoRA'ları 6 Aralık'ta function testinden geçti (bölüm 24): sabit bias
style LoRA'nın etkisinin de çoğunu taşıyor (%70–108). Fark, bias çıkarılınca kalanda ve
bir derece farkı: style LoRA %17–38 tutuyor, few-step adaptör %3–12 (bias COCO
caption'larından okununca; guidance'lı, guidance'sız ve LCM-LoRA üstünde 4 adımda).

## Makalenin üç iddiası

Sekiz sayfa için üç iddia ve her birine tek belirleyici tablo önerilir. `RESULTS.md`'deki
32 bulgunun geri kalanı ek'e gider.

| İddia | Eldeki | Eksik (aşağıdaki deney numarası) |
|---|---|---|
| **1. Ayrı grupların few-step LoRA'ları kısmen aynı vektörü yazıyor** | Cosine 0,29–0,76 (SD 1.5), dört base model; leave-one-out adaptör (guided base'e göre yalnızca LCM ve TCD'de tam) | Anizotropiyi hesaba katan null yapıldı (0.5, bölüm 26): kural tutmadı; layer bazında yalnızca LCM-LoRA, TCD ve PCM null'un %99'luk diliminin üstünde, ağırlıklı ortalamada on çiftin hepsi üstünde. Kalan: seed tavanı (1.10, 2.7). "Bağımsız yöntemler" yerine "ayrı gruplar, akraba recipe'ler": LCM-LoRA, TCD, PCM ve Hyper-SD aynı 278 modülü ve rank 64'ü kullanıyor. Sonuçlar bu soydan olan ve olmayan çiftler için ayrı raporlanmalı; soy dışı adaptörler 1.9, 2.2 ve 2.5'te |
| **2. Layer başına sabit, kalite kazancı için yeterli; kurallar tutarsa gerekli** | Yeterlilik: 5.000 caption × 3 seed, dört yöntem | Gereklilik (1.1); önceden sabitlenmiş marj ve iki referans (0.1); PickScore dışı skorlar ve GenEval (1.8, 2.1); adaptörün çıktı değişiminin ne kadarını ürettiği (0.7); 4 dışındaki adım sayıları (2.6) |
| **3. Bu yalnızca guidance değil; ve LoRA ailelerine göre ne kadarının sabit olduğu** | Kısmi: guidance yönüyle cosine 0,20–0,61 (ilk adım); üç style LoRA function'da ayrıldı (bölüm 24): bias style LoRA'nın da çoğunu taşıyor; bias'sız kalan pay style LoRA'da %17–38, few-step adaptörde %3–12 (derece farkı, ayardan bağımsız) | Eşit evaluation'da baseline (1.2), guidance'ı dışarıda bırakan adaptörler (0.3, 1.3), guidance × adım ayrımı (1.4), özgüllük paneli (1.5), RL LoRA'larıyla aynı okuma (2.2) |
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
sonuç" sütunundaki eşikler hakem raporlarının önerileri; danışman bunları 10 Aralık'ta
onayladı ve tarihli hali [analiz planında](../docs/ANALYSIS_PLAN.md).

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

13 Aralık: FLUX.1-dev'in function pilotu bu koşuda yok. Tek bir RTX 4090 bu testler için
modeli taşıyamıyor; FLUX.1-dev yalnızca ağırlıklarıyla giriyor (çalışma 58, TLCM). YOSO
(çalışma 36, a/04) ve 38 block çıktısındaki kayma (çalışma 37, a/09) kuyrukta.

### Maliyet ve bırakma sırası

Hesaplama yaklaşık 115–150 GPU saat (2.3 hariç). Faturalanan süre daha yüksek, tekrarlarla
birlikte yaklaşık 180–210 GPU saat: pod iki kartı boşta da saat başı faturalıyor. Son koşunun
fiyatıyla (82 GPU saat 73 dolar) yaklaşık 160–190 dolar. Kuyruk boşalınca pod durdurulur,
volume saklanır.

**13 Aralık: koşuya eklenen deneylerin GPU saati.** İlk koşunun hızlarından
hesaplandı, skorlama dahil; 1,5 kata kadar sapabilir. Zorunlu 14,6 (COCO'dan okunan kalan
ortalamaları 0,5, görüntü okumaları 0,3, renk null'u 0,8, base sampler'lar 2,5, ayrılmış
caption'larda bias kolları 7,5, guidance ve zaman 3,0); sıradaki 7,6 (bias geometrisi 2,8,
resample 1,5, LoRA havuzu 0,3, SD3 split 3,0); seçmeli listeden alınanlar rank merdiveni
3,0 ve text embedding kayması 1,5; mevcut işlerdeki değişiklikler yaklaşık 4,5; GenEval
seed'leri yaklaşık 3,5. Seçmeli listenin kalan üç deneyi de 13 Aralık'ta bekleyen iş
olarak eklendi, yaklaşık 7 saat: tam student'lar 2, yerleştirilmiş sabitli teacher'lar
2,5, bias'ın fine-tune'larda okunması 2,5. Bütün kuyruk böylece yaklaşık 170–210 GPU saat.

Fizibilite kontrolünün vardığı sonuç: GPU bütçesi ve takvim yetiyor, yetmeyen tek
öğrencinin mühendislik zamanı (yaklaşık on iki yeni script, ikinci bir yazılım ortamı,
yeni ve lisanslı bir base model). Bu yüzden sıradakiler şu sırayla yapılır, zamanın
bittiği yerde durulur: 1.6, 1.9, 0.7, 2.6, 1.10 ve 2.7, 2.5, 0.4 ile 1.7 ve 2.2, 2.4,
0.2'nin ölçümü, 1.7'deki gradyanlar. Hiç bırakılmayacaklar: 0.1, 1.1'in gereklilik kolları, 1.2, 1.3'ün
SD 1.5 kısmı, 1.4'ün üç hücresi, public LoRA'larla 1.5, ve 2.1 (en az iki yeni skor ve
GenEval ile). Sonuçlar 5 Ocak'ta dondurulur; o tarihten sonra yeni görüntü üretilmez.

## Koşulardan önce yazılıp tarihlenecekler

`RESULTS.md`, 5.000 caption'lık koşunun eşiklerinin geç önerildiğini ve zamanında
onaylanmadığını kaydediyor. Aynı şeyin tekrarlanmaması için aşağıdakiler danışmanla
tek bir dosyada toplandı: [analiz planı](../docs/ANALYSIS_PLAN.md), 10 Aralık 2026.
Marj 0,1 (0,2 yalnızca duyarlılık okuması), birincil biçim iki sabitli biçim. Aşağıdaki
liste o dosyanın kaynağıdır; ikisi ayrışırsa analiz planı geçerlidir.

10 Aralık'ta kararlaştırılanlar: PickScore; caption'lar üzerinde %95'lik bootstrap
aralığı; karar veren marj 0,1, 0,2 yalnızca duyarlılık okuması; test edilen biçim iki
sabitli `const2`; beş yöntemin en az dördü; 5.000–9.999 arası ayrılmış caption'ları
yalnızca çalışma 45 ve bir kez kullanır. "Added on 12 December 2026" bölümü o görüşmeden
sonra ve commit'ten önce yazıldı. İçinde: yeni çalışmaların kuralları (53–59, çalışma
20'nin split'i, çalışma 35'in rank merdiveni); 0.9a kuralı çalışma 40'ın kalanında okunur
(ortalamalar COCO öğeleri 10.000–10.063'ten; daha sıkı okuma), 0.9b çalışma 53'ün
kollarına karşı da; ikincil okumalar (ayrılmış caption'larda ve fotoğraf dışı prompt'larda
bias tek başına ve bias'sız kalan, GenEval'da bias tek başına ve pass@k); ve
`s52_rules.py`'nin kararı nasıl yazdırdığı (main track'e karşı üç bayrak, fiil, "are"nin
kullanılıp kullanılamayacağı, "Sonuca göre çerçeve"nin satırları). "Added on 13 December
2026" bölümü 12 Aralık bölümü commit'lendikten sonra ve koşudan önce yazıldı: üç seçmeli
çalışmanın (60–62) kuralları; önceki hiçbir kuralı değiştirmiyor. 29 Kasım koşusunun
eşikleri "önerildi, onaylanmadı" olarak kalıyor; analiz planı bunu değiştirmiyor.

Aşağıdaki liste 4 Aralık'taki öneriler olarak duruyor. Bu plandaki eşiklerle analiz planı
birkaç yerde ayrışıyor ve her yerde analiz planı geçerli: marj seçildi (0,1); gereklilik
bandı çalışma 40'ın kalanında ve beş yöntemin dördünde okunuyor (en büyük ikinci pay
fiili belirliyor); 1.2 çalışma 23 ile 53'ün daha iyi koluna karşı okunuyor; 1.5 geçti ya
da kaldı diye değil, LoRA ailesine göre raporlanan bir okuma; 2.2'de RL LoRA'sının sınırı
en çok %80. Yukarıdaki deney tablolarının "İkna eden sonuç" sütunları için de aynısı.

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
| Tam few-step student'lar da ortalama kaymalarından ibaret (çalışma 60, iki student'ta da) | İddia yalnızca LoRA'lar için değil, few-step distillation için yazılır; "LoRAs" başlıktan çıkabilir. LoRA'ya özgü çıkarsa "LoRAs" kalır, çalışma 60'ın sayısıyla |
| Ayrıştırma, değişiminin ortalaması olmayan bir teacher'da da bias buluyor (çalışma 61, c) | c'nin payı her bias payının yanında taban olarak verilir |
| Bias checkpoint'e ait (çalışma 62) | Bias her fine-tune'da yeniden okunur; fine-tune'lara taşınma bias'ın değil adaptörün özelliği olarak yazılır |

`scripts/study/s52_rules.py`, kural tablosundan sonra bu tablonun koşulları sayılarla
sağlanan satırlarını, her birini sağlayan sayılarla birlikte yazdırır; ayrıca main
track'e karşı sayılan üç sonucu bayrak olarak, guidance okumasını, fiili ve "are"nin
kullanılıp kullanılamayacağını. Çalışması koşmamış bir bayrak "belirsiz" kalır ve onu
koşacak iş adıyla yazılır. Script yalnızca yazdırır; kararı yazar ve danışman verir.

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
  olarak yazılır. 13 Aralık: iki SDXL student'ında seçmeli çalışma 60 olarak geri alındı;
  sonucu "Sonuca göre çerçeve"de başlığın kelimesini belirliyor.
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

13 Aralık notu: tablo 4 Aralık'taki haliyle. İki pod koşusu yerine tek bir GPU koşusu
hazırlandı (`queue_dec`); 13 Aralık'ta o koşu başlamadı. Kuyruğu hazır; makinenin
kiralanmasını ve yazarın indirme onaylarını bekliyor.

19 Aralık notu: o koşu 14–19 Aralık'ta yapıldı ve bitti. Tablodaki tarihler buna göre
henüz güncellenmedi.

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
- **Koşudan önceki onaylar** (13 Aralık): `fetch.py`'nin listelediği indirmeler (LoRA
  havuzunun 29 dosyası, dosya dosya ve lisans lisans; DreamBooth'un 11 fotoğrafı; fotoğraf
  dışı prompt'lar; guidance'ı dışarıda bırakan ikiz adaptörler; SD3 Medium'un T5'i;
  GenEval), SD3.5 Medium'un lisansı ve adaptör listesi, ve ayrılmış caption'lara dokunan
  iş (wait/06) için analiz planının commit'i.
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
   Aralık'ta yukarıdaki ölçütlerle verilsin. 13 Aralık: analiz planı main track'e karşı
   sayılan üç sonucu sabitledi; karar GPU koşusunun sonuçlarından sonra verilir ve o koşu
   henüz başlamadı. 19 Aralık: koşu 14–19 Aralık'ta yapıldı; karar sonuçlar okunduktan
   sonra verilecek.
2. Çalışma başlığı "suffices" mi olsun, yoksa "biases in disguise" mı kalsın? Hakem
   rolündeki beş okuyucunun hiçbiri ikincisini bugünkü kanıtla kabul etmiyor.
3. Pod bütçesi (yaklaşık 160–190 dolar) uygun mu, ve eski volume duruyor mu?
4. Marj, birincil indirgenmiş biçim ve karar bantları: 10 Aralık'ta danışmanla
   kararlaştırıldı (marj 0,1; iki sabitli biçim;
   [analiz planı](../docs/ANALYSIS_PLAN.md)). Bölüm 7'nin 29 Kasım eşikleri zamanında
   onaylanmamış olarak kayıtlı kalıyor.
5. 3 ve 4 Aralık'taki kontroller (çeşitlilik, mekanizma, iki referans) düzgün script'lerle
   bölüm 19–21 olarak `RESULTS.md`'ye eklenecek mi? Faz 0 bunu zaten gerektiriyor.
6. SD3.5 Medium lisansı Hugging Face'te kabul edilecek mi? 2.2 ve 1.7 buna bağlı; kabul
   edilmezse transformer kanıtı SD3 Medium'a (1.3, 1.9) dayanır.
7. **Bir pay neye bölünür?** (14 Aralık; ayrılmış caption'lardan önce danışmanla.) Analiz
   planı her yöntem için tek referans diyor: 4 DDIM adımında base model. Çalışmalar ise
   yöntemin kendi sampler'ındaki base model'e bölüyor ve planda anılan pilot sayıları
   (%0–12, %2–19) böyle hesaplandı. Fark LCM-LoRA, TCD ve Flash Diffusion'da: bias'sız
   kalan kendi sampler'ına göre %2, %8, %2; DDIM'e göre −%32, −%7, −%29. "En çok" diyen
   bir kural için kendi sampler'ı, "en az" diyen için DDIM daha sıkı okuma. Öneri: her
   pay kuralı iki referansta da okunsun ve ikisinde de tutsun; ya da plan, pilotların
   hesaplandığı referansa göre netleştirilsin ve diğeri yanında yazılsın. Ana testin
   PickScore marjları bundan etkilenmiyor.
8. **Kural 2.1'in görüntü kümesi kısmı.** (14 Aralık.) "Seed uzaklığının 1,5 katı"
   ölçüsü, CMMD tahmincisi aynı dağılımın iki örneği arasında sıfır etrafında saçıldığı
   ve negatif olabildiği için 5.000 caption'da sabit bir büyüklük vermiyor. Kod artık
   pozitif olmayan bir seed uzaklığında "indeterminate" diyor. Seçenekler: (a) ölçü
   caption başına görüntü uzaklığına çevrilsin (formun görüntüsü ile tam adaptörünki
   arasındaki uzaklık, aynı adaptörün iki seed'i arasındakinin en çok 1,5 katı; çalışma
   59'un ölçüsü); (b) bu kısım karar kuralından çıkarılıp betimleyici olarak raporlansın,
   çünkü özet zaten "aynı görüntüler değil" diyor. Hangisi seçilirse seçilsin, planın
   "Deviations" bölümüne tarihli olarak yazılır.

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
