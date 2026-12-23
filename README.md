# Kalabalıkta İnsan Tespiti: RetinaNet (CNN) ve Deformable DETR (Transformer) — CrowdHuman

> **Demo videosu:** https://youtu.be/DX2hIoswVSg  
> **Kaggle notebook'ları:** [E1 (RetinaNet, temel)](https://www.kaggle.com/code/abdlhamidsulucan/notebook937d8233e0) · [E2 (Deformable DETR)](https://www.kaggle.com/code/abdlhamidsulucan/notebook97ce896015) · [E3 (RetinaNet, önerilen)](https://www.kaggle.com/code/abdlhamidsulucan/notebook46c06e120a)

## Araştırma sorusu
Kalabalık sahnelerde (CrowdHuman), NMS kullanmayan Deformable DETR, NMS'e dayanan RetinaNet'e göre
örtüşen insanları daha az mı kaçırır? Kalabalığa duyarlı bir RetinaNet (yok-say bölgesi duyarlı eğitim + Soft-NMS)
bu farkı kapatabilir mi? **Ana metrik:** mAP50 (↑). **Yardımcı:** mAP50-95 (↑), AR300 (↑), çıkarım süresi (ms, ↓), GPU belleği (MB, ↓).

## Sonuçlar
CrowdHuman resmî val kümesi (4.370 görüntü, eğitimde ve eşik seçiminde kullanılmadı), tek çalıştırma, tohum 42, Tesla T4.

| Yapılandırma | mAP50 | mAP50-95 | AR300 | Süre (ms, batch 1) |
|---|---|---|---|---|
| E1 Temel: RetinaNet + NMS 0,5 | 78,4 | 42,3 | 51,5 | 130,9 |
| E2 Alternatif: Deformable DETR (NMS yok, 4 epoch) | 79,4 | **48,2** | **62,2** | 189,9 |
| E3 Önerilen: RetinaNet + yok-say duyarlı kayıp + Soft-NMS | **82,4** | 46,1 | 60,7 | 139,5 + 87,4 (Soft-NMS, CPU) |
| A1: E3 − Soft-NMS | 79,6 | 43,0 | 51,7 | |
| A2: E1 + Soft-NMS | 81,7 | 45,9 | 60,7 | |

E2 süre sınırı nedeniyle planlanan 6 yerine 4 epoch eğitilmiştir. Zorlu koşul ve hata türü sayıları `results/04_hata/` içindedir.

## Klasör düzeni
| Klasör | İçerik |
|---|---|
| `notebooks/` | `01_veri_hazirlama`, `02_retinanet` (E1 ve E3), `03_deformable_detr` (E2), `04_hata_analizi` — Kaggle'da sırayla çalışır |
| `src/ortak.py` | Notebook'larda ortak kullanılan yardımcı kod (veri, ayrım, değerlendirme, NMS/Soft-NMS) |
| `configs/deneyler.yaml` | Tüm deney yapılandırmaları ve sabit tutulan koşullar |
| `environment/` | `requirements.txt`; her çalıştırmanın kesin sürümleri `experiments/*/ortam.json` içinde |
| `experiments/` | E1, E2, E3 eğitim kayıtları (`egitim_log.csv`), eğitim eğrileri, doğrulamadaki NMS / Soft-NMS taramaları, ortam kayıtları |
| `results/` | `sonuclar.csv`, maliyet, grafikler, ayrım manifesti, 24 hata örneğinin tablosu |
| `report/` | Rapor hakkında not |
| `demo/` | Gösterim notebook'u (video bağlantısı yukarıda) |
| `weights/` | Ağırlık indirme yönergesi |

**Hangi sonuç klasörü geçerli?** Raporlanan sayılar `results/E1_v2`, `results/E2` ve `results/E3_v2` içindedir.
`results/E1` ve `results/E3` ilk ölçümdür: NMS öncesi aday sayısı 1000 ile sınırlıydı. Sınır 5000'e çıkarılıp aynı
ağırlıklarla yeniden ölçüldü; ilk ölçüm şeffaflık için saklanmıştır.

## Veri edinme
CrowdHuman (Shao vd., 2018), yalnızca ticari olmayan araştırma/eğitim amaçlı. Notebook'lar veriyi
Hugging Face'teki kopyasından (`ShantyCam/crowdhuman`) otomatik indirir; ya da Kaggle'da veri setini
"Add Input" ile ekleyebilir veya `CH_SOURCE` ortam değişkeniyle yerel bir klasörü gösterebilirsiniz.
Görüntüler lisans gereği bu depoda paylaşılmaz; ayrım `results/01_veri/ayrim_manifesti.csv` ile verilir.
Hata örneklerinin görselleri de bu yüzden yoktur; `04_hata_analizi` onları yeniden üretir.

## Kurulum
**Kaggle (önerilen):** Ek kurulum gerekmez, paketler hazır gelir. Deneyler Python 3.13, PyTorch 2.11.0 + CUDA 13.0,
torchvision 0.26.0, transformers 5.20.2, Linux ve Tesla T4 (14,6 GB) ile yapıldı; tam kayıt `experiments/*/ortam.json` içinde.

**Yerel bilgisayar:**
```bash
git clone https://github.com/hamitsulucan2005190-web/kalabalikta-insan-tespiti.git
cd kalabalikta-insan-tespiti
python3 -m venv .venv && source .venv/bin/activate
pip install -r environment/requirements.txt jupyter
```

## Küçük örnekte çıkarım
`demo/05_demo.ipynb` eğitilmiş üç modeli birkaç test fotoğrafında çalıştırır; eğitim gerekmez (adımlar aşağıda, *Demo* bölümünde).

## Çalıştırma (Kaggle)
1. Notebook'u içe aktarın (*File → Import Notebook*), *Internet: On*.
2. `01_veri_hazirlama` (GPU gerekmez) → `02_retinanet` (`DENEY="E1"`, sonra `"E3"`) → `03_deformable_detr` → `04_hata_analizi` (önceki çıktılar *Add Input* ile eklenir). GPU: P100 veya T4.
3. *Save Version → Save & Run All*. Her notebook sonuçlarını `/kaggle/working` altına ve `*_sonuclar.zip` dosyasına yazar.

4. Eğitilmiş ağırlıkları yeniden ölçmek için (eğitimsiz) `02_retinanet` ilk hücresinde `SADECE_DEGERLENDIR = True` yapın ve
   `en_iyi.pth` içeren notebook çıktısını *Add Input* ile ekleyin. `E1_v2` ve `E3_v2` sonuçları böyle üretildi.

Kod testi (GPU'suz, CrowdHuman biçiminde küçük bir veri klasörüyle; 01, 02 ve 03 için):
`CH_SMOKE=1 CH_SOURCE=<klasör> jupyter nbconvert --to notebook --execute notebooks/01_veri_hazirlama.ipynb --output-dir calisma`

## Tekrarlanabilirlik
Tohum 42; veri ayrımı önek bazında katmanlı rastgele ve deterministik (her notebook ayrımın parmak izini yazdırır).
Sabit kişisel dosya yolu yoktur. GPU üzerinde cuDNN kaynaklı küçük sayısal farklar olabilir.

## Kaynak ve yapay zekâ beyanı
Bu projenin büyük bölümünü yapay zekâ aracı Claude (Anthropic) hazırlamıştır: notebook kodları, deney tasarımı, hata analizi
ve `hata_ornekleri.csv` içindeki `ogrenci_yorumu` sütununun taslakları, rapor metni ve bu README.
Öğrenci notebook'ları Kaggle'da çalıştırmış, çıktıları ve tahmin görsellerini inceleyerek sonuçları kontrol etmiş ve hata yorumlarını onaylamıştır.

Dış kaynaklar: torchvision RetinaNet, Hugging Face Transformers Deformable DETR, pycocotools.

## Demo
Demo videosu (girdi yükleme → model çıkarımı → sonucun yorumu; başarılı ve başarısız örnekler): https://youtu.be/DX2hIoswVSg  
Demo kodu: `demo/05_demo.ipynb`. E1, E2 ve E3 notebook çıktıları *Add Input* ile eklenir, *Internet: On* ve GPU seçilir, *Run all* denir.
