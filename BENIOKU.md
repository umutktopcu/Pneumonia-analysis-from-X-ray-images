# Çocuklarda Göğüs Röntgeninden Pnömoni Tespiti

**MAT 416 Görsel Veri Analizine Giriş — 2026–27 Güz Dönemi Projesi**
İstanbul Teknik Üniversitesi, Matematik Mühendisliği Bölümü
Hazırlayanlar: Umut Kaan Topçu, Şeyma Nur Dinsever, Berru Erda

Bu klasör proje raporunu, tüm kaynak kodu, üretilen sonuçları ve final modeli içerir.
Ayrıntılı anlatım `MTH416_Pnomoni_Raporu.pdf` dosyasındadır.

## Klasör içeriği

| Yol | İçerik |
| --- | --- |
| `MTH416_Pnomoni_Raporu.pdf` | Proje raporu |
| `DECISIONS.md` | Karar kaydı (D1–D16): her kararın gerekçesi, reddedilen seçenekler ve ölçümler (İngilizce çalışma notu) |
| `requirements.txt` | Kullanılan Python paketleri ve sürümleri |
| `src/` | Her aşama için bir betik ve ortak modüller (`preprocessing.py`, `dataset.py`, `models.py`, `metrics.py`, `train.py`) |
| `outputs/` | Raporda kullanılan tüm tablolar, şekiller ve model tahminleri (`outputs/runs/<model>/predictions.csv`) |
| `checkpoints/efficientnet_b0_ft.pt` | Final model: ImageNet ön eğitimli, ince ayarlı EfficientNet-B0 ağırlıkları |

Ham veri seti boyutu nedeniyle eklenmemiştir.

## Final model

Final model, test sonuçları görülmeden konan doğrulama kuralıyla seçilen ince ayarlı **EfficientNet-B0**'dır. Karar eşiği de yalnızca doğrulama setinde seçildi (doğrulama duyarlılığı ≥ %95). Resmî 624 görüntülük test setinde:

- ROC-AUC 0,936 (%95 güven aralığı 0,912–0,958)
- Duyarlılık 0,962, özgüllük 0,825, doğruluk 0,910
- 390 pnömoniden 15'i kaçırıldı, 234 normalden 41'ine yanlış alarm verildi

İnce ayarlı ResNet-18 (CLAHE'li ve CLAHE'siz) ve DenseNet-121 testte daha iyi sonuç verdi (AUC 0,971–0,981), ancak doğrulama seti bu farkı göremedi. Bu modeller yalnızca karşılaştırma olarak raporlanmıştır (rapor Bölüm 6).

Eğitim amaçlı bir projedir; tıbbi tanı aracı değildir.

## Çalıştırma

Python 3.14 ile test edilmiştir. Proje klasöründe:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Hızlı deneme: herhangi bir röntgeni sınıflandırma

Yalnızca final model ve `outputs/` gerekir; ham veri gerekmez.

```bash
python src/predict.py goruntu1.jpeg goruntu2.jpeg
```

Her görüntü için pnömoni olasılığı ve karar ekrana yazılır. Girdi görüntüsü ile Grad-CAM ısı haritası `outputs/predict/` klasörüne kaydedilir. Teste ait örnek çıktılar bu klasörde bulunmaktadır.

### Tüm deneyleri yeniden üretme

Veri seti: Kermany vd. (2018), "Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification", Mendeley Data (CC BY 4.0). Yaygın olarak "Chest X-Ray Images (Pneumonia)" adıyla dağıtılan sürümü kullanıldı. Arşiv, `data/chest_xray/{train,val,test}` klasörleri oluşacak şekilde açılmalıdır.

Betikler proje kök dizininden şu sırayla çalıştırılır:

```bash
python src/01_explore_dataset.py          # 1. veri denetimi
python src/02_make_splits.py              # 2. hasta düzeyinde, sızıntısız bölme
python src/03a_resize_study.py            # 3. yeniden boyutlandırma stratejileri
python src/03_preprocess.py               #    224x224 önbellek (--clahe: CLAHE ablasyonu)
python src/03b_clahe_study.py             #    CLAHE etkisi
python src/03c_check_dataset.py           #    Dataset kontrolleri
python src/04a_pixel_free_baselines.py    # 4. çoğunluk ve görüntü-boyutu taban çizgileri
python src/04c_near_duplicates.py         #    bölmeler arası benzer görüntü kontrolü
# 5. eğitim (ön eğitimli modeller Kaggle T4 GPU'da --num-workers 4 ile eğitildi)
python src/train.py --run-name smallcnn_noweight
python src/train.py --run-name smallcnn_posweight --pos-weight auto
python src/train.py --run-name resnet18_frozen --model resnet18 --freeze-backbone --lr 1e-3 --scheduler cosine --epochs 15
python src/train.py --run-name resnet18_ft --model resnet18 --lr 1e-4 --scheduler cosine --epochs 15
python src/train.py --run-name resnet18_ft_clahe --model resnet18 --variant sq224_clahe --lr 1e-4 --scheduler cosine --epochs 15
python src/train.py --run-name densenet121_ft --model densenet121 --lr 1e-4 --scheduler cosine --epochs 15
python src/train.py --run-name efficientnet_b0_ft --model efficientnet_b0 --lr 1e-4 --scheduler cosine --epochs 15   # final model
python src/05_compare_runs.py             # 5. bootstrap güven aralıklarıyla karşılaştırma
python src/06_evaluation.py               # 6. eşleştirilmiş testler, eşik kuralları, hata örtüşmesi
python src/07_gradcam.py                  # 7. Grad-CAM (checkpoints/ gerekir)
python src/07a_kv_labels.py               #    KV etiketi dedektörü
python src/07b_kv_intervention.py         #    siyah kutu müdahalesi
python src/08a_kv_train_review.py         # 8. KV denetimi (görsel kontrol sayfaları)
python src/08b_interp_study.py            #    enterpolasyon karşılaştırması
python src/08c_extra_metrics.py           #    Wilson aralıkları, kalibrasyon, alt tipler
python src/08d_interventions.py           #    temiz müdahaleler (checkpoints/ gerekir)
python src/08e_seed_summary.py            #    seed tekrarı özeti (yalnızca seed 42 çalıştırıldı; bkz. not)
python src/08f_literature_comparison.py   #    literatürle karşılaştırma tablosu (Tablo 7.1)
```

Final model (`efficientnet_b0_ft`) ve diğer modeller (`resnet18_frozen`, `resnet18_ft_clahe`, `densenet121_ft`) aynı `train.py` ile eğitilir; kullanılan ayarlar `outputs/runs/<model>/config.json` dosyalarındadır. Ön eğitimli modeller bir T4 GPU'da eğitildi. Teslim paketinde yalnızca final modelin ağırlıkları vardır; diğer modellerin tahminleri `outputs/runs/` altında bulunur. 07 ve 08d betikleri bu yüzden yalnızca tüm ağırlıklar yeniden üretildiğinde çalışır.

Not: `08e_seed_summary.py` eğitim rastgeleliğini ölçmek için hazırlandı, ancak ek seed'ler (1 ve 2) zaman nedeniyle eğitilmedi; `outputs/08_review/seed_*.csv` dosyaları yalnızca seed 42 çalıştırmalarını içerir. Bu sınırlama raporun 8. bölümünde belirtilmiştir.
