# AVIS — Adaptive Visual Intelligence System

Kamera görüntüsünü yerelde işleyip **bakım merkezlerinde düşme, yerde kalma ve müdahale edilmeyen acil durumları** tespit eden, gördüğünü Türkçe raporlayan çift modelli bir güvenlik sistemi.

```
Kamera → Model 1: Algı (poz + takip + durum makinesi)
           ├─ Kritik olay ─────────────→ DOĞRUDAN ALARM   (kural, LLM beklenmez)
           └─ Semantik olay akışı (JSON) → Model 2: Muhakeme (Bilge-9B, QLoRA)
                                             + ortam profili
                                             → karar + öncelik + Türkçe rapor
```

## Durum
| Aşama | Durum |
|---|---|
| 1. Olay şeması + simülatör + kural baseline | ✅ |
| 2a. Model 2 girdisi + değerlendirme metrikleri | ✅ |
| 2b. Bilge-9B sıfır/az atış baseline (notebook 02) | ✅ eğitimsiz model yetersiz |
| 2c. Bilge-9B LoRA / QLoRA eğitimi (notebook 03) | ⏳ |
| 3. Değerlendirme altyapısı | ⏳ |
| 4. Model 1: Mac kamerası → semantik olaylar | ⏳ |
| 5. Entegrasyon: FastAPI + panel, tamamen yerel | ⏳ |

## Hızlı başlangıç
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python scripts/make_dataset.py --out "$AVIS_DATA/events" --n 5000
```
`AVIS_DATA` büyük dosyaların (veri, video, model) durduğu klasördür: `/Volumes/Umut_SSD/AVIS-data`.

## İlk sonuç
Gürültülü olay akışında kural tabanlı karar motoru **%89,6** doğrulukta (test, n=500). Hataların çoğu kısa süreli yanlış "yerde yatıyor" algılarından ve düşük güvenli nesne tespitlerinden geliyor: Model 2'nin düzeltmesi gereken tam olarak bu.

## Kapsam ve ilkeler
- Yüz tanıma ve kimlik tespiti yok; görüntü cihazdan çıkmaz.
- Sistem kimseyi suçlamaz, gözlemi raporlar ve insan incelemesini başlatır.
- Kritik alarmlar hiçbir zaman dil modeline bağlı değildir.
- Bu bir araştırma prototipidir; gerçek bir kurumda kullanım uzman, kurum izni ve etik onay gerektirir.
