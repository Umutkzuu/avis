# Günlük

## 2026-12-14
- Proje sıfırdan başlatıldı (önceki Turkish-Quantum-PEFT GitHub'da arşivde).
- Olay şeması (`events/schema.py`): ENTER, EXIT, STATE, RAPID_DESCENT, IMMOBILE, PERSON_NEAR, CRITICAL_OBJECT, CAMERA_HEALTH. Kararlar: NORMAL / CHECK / ESCALATE / CRITICAL.
- 7 ortam profili (`configs/environments/`), 11 senaryo. Etiket gizli senaryodan gelir, gürültülü akıştan değil.
- Kural baseline test doğruluğu %89,6. En zayıf: repetitive_movement 0,79, walk_through 0,80, lie_rest 0,81 (yanlış alarmlar).
- Kamera: Mac dahili kamerası (Handycam kullanılmayacak).

## 2026-12-14 (akşam) — Model 2 girdisi ve değerlendirme
- `llm/prompt.py`: olay akışı → Türkçe metin; hedef JSON {decision, track, reason, report}. Referans raporlar yalnızca gözlenen olaylardan üretiliyor (testle doğrulandı: rapordaki her sayı girdide var).
- `eval/metrics.py`: accuracy, macro-F1, yanlış alarm oranı, kaçırılan ciddi olay oranı, eksik yükseltme oranı, geçersiz çıktı oranı.
- Kural motoru (test, n=500): acc 0,896 · macro-F1 0,886 · yanlış alarm 0,159 · kaçırılan ciddi 0,000.
- `notebooks/02_bilge_baseline.ipynb`: Bilge-9B-Base sıfır atış ve 4-atış (seçenek olasılığı ile puanlama), Colab T4, fp16.

## 2026-12-14 — Notebook 02 sonuçları (Colab T4, fp16, n=200 test)
| Model | acc | macro-F1 | yanlış alarm | kaçırılan ciddi | s/örnek |
|---|---|---|---|---|---|
| Kural motoru | 0,915 | 0,905 | 0,133 | 0,000 | — |
| Bilge-9B sıfır atış | 0,160 | 0,076 | 1,000 | 0,000 | 1,55 |
| Bilge-9B 4-atış | 0,535 | 0,235 | 0,029 | 0,804 | 3,89 |
- Sıfır atış: her şeye ESCALATE (önyargı). 4-atış: neredeyse her şeye NORMAL; düşmelerin %80'ini kaçırıyor.
- Serbest üretim: 6/6 geçersiz JSON; base model talimat formatını izleyemiyor.
- Sonuç: eğitimsiz Bilge-9B-Base Model 2 olarak kullanılamaz → QLoRA SFT gerekli (notebook 03).

## 2026-12-14 — Eğitim altyapısı
- `train/sft.py` (YAML config, cevap-dışı token maskeleme, LoRA/QLoRA), `train/evaluate.py`, `llm/score.py`, `eval/faithfulness.py`.
- Configs: debug_l4 (L4, 300 örnek), qlora_nf4, lora_bf16 (G4). Adaptörler HF'de özel repo `umutkzu/avis-model2/<run>`.
- 16 test. Bütçe (Google AI Pro, 200 CU/ay): L4 ~1,94 CU/sa, G4 ~10 CU/sa; plan ≈ 76 CU.
