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
