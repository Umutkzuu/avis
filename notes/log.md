# Günlük

## 2026-12-14
- Proje sıfırdan başlatıldı (önceki Turkish-Quantum-PEFT GitHub'da arşivde).
- Olay şeması (`events/schema.py`): ENTER, EXIT, STATE, RAPID_DESCENT, IMMOBILE, PERSON_NEAR, CRITICAL_OBJECT, CAMERA_HEALTH. Kararlar: NORMAL / CHECK / ESCALATE / CRITICAL.
- 7 ortam profili (`configs/environments/`), 11 senaryo. Etiket gizli senaryodan gelir, gürültülü akıştan değil.
- Kural baseline test doğruluğu %89,6. En zayıf: repetitive_movement 0,79, walk_through 0,80, lie_rest 0,81 (yanlış alarmlar).
- Kamera: Mac dahili kamerası (Handycam kullanılmayacak).
