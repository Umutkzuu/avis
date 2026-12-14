"""Turn a semantic event stream into Turkish text for Model 2, and build training targets.

Model 2 sees: the environment profile + the observed event stream (never the hidden scenario).
It answers with one JSON object:
    {"decision": "NORMAL|CHECK|ESCALATE|CRITICAL", "track": 1, "reason": "...", "report": "<Türkçe>"}
"""
from __future__ import annotations

import json

from avis.events.schema import Decision, EventType as E, Sample, SemanticEvent
from avis.sim.simulator import Environment

POSTURE_TR = {"standing": "ayakta", "sitting": "oturuyor", "lying": "yatıyor", "unknown": "belirsiz"}
SURFACE_TR = {"floor": "zemin", "bed": "yatak", "chair": "sandalye", "wheelchair": "tekerlekli sandalye",
              "mat": "minder", "unknown": "belirsiz"}
OBJECT_TR = {"weapon": "silaha benzer nesne", "knife": "bıçak", "fire": "ateş/duman", "blocked": "engellendi"}

SYSTEM_TR = (
    "Sen bir güvenlik kamerası sisteminin muhakeme modülüsün. Görüntü görmezsin; algı modülünün "
    "ürettiği olay akışını ve kameranın bulunduğu ortamın profilini okursun. Algı modülü hata yapabilir: "
    "düşük güvenli ve hemen geri dönen algılar gürültü olabilir. Görevin, bu ortamda gördüklerinin normal "
    "olup olmadığına karar vermek.\n"
    "Kararlar: NORMAL (bir şey yapma), CHECK (görevli personel kontrol etsin), "
    "ESCALATE (yardım gözlenmedi, üst sorumluya bildir), CRITICAL (kritik nesne/kamera dışı acil durum).\n"
    "Kimseyi suçlama; yalnızca gözlemi raporla. Olay akışında olmayan hiçbir şeyi rapora yazma.\n"
    "Cevabın yalnızca tek bir JSON nesnesi olsun: "
    '{"decision": ..., "track": ..., "reason": ..., "report": ...}'
)


def describe_environment(env: Environment) -> str:
    rest = ", ".join(SURFACE_TR[s] for s in env.rest_surfaces) or "yok"
    crit = ", ".join(OBJECT_TR.get(o, o) for o in env.critical_objects)
    return (f"Ortam: {env.name_tr} ({env.id})\n"
            f"- Yatmanın olağan olduğu yüzeyler: {rest}\n"
            f"- Yardım gözlenmezse üst bildirime kadar süre: {env.escalate_after_s:.0f} sn\n"
            f"- Kritik nesneler: {crit}")


def describe_event(e: SemanticEvent) -> str:
    who = f"Kişi#{e.track}" if e.track is not None else "Sahne"
    if e.type == E.ENTER:
        what = "ortama girdi"
    elif e.type == E.EXIT:
        what = "ortamdan çıktı"
    elif e.type == E.STATE:
        what = f"durum: {POSTURE_TR[e.posture.value]} ({SURFACE_TR[e.surface.value]})"
    elif e.type == E.RAPID_DESCENT:
        what = "ani aşağı yönlü hareket (düşme benzeri)"
    elif e.type == E.IMMOBILE:
        what = f"{e.duration_s:.0f} sn'dir hareketsiz"
    elif e.type == E.PERSON_NEAR:
        what = f"yanına Kişi#{e.other_track} geldi"
    elif e.type == E.CRITICAL_OBJECT:
        what = f"kritik nesne: {OBJECT_TR.get(e.object_class, e.object_class)}"
    elif e.type == E.CAMERA_HEALTH:
        what = f"kamera: {OBJECT_TR.get(e.object_class, e.object_class)}"
    else:
        what = e.type.value
    return f"[{e.t:5.1f} sn] {who}: {what} (güven {e.conf:.2f})"


def render_input(sample: Sample, env: Environment) -> str:
    lines = [describe_environment(env), "",
             f"Kamera: {sample.camera_id} · Pencere: {sample.window_s:.0f} sn", "Olay akışı:"]
    lines += [describe_event(e) for e in sample.events] or ["(olay yok)"]
    return "\n".join(lines)


# ---------------------------------------------------------------- targets

def _first(events, pred):
    return next((e for e in events if pred(e)), None)


def reference_report(sample: Sample, env: Environment) -> str:
    """Template Turkish report built ONLY from observed events, so training never teaches invention."""
    lab, ev = sample.label, sample.events
    tr = lab.track
    who = f"Kişi#{tr}" if tr is not None else "Sahne"
    mine = [e for e in ev if e.track == tr]
    fall = _first(mine, lambda e: e.type == E.RAPID_DESCENT) or \
        _first(mine, lambda e: e.type == E.STATE and e.posture.value == "lying" and e.surface.value == "floor")
    imm = _first(mine, lambda e: e.type == E.IMMOBILE)
    near = _first(mine, lambda e: e.type == E.PERSON_NEAR)
    rest = _first(mine, lambda e: e.type == E.STATE and e.posture.value in ("lying", "sitting")
                  and e.surface.value != "floor")
    at = lambda e: f" {int(e.t)}. saniyede" if e else ""  # noqa: E731
    r = lab.reason
    if r == "empty_scene":
        return "Ortamda kimse yok; olağan dışı bir durum gözlenmedi."
    if r in ("routine_activity", "no_risk_observed"):
        return f"{who} ortamda olağan şekilde hareket etti; risk gözlenmedi."
    if r == "resting_expected_place":
        s = SURFACE_TR[rest.surface.value] if rest else "uygun bir yer"
        return f"{who} {s} üzerinde dinleniyor; bu ortam için beklenen bir durum."
    if r == "lying_on_rest_surface":
        s = SURFACE_TR[rest.surface.value] if rest else "dinlenme yüzeyi"
        return f"{who} {s} üzerinde yatıyor; {env.name_tr} için olağan."
    if r == "repetitive_movement":
        return f"{who} tekrarlayan oturup kalkma hareketi yapıyor; düşme veya yerde kalma gözlenmedi."
    if r == "fall_recovered":
        return f"{who}{at(fall)} düştü, ardından kendi kendine kalktı. Personel yaralanma açısından kontrol etmeli."
    if r == "fall_assisted":
        return f"{who}{at(fall)} düştü;{at(near)} yanına başka bir kişi geldi. Personel durumu kontrol etmeli."
    if r in ("fall_no_assistance", "collapse_no_assistance"):
        how = "düştü" if r == "fall_no_assistance" else "yere çöktü"
        dur = f" ve {imm.duration_s:.0f} sn'dir hareketsiz" if imm else " ve yerde kaldı"
        return f"{who}{at(fall)} {how}{dur}; yardım gözlenmedi. Üst sorumluya bildirilmeli."
    if r.startswith("critical_object_"):
        obj = OBJECT_TR.get(r.removeprefix("critical_object_"), "kritik nesne")
        return f"{who} yakınında sürekli ve yüksek güvenle {obj} tespit edildi. Kritik alarm."
    if r == "camera_health":
        return "Kamera görüntüsü engellendi; izleme yapılamıyor. Kontrol edilmeli."
    return "Gözlem raporlandı."


def target_json(sample: Sample, env: Environment) -> str:
    lab = sample.label
    return json.dumps({"decision": lab.decision.value, "track": lab.track, "reason": lab.reason,
                       "report": reference_report(sample, env)}, ensure_ascii=False)


def parse_output(text: str) -> dict | None:
    """Extract the first JSON object from model output; None if there is no valid decision."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += text[i] == "{"
            depth -= text[i] == "}"
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    if obj.get("decision") in {d.value for d in Decision}:
                        return obj
                except json.JSONDecodeError:
                    pass
                break
        start = text.find("{", start + 1)
    return None
