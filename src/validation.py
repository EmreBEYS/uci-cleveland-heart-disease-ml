"""Hasta girdisi dogrulamasi: gecersiz kodlar -> hata, aralik disi degerler -> uyari."""
CATEGORICAL = {
    "sex": {0, 1}, "cp": {1, 2, 3, 4}, "fbs": {0, 1}, "restecg": {0, 1, 2},
    "exang": {0, 1}, "slope": {1, 2, 3}, "ca": {0, 1, 2, 3}, "thal": {3, 6, 7},
}
# (hard_min, hard_max, tipik_min, tipik_max)
NUMERIC = {
    "age": (1, 120, 25, 80), "trestbps": (50, 300, 90, 200), "chol": (50, 700, 120, 400),
    "thalach": (40, 250, 70, 210), "oldpeak": (0, 10, 0, 6.5),
}
REQUIRED = list(NUMERIC) + list(CATEGORICAL)


class ValidationError(ValueError):
    pass


def validate_patient(p: dict) -> tuple[dict, list[str]]:
    """Dondurur (temizlenmis dict, uyarilar). Gecersiz girdide ValidationError (tum hatalar tek mesajda)."""
    errors, warns, clean = [], [], {}
    for k in REQUIRED:
        v = p.get(k)
        if v is None or v == "":
            clean[k] = None            # eksik deger: pipeline imputer'i doldurur
            warns.append(f"{k} eksik; egitim verisi medyani/modu ile doldurulacak")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{k}: sayisal degil ({v!r})")
            continue
        if k in CATEGORICAL:
            if v not in CATEGORICAL[k]:
                errors.append(f"{k}={v:g} gecersiz; izinli kodlar: {sorted(CATEGORICAL[k])}")
        else:
            lo, hi, tlo, thi = NUMERIC[k]
            if not lo <= v <= hi:
                errors.append(f"{k}={v:g} fiziksel aralik disi [{lo}, {hi}]")
            elif not tlo <= v <= thi:
                warns.append(f"{k}={v:g} egitim verisinin tipik araliginin disinda [{tlo}, {thi}]; tahmin guvenilmez olabilir")
        clean[k] = v
    unknown = set(p) - set(REQUIRED)
    if unknown:
        warns.append(f"bilinmeyen alanlar yoksayildi: {sorted(unknown)}")
    if errors:
        raise ValidationError("; ".join(errors))
    return clean, warns
