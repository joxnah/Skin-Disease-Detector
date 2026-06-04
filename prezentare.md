# Prezentare Dermify — 7-10 minute

**P1:** Date & CNN | **P2:** Ensemble & Demo

---

## P1 — Introducere + Date (2 min)

> "Proiectul nostru, Dermify, clasifică leziuni cutanate din imagini dermoscopice folosind AI."

- Melanomul detectat devreme → supraviețuire 99%. Detectat târziu → sub 30%
- Dataset: **HAM10000** — 10.000 imagini dermoscopice reale de pe Kaggle
- **5 clase:** Melanom, Carcinom Bazocelular, Keratoză Actinică, Keratoză Benignă, Nev (aluniță)
- Preprocesare: balansare (max 600/clasă), split 80/10/10, augmentare (flip, rotație, ColorJitter)

---

## P1 — Modelul CNN (2 min)

- **MobileNetV2** pre-antrenat pe ImageNet + classifier head custom
- Antrenare în **2 faze**: întâi doar head-ul (8 epoci), apoi fine-tune tot modelul (12 epoci)
- Optimizer Adam + ReduceLROnPlateau, checkpoint la cel mai bun val accuracy
- GPU automat cu CUDA → antrenare ~3x mai rapidă

> *(arată confusion matrix și training curves din `models/`)*

---

## P2 — Ensemble Tabular (1-2 min)

> "Pe lângă imagine, folosim și datele demografice ale pacientului."

- **Random Forest** antrenat pe vârstă, sex, localizare anatomică
- Validare prin **Stratified 5-Fold Cross-Validation**
- **Late-Fusion Ensemble:**

```
P_final = 0.8 × P_imagine + 0.2 × P_demografic
```

- Audit clinic automat: rata de False Negative pentru melanom + fairness pe sex și vârstă

---

## P2 — Demo Live (3 min)

1. Deschide aplicația în browser
2. Uploadează o imagine dermoscopică din `data/test/melanoma/`
3. Setează: vârstă 65, Male, Back
4. Arată cele **3 predicții side-by-side** (CNN / RF / Ensemble)
5. Arată threshold-ul de escaladare melanom din sidebar

---

## P2 — Concluzie (30 sec)

> "Am construit un sistem multi-modal complet: CNN + Random Forest + Ensemble, cu aplicație web deployată public."

**Limitare principală:** dataset biased spre piele deschisă (Fitzpatrick I-III) — nu e validat pe toate tipurile de piele.

---

## Întrebări rapide

**"De ce MobileNetV2?"** → Eficient, funcționează pe hardware limitat, ideal pentru screening accesibil.

**"De ce 80/20 în ensemble?"** → Imaginea e mai diagnostică. Demograficele ajustează, nu decid.

**"Ce e False Negative Rate?"** → Cazuri de melanom ratate de model — cea mai critică metrică clinică.
