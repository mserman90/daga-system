# DAGA — Dynamic Adversarial Game Algorithm
### Asimetrik Tehdit Öngörü ve Niyet Çıkarım Sistemi

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/Lisans-MIT-green?style=flat-square" />
  <img src="https://img.shields.io/badge/Mimari-OOP%20Python-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/Demo-GitHub%20Pages-blueviolet?style=flat-square" />
  <img src="https://img.shields.io/badge/Versiyon-2.4.1-red?style=flat-square" />
</p>

> **[🚀 Canlı Demo — GitHub Pages](https://mserman90.github.io/daga-system/)**  
> *AII Topoloji Grafiği · İki Aşamalı Çıkarım Motoru · Kültürel Parça Füzyonu*

---

## 📋 İçindekiler

1. [Proje Hakkında](#1-proje-hakkında)
2. [Akademik Temel ve Referanslar](#2-akademik-temel-ve-referanslar)
3. [Mimari Genel Bakış](#3-mimari-genel-bakış)
4. [AII Topoloji Kuralları](#4-aii-topoloji-kuralları)
5. [Matematiksel Motor: BKB](#5-matematiksel-motor-bkb)
6. [İki Aşamalı Çıkarım Döngüsü](#6-i̇ki-aşamalı-çıkarım-döngüsü)
7. [Varlık Niyeti (EI) Modeli](#7-varlık-niyeti-ei-modeli)
8. [Sosyo-Kültürel Entegrasyon](#8-sosyo-kültürel-entegrasyon)
9. [Veri Yönetimi: TEM ve FIS](#9-veri-yönetimi-tem-ve-fis)
10. [Kurulum ve Çalıştırma](#10-kurulum-ve-çalıştırma)
11. [API Referansı](#11-api-referansı)
12. [Örnek Senaryo](#12-örnek-senaryo)
13. [Sınırlamalar ve Gelecek Çalışmalar](#13-sınırlamalar-ve-gelecek-çalışmalar)

---

## 1. Proje Hakkında

DAGA (Dynamic Adversarial Game Algorithm), Dartmouth Üniversitesi'nin Bilgisayar Bilimleri ve Yapay Zeka Araştırma Merkezi bünyesinde geliştirilen akademik bir çerçevenin Python OOP implementasyonudur. Sistem, asimetrik tehdit aktörlerinin davranışlarını ve niyetlerini, Bayesyen çıkarım, oyun teorisi ve sosyo-kültürel modelleme tekniklerini bütünleştirerek öngörmek amacıyla tasarlanmıştır.

### Temel Yetenekler

| Yetenek | Açıklama |
|---------|----------|
| **Niyet Çıkarımı** | Belirsiz ve eksik verilerde düşman niyetini tahmin eder |
| **Topolojik Kısıtlar** | B→X→G→A yönlü bağımlılık kurallarını otomatik denetler |
| **BKB Motoru** | Eksik olasılık dağılımlarında çalışan Bayesyen çıkarım |
| **Kültürel Modelleme** | Dinamik olarak eklenip çıkarılabilen kültürel alt-ağlar |
| **Veri Füzyonu** | Abdüktif akıl yürütme ile çoklu kaynak entegrasyonu |
| **İki Aşamalı Motor** | Why-Net → How-Net ardışık çıkarım mimarisi |

---

## 2. Akademik Temel ve Referanslar

### 2.1 DAGA Çerçevesi

DAGA, Dartmouth Üniversitesi'nde Dr. Eugene Santos Jr. ve ekibi tarafından geliştirilen Adversarial Intent Inference (AII) modelinin operasyonel bir uzantısıdır. Temel akademik kaynaklar:

```
Santos, E., Jr., Kim, J. H., & Zhao, Q. (2010).
  "Adversarial Models for Detecting Abnormal User Behavior."
  Proceedings of the 2010 International Symposium on Performance Evaluation.

Santos, E., Jr., & Wilkinson, J. T. (2012).
  "Bayesian Knowledge-Base and Ontology for Intent Inference."
  IEEE Transactions on Systems, Man, and Cybernetics.

Nguyen, T. A. (2007).
  "Composing Behaviors from Parameterized Primitives."
  ACM Symposium on Applied Computing.
```

### 2.2 Bayesyen Bilgi Tabanı (BKB)

BKB, geleneksel Bayes Ağları'nın (Bayesian Networks, BN) iki temel kısıtını aşmak için geliştirilmiştir:

**Geleneksel BN Kısıtları:**
1. Tüm değişkenler için **tam** olasılık dağılımları gereklidir.
2. Graf yapısı **Yönlendirilmiş Asiklik Graf** (DAG) olmalıdır — döngüler yasaktır.

**BKB'nin Getirdiği Çözümler:**

| Özellik | Bayes Ağı (BN) | Bayesyen Bilgi Tabanı (BKB) |
|---------|----------------|------------------------------|
| Olasılık dağılımı | Tam (complete) | **Kısmi (partial)** desteklenir |
| Graf yapısı | Yalnızca DAG | **Döngüsel** bağımlılıklara toleranslı |
| Çoklu otorite | Desteklenmez | **Birden fazla CPR** aynı değişkene ait olabilir |
| Bilgi birleştirme | Manuel | **BKO Ontoloji Füzyonu** otomatik çözer |

**Formal BKB Tanımı:**

Bir BKB, `K = (B, R)` çiftiyle tanımlanır; burada:
- `B` — belirsiz durum değişkenleri kümesi (`{B_i, X_j, G_k, A_l}`)
- `R` — Koşullu Olasılık Kuralları kümesi:
  ```
  R_i: P(H = h | C₁ = c₁, C₂ = c₂, ..., Cₙ = cₙ) = p_i
  ```
  Özellik: Her `R_i` yalnızca **koşullarının bir alt kümesi** bilinse dahi uygulanabilir (**partial match**).

### 2.3 Adversarial Intent Inference (AII)

AII, Markov Karar Süreçleri (MDP) ve Kısmi Gözlemlenebilir MDP (POMDP) teorisiyle birleştirilmiş Bayesyen bir niyet modelleme çerçevesidir. Aktörün gizli durumu (niyeti), gözlemlenebilir kanıtlar (eylemler, konumlar, iletişim örüntüleri) üzerinden çıkarılır.

**Formal Niyet Çıkarımı:**

```
P(Intent | Observations) ∝ P(Observations | Intent) × P(Intent)
```

AII'nin topolojik kısıtları, bu posterior hesabının hangi değişkenler üzerinden gerçekleşeceğini belirler.

### 2.4 Oyun Teorisi Bağlantısı

DAGA, iki-oyunculu sıfır-toplamlı oyun (two-player zero-sum game) çerçevesinde modellenebilir:

- **Matriks:** `G = (S_defender, S_adversary, U_defender, U_adversary)`
- **Denge:** Her iki taraf için de Nash dengesi araranır
- **Bilgi asimetrisi:** Savunucu, düşman niyetini gözlemleyemez → POMDP formülasyonu

---

## 3. Mimari Genel Bakış

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ThreatAgent                                 │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                    BKBGraph (Ana Graf)                       │    │
│  │  B₁ ──→ X₁ ──→ G₁ ──→ A₁                                   │    │
│  │  B₂ ──→ X₂ ──→ G₂ ──→ A₂                                   │    │
│  │  B₃ ──→ X₁ ──→ G₁ ──→ A₃                                   │    │
│  │                                                              │    │
│  │  + CulturalFragment (BKO Füzyonu ile dahil edilir)           │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                      │
│  ┌──────────────────┐  ┌──────────────────┐  ┌────────────────┐    │
│  │  WhatNetwork     │  │ RationaleNetwork  │  │ ActionNetwork  │    │
│  │  (Hedef Katal.)  │  │   (FAZ-1)         │  │    (FAZ-2)     │    │
│  └──────────────────┘  └──────────────────┘  └────────────────┘    │
│                                                                      │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │            DAGAInferenceEngine                                │   │
│  │  TEM (Kanıt Filtre) → RationaleNet → ActionNet               │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                      │
│  ┌────────────────────────────────────┐                             │
│  │       FusedIntentSystem (FIS)       │                             │
│  │  Multi-source → Abdüktif Füzyon    │                             │
│  └────────────────────────────────────┘                             │
└─────────────────────────────────────────────────────────────────────┘
```

### Sınıf Hiyerarşisi

```
AIINode (soyut)
├── BeliefNode       — Bağımsız kanıt düğümleri (B)
├── AxiomNode        — Doktrin/kural düğümleri (X)
├── GoalNode         — Niyetsel hedef düğümleri (G)
└── ActionNode       — Taktik eylem düğümleri (A)

BKBGraph             — AII grafiğini tutan ana konteyner
BKOFusion            — Ontoloji füzyon motoru (PRIORITY/CONSENSUS/VETO)
CPR                  — Koşullu Olasılık Kuralı

RationaleNetwork     — EI Why-Net (FAZ-1 çıkarımı)
ActionNetwork        — EI How-Net (FAZ-2 çıkarımı)
WhatNetwork          — EI What-Net (Hedef kataloğu)

CulturalFragment     — BKBGraph alt sınıfı; kültürel alt-ağ
CommunityOfInterest  — Ajan kümesi; kolektif niyet hesabı

ThreatEvidenceMonitor — Kanıt filtresi (TEM)
FusedIntentSystem     — Abdüktif veri füzyonu (FIS)

DAGAInferenceEngine  — İki aşamalı çıkarım orkeströrü
ThreatAgent          — Ana aktör; tüm bileşenleri barındırır
```

---

## 4. AII Topoloji Kuralları

Dartmouth AII şartnamesinin §2 bölümüne göre dört temel değişken sınıfı ve aralarındaki katı yönlendirme kısıtlamaları:

```
┌──────────┬────────────────────────────┬────────────────────────────┐
│ Tür      │ Girdi Alabilir             │ Çıktı Verebilir            │
├──────────┼────────────────────────────┼────────────────────────────┤
│ B Belief │ (yok — bağımsız değişken) │ X (Axiom), G (Goal)        │
│ X Axiom  │ B (Belief), X (Axiom)     │ G (Goal), X (Axiom)        │
│ G Goal   │ B, X, G                   │ A (Action), G (Goal)       │
│ A Action │ G (Goal)                  │ A (Action)                 │
└──────────┴────────────────────────────┴────────────────────────────┘
```

**Kural İhlali Durumu:**

```python
# Bu bağlantı ValueError fırlatır:
agent.connect("A_pusu", "G_alan_kontrolü")
# ValueError: Topoloji İhlali: ACTION → GOAL bağlantısına izin verilmez.
```

Topoloji kontrolü `AIINode.add_parent()` metodunda çalışma zamanında uygulanır; mimari bütünlük her zaman garanti altındadır.

---

## 5. Matematiksel Motor: BKB

### 5.1 Koşullu Olasılık Kuralları (CPR)

Her CPR şu formdadır:

```
CPR_i:  P(H = h | C₁=c₁, ..., Cₖ=cₖ) = pᵢ
```

**Kısmi Eşleşme Toleransı:**

Bilinen durum `{C₁=c₁, C₃=c₃}` ise (C₂ bilinmiyor), CPR hâlâ uygulanabilir. Kapsam skoru:

```
coverage(CPR_i, known_state) = |{j: Cⱼ ∈ known_state ∧ known_state[Cⱼ]=cⱼ}| / k
```

**Birleşik Olasılık Hesabı:**

Birden fazla uygulanabilir CPR varsa, kapsam ağırlıklı ortalama:

```
P(H=h | evidence) = Σᵢ [pᵢ × coverage(CPR_i)] / Σᵢ coverage(CPR_i)
```

### 5.2 BKO Ontoloji Füzyon Stratejileri

| Strateji | Formül | Kullanım Durumu |
|----------|--------|-----------------|
| **CONSENSUS** | `p_merged = (p_a + p_b) / 2` | Eşit otoriteli kaynaklar |
| **PRIORITY** | `p_merged = p_yüksek_öncelikli` | Hiyerarşik güven yapısı |
| **VETO** | `p_merged = min(p_a, p_b)` | Güvenlik kritik sistemler |

### 5.3 Temporal Decay

Zaman geçtikçe kanıt güvenilirliğini azaltan üstel bozunma modeli:

```
P_decayed(t) = P₀ × e^(−λt)
```

Burada `λ` (decay_rate) sensör türüne göre ayarlanabilir; varsayılan `λ = 0.05` saat⁻¹.

---

## 6. İki Aşamalı Çıkarım Döngüsü

### FAZ-1: Gerekçe Ağı (RationaleNetwork / Why-Net)

**Girdi:** Kanıt durumu `{node_id: value}`
**Çıktı:** `{goal_id: P(goal=True | evidence)}`

**Algoritma:**

```
1. Belief düğümlerine kanıt uygula (hard/soft evidence)
2. Axiom düğümlerini B → X yayılımıyla güncelle
3. FOR iterasyon = 1..max_iter:
     FOR her G (Goal düğümü):
       p_cpr = kapsam_ağırlıklı_CPR(G, known_state)
       G.prob = 0.7 × p_cpr + 0.3 × G.prior
       known_state[G.id] = G.prob > 0.5
     IF max_delta < tolerance:
       BREAK  ← yakınsama
4. RETURN {G.id: G.prob}
```

### FAZ-2: Eylem Ağı (ActionNetwork / How-Net)

**Girdi:** FAZ-1 çıktısı `{goal_id: prob}`
**Çıktı:** `[(ActionNode, P_eff)]` yüksekten düşüğe sıralı

**Etkin Olasılık Formülü:**

```
P_eff(A) = max_{G ∈ parents(A)} [P(G) × utility(G)] × feasibility(A)
```

Bu formül şu üç faktörü birleştirir:
- `P(G)` — Hedefin gerçekleşme olasılığı (FAZ-1'den)
- `utility(G)` — Hedefin kazanım değeri (doktrin ağırlığı)
- `feasibility(A)` — Eylemin mevcut koşullarda uygulanabilirliği

---

## 7. Varlık Niyeti (EI) Modeli

EI Modeli, insan bilişsel karar alma süreçlerini taklit eden üç bileşenden oluşur:

### 7.1 What-Network (Hedef Ağı)

Zaman ufkuna göre sınıflandırılmış hedef kataloğu:

```python
class TimeHorizon(Enum):
    IMMEDIATE  = "immediate"   # < 1 saat
    SHORT_TERM = "short_term"  # 1–24 saat
    MID_TERM   = "mid_term"    # 1–7 gün
    LONG_TERM  = "long_term"   # > 7 gün
```

**Probabilistik Ağırlıklandırma:** Her hedef `P(G)` × `utility(G)` ağırlıklı olarak sıralanır.

### 7.2 Why-Network (Gerekçe Ağı)

İnançların (B) ve aksiyomların (X) hedeflere (G) olan etkisini modelleyen ağ katmanı. FAZ-1 çıkarımı bu ağ üzerinde gerçekleşir.

### 7.3 How-Network (Eylem Ağı)

Hedeflerden (G) eylemlere (A) geçişi modelleyen taktik katman. FAZ-2 çıkarımı bu ağ üzerinde çalışır.

---

## 8. Sosyo-Kültürel Entegrasyon

### 8.1 CulturalFragment

Dinamik olarak dahil edilip çıkarılabilen kültürel alt-ağ:

```python
frag = CulturalFragment(
    fragment_id     = "FRAG_DIN",
    culture_name    = "Dini Motivasyon Katmanı",
    region          = "Orta Doğu",
    influence_score = 0.70,
)
frag.add_node(BeliefNode("B_dini_meşruiyet", "Dini onay", reliability=0.9))
frag.add_cpr(CPR("G_saldırı", True, {"B_dini_meşruiyet": True}, 0.75))

# Ana grafa BKO füzyonuyla ekle
agent.add_cultural_fragment(frag, activate=True)
```

**BKO Füzyon Süreci:**
1. Çelişen CPR'lar tespit edilir (aynı değişken, aynı koşullar, farklı prob.)
2. Seçilen strateji (CONSENSUS/PRIORITY/VETO) uygulanır
3. Çakışmayan düğüm ve kurallar doğrudan birleştirilir

### 8.2 CommunityOfInterest (COI)

Ortak inanç ve çıkarlara sahip ajan kümesi:

```python
coi = CommunityOfInterest("COI_01", "Alfa Grubu")
coi.add_agent(agent_alpha)
coi.add_agent(agent_beta)

# Kolektif niyet — tüm ajanlarin ağırlıklı ortalaması
collective = coi.collective_goal_probabilities()
```

---

## 9. Veri Yönetimi: TEM ve FIS

### 9.1 Tehdit Kanıt Monitörü (TEM)

Kombinatoryal patlamayı (exponential blowup) önlemek için dört katmanlı filtreleme:

```
Ham Kanıt Tamponu
        │
        ▼
  [1] Güven Filtresi (confidence ≥ min_confidence)
        │
        ▼
  [2] Zamansal Pencere Filtresi (elapsed ≤ window_hours)
        │
        ▼
  [3] BKB Düğüm Varlık Filtresi (node_id ∈ BKBGraph)
        │
        ▼
  [4] Relevance Scoring + Deduplication
        │
        ▼
  Kritik Kanıtlar (max_evidence adet)
```

**Relevance Skoru:**

```
relevance(e) = e.confidence × (1.5 if children(node) ∩ Goals ≠ ∅ else 1.0)
```

### 9.2 Birleşik Niyet Sistemi (FIS)

**Abdüktif Akıl Yürütme:** "Bu kanıtlar mevcutsa, en iyi açıklayan hipotez (niyet/eylem) nedir?"

**Güvenilirlik Ağırlıklı Füzyon:**

Sayısal değişkenler için:
```
fused_value(var) = Σᵢ [val_i × rel_i] / Σᵢ rel_i
```

Kategorik değişkenler için:
```
fused_value(var) = argmax_v Σ_{i: val_i = v} rel_i
```

---

## 10. Kurulum ve Çalıştırma

### Gereksinimler

- Python 3.9+
- Standart kütüphane dışında harici bağımlılık yoktur

### Kurulum

```bash
git clone https://github.com/mserman90/daga-system.git
cd daga-system
```

### Çalıştırma

```bash
# Windows — UTF-8 encoding ile
$env:PYTHONIOENCODING="utf-8"
python daga_core.py

# Linux/macOS
PYTHONIOENCODING=utf-8 python daga_core.py
```

### Önizleme Arayüzü (Yerel)

```bash
python -m http.server 7421
# Tarayıcıda: http://localhost:7421/preview.html
```

### Beklenen Çıktı

```
[FAZ-1 SONUÇ] 2 hedef olasılığı hesaplandı:
  • Alan Kontrolü Sağla           P=0.7500
  • Düşman Lojistiğini Kes        P=0.1500

[FAZ-2 SONUÇ] En olası 3 eylem:
  1. İstihbarat Keşfi             P_eff=1.4250 (maliyet=0.5)
  2. Pusu Kur                     P_eff=1.2000 (maliyet=1.5)
  3. Kritik Altyapı Sabotajı      P_eff=0.9000 (maliyet=2.0)
```

---

## 11. API Referansı

### ThreatAgent

```python
agent = ThreatAgent(agent_id, label, doctrine)
agent.add_belief(node_id, label, reliability=0.8) → BeliefNode
agent.add_axiom(node_id, label, doctrine_weight=1.0) → AxiomNode
agent.add_goal(node_id, label, horizon, priority, utility) → GoalNode
agent.add_action(node_id, label, cost, feasibility) → ActionNode
agent.connect(parent_id, child_id)         # Topoloji kontrolüyle kenar ekle
agent.add_cpr(head_var, head_val, conds, prob) → CPR
agent.add_cultural_fragment(fragment, activate=True)
agent.receive_intel(source, data, timestamp, reliability)
agent.infer(current_time, top_k) → Dict    # Tam FIS + TEM + iki aşamalı motor
agent.direct_infer(evidence_state, top_k)  # Bypass FIS/TEM
```

### DAGAInferenceEngine

```python
engine = DAGAInferenceEngine(bkb_graph, what_network)
engine.attach_cultural_fragment(fragment, strategy)
engine.run_inference(evidence_state, current_time, top_k) → {
    "top_goals"  : [(label, prob), ...],
    "top_actions": [(label, eff_prob), ...],
    "goal_probs" : {goal_id: prob}
}
engine.inference_history() → List[Dict]
```

### BKOFusion

```python
fusion = BKOFusion(strategy=BKOFusion.Strategy.CONSENSUS)
merged = fusion.merge_graphs(base_graph, fragment_graph)
# Çelişki raporu:
print(fusion.conflicts)
```

---

## 12. Örnek Senaryo

Tam çalışan örnek `daga_core.py` dosyasındaki `build_example_scenario()` fonksiyonunda yer alır:

```python
from daga_core import build_example_scenario, run_demo
run_demo()
```

**Senaryo Topolojisi:**

```
B_silahlı   ─┐
B_motivasyon ─┼→ X_saldırı_dok ─→ G_alan_kontrolü ─→ A_pusu
B_lojistik  ─┤                 └→ G_lojistik_kes  ─→ A_sabotaj
B_istihbarat─┘→ X_fırsat_penc. ─→ G_alan_kontrolü ─→ A_keşif

+ FRAG_DIN_ETK: B_dini_meşruiyet → G_alan_kontrolü (P=0.75)
```

---

## 13. Sınırlamalar ve Gelecek Çalışmalar

### Mevcut Sınırlamalar

1. **Öğrenme Yok:** CPR olasılıkları statiktir; gözlemlerden otomatik güncelleme yapılmaz.
2. **Tek Ajan Çıkarımı:** Çok-ajanlı Nash dengesi hesaplanmaz (DAGA §6 kapsam dışı).
3. **Zaman Serisi:** Kanıt akışı anlık; sürekli streaming desteği yoktur.

### Gelecek Geliştirmeler

- [ ] **Online Learning:** Gözlemlerden CPR güncelleme (Expectation-Maximization)
- [ ] **Çok-Ajanlı Oyun:** Nash dengesi hesaplama modülü
- [ ] **REST API:** FastAPI ile çıkarım servisi
- [ ] **Graf Görselleştirme:** NetworkX + D3.js entegrasyonu
- [ ] **Paralel Çıkarım:** asyncio ile eş zamanlı ajan çıkarımı

---

## Lisans

MIT License — Yalnızca akademik araştırma ve savunma eğitimi amaçlıdır.

---

## Atıf

```bibtex
@software{daga_system_2026,
  title   = {DAGA: Dynamic Adversarial Game Algorithm — Python OOP Implementation},
  author  = {mserman90},
  year    = {2026},
  url     = {https://github.com/mserman90/daga-system},
  note    = {Dartmouth Üniversitesi AII Framework tabanlı mimari şablon}
}
```
