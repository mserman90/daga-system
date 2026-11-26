"""
================================================================================
DAGA — Dynamic Adversarial Game Algorithm
Dartmouth Üniversitesi DAGA Mimarisine Dayalı Asimetrik Tehdit Öngörü Sistemi

Mimari Referanslar:
  - Dartmouth DAGA (Dynamic Adversarial Game Algorithm) Framework
  - Bayesian Knowledge Base (BKB) Inference Engine
  - Adversarial Intent Inference (AII) Topology
  - Entity Intent (EI) Model (What / Why / How)

UYARI: Bu kod, yalnızca akademik araştırma ve savunma sistemleri eğitimi
amacıyla hazırlanmış bir mimari şablondur.
================================================================================
"""

from __future__ import annotations

import uuid
import math
import logging
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import (
    Dict, List, Optional, Set, Tuple, Any, Callable, Iterator
)
from collections import defaultdict

# ---------------------------------------------------------------------------
# Loglama Konfigürasyonu
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger("DAGA")


# ===========================================================================
# BÖLÜM 0 — Temel Enum ve Veri Tipleri
# ===========================================================================

class NodeType(Enum):
    """AII Topolojisindeki dört temel rastgele değişken sınıfı."""
    BELIEF  = auto()   # B — Bağımsız gözlem/kanıt düğümleri
    AXIOM   = auto()   # X — Doktriner sabitler / kural çıkarıcılar
    GOAL    = auto()   # G — Niyetsel hedefler
    ACTION  = auto()   # A — Taktiksel eylemler


class TimeHorizon(Enum):
    """Hedef zaman ufku sınıflandırması."""
    IMMEDIATE  = "immediate"   # < 1 saat
    SHORT_TERM = "short_term"  # 1–24 saat
    MID_TERM   = "mid_term"    # 1–7 gün
    LONG_TERM  = "long_term"   # > 7 gün


@dataclass
class Evidence:
    """
    Çıkarım motoruna beslenen ham kanıt nesnesi.

    Attributes
    ----------
    variable_id : Hedef düğümün benzersiz kimliği
    value       : Gözlemlenen değer (True/False ya da kategori)
    confidence  : Kanıt güven skoru ∈ [0, 1]
    source      : Kanıtın kaynağı (sensör, istihbarat, vs.)
    timestamp   : Kanıtın alındığı Unix zaman damgası
    """
    variable_id : str
    value       : Any
    confidence  : float          # ∈ [0, 1]
    source      : str = "unknown"
    timestamp   : float = 0.0


@dataclass
class CPR:
    """
    Koşullu Olasılık Kuralı (Conditional Probability Rule).

    BKB'nin temel yapı taşı. Geleneksel BN'den farkı:
    - Olasılık dağılımı EKSİK olabilir (partial distribution).
    - Birden fazla CPR aynı değişkene ait olabilir; motor bunları birleştirir.

    Attributes
    ----------
    head_variable : Sonuç değişkeni (örn. G_attack)
    head_value    : Sonuç değişkeninin aldığı değer
    conditions    : {değişken_id: değer} koşul sözlüğü
    probability   : P(head | conditions) ∈ [0, 1]
    rule_id       : Kuralın benzersiz kimliği
    """
    head_variable : str
    head_value    : Any
    conditions    : Dict[str, Any]
    probability   : float
    rule_id       : str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def is_applicable(self, known_state: Dict[str, Any]) -> bool:
        """
        Mevcut durum bilgisine göre bu kuralın uygulanabilir olup
        olmadığını kontrol eder (kısmi eşleşmeye izin verir — BKB semantiği).
        """
        for var, val in self.conditions.items():
            if var in known_state and known_state[var] != val:
                return False
        return True

    def coverage(self, known_state: Dict[str, Any]) -> float:
        """
        Koşulların ne kadarının bilinen durumda karşılandığını döner [0,1].
        Eksik veri toleransı için kullanılır.
        """
        if not self.conditions:
            return 1.0
        matched = sum(
            1 for var, val in self.conditions.items()
            if known_state.get(var) == val
        )
        return matched / len(self.conditions)


# ===========================================================================
# BÖLÜM 1 — AII Topoloji Düğümleri (B, X, G, A)
# ===========================================================================

class AIINode:
    """
    Adversarial Intent Inference (AII) Topolojisindeki temel düğüm.

    Tüm B, X, G, A sınıflarının ortak üst sınıfıdır.
    Katı yönlendirme kısıtlamaları bu sınıfta uygulanır.

    Topoloji Kuralları (DAGA Şartnamesi §2):
    ┌──────────┬──────────────────┬──────────────────────┐
    │ Düğüm    │ Girdi alabilir   │ Çıktı verebilir      │
    ├──────────┼──────────────────┼──────────────────────┤
    │ B        │ —                │ X, G                 │
    │ X        │ B, X             │ G, X                 │
    │ G        │ B, X, G          │ A, G                 │
    │ A        │ G                │ A                    │
    └──────────┴──────────────────┴──────────────────────┘
    """

    # Her NodeType'ın hangi türlerden girdi alabileceğini tanımlar
    _ALLOWED_PARENTS: Dict[NodeType, Set[NodeType]] = {
        NodeType.BELIEF  : set(),
        NodeType.AXIOM   : {NodeType.BELIEF, NodeType.AXIOM},
        NodeType.GOAL    : {NodeType.BELIEF, NodeType.AXIOM, NodeType.GOAL},
        NodeType.ACTION  : {NodeType.GOAL},
    }

    # Her NodeType'ın hangi türlere çıktı verebileceğini tanımlar
    _ALLOWED_CHILDREN: Dict[NodeType, Set[NodeType]] = {
        NodeType.BELIEF  : {NodeType.AXIOM, NodeType.GOAL},
        NodeType.AXIOM   : {NodeType.GOAL, NodeType.AXIOM},
        NodeType.GOAL    : {NodeType.ACTION, NodeType.GOAL},
        NodeType.ACTION  : {NodeType.ACTION},
    }

    def __init__(
        self,
        node_id   : str,
        node_type : NodeType,
        label     : str,
        description: str = "",
    ) -> None:
        self.node_id     = node_id
        self.node_type   = node_type
        self.label       = label
        self.description = description

        # Bağlantı setleri
        self._parents  : Dict[str, "AIINode"] = {}
        self._children : Dict[str, "AIINode"] = {}

        # Olasılıksal durum
        self.probability : float = 0.5   # Prior olasılık
        self.is_observed : bool  = False  # Kanıt olarak sabitlendi mi?
        self.observed_value : Any = None

        logger.debug(f"[NODE] Oluşturuldu: {node_type.name} '{node_id}' ({label})")

    # ------------------------------------------------------------------
    # Bağlantı Yönetimi
    # ------------------------------------------------------------------

    def add_parent(self, parent: "AIINode") -> None:
        """
        Üst düğüm ekler; AII topoloji kurallarını kontrol eder.
        Kural ihlali durumunda ValueError fırlatır.
        """
        allowed = self._ALLOWED_PARENTS[self.node_type]
        if parent.node_type not in allowed:
            raise ValueError(
                f"Topoloji İhlali: {parent.node_type.name} → {self.node_type.name} "
                f"bağlantısına izin verilmez. "
                f"'{self.node_id}' düğümü yalnızca şu türlerden girdi alabilir: "
                f"{[t.name for t in allowed]}"
            )
        self._parents[parent.node_id] = parent
        parent._children[self.node_id] = self
        logger.debug(
            f"[EDGE] {parent.node_type.name}({parent.node_id}) → "
            f"{self.node_type.name}({self.node_id})"
        )

    def get_parents(self) -> List["AIINode"]:
        return list(self._parents.values())

    def get_children(self) -> List["AIINode"]:
        return list(self._children.values())

    def observe(self, value: Any, confidence: float = 1.0) -> None:
        """Düğümü kanıt olarak sabitle (hard/soft evidence)."""
        self.is_observed    = True
        self.observed_value = value
        self.probability    = confidence if value is True else (1.0 - confidence)
        logger.info(
            f"[OBS] {self.node_type.name}({self.node_id}) = {value} "
            f"(güven: {confidence:.2f})"
        )

    def reset_observation(self) -> None:
        """Kanıt pinini sıfırla."""
        self.is_observed    = False
        self.observed_value = None

    def __repr__(self) -> str:
        return (
            f"<{self.node_type.name} id={self.node_id!r} "
            f"label={self.label!r} P={self.probability:.3f}>"
        )


# ---------------------------------------------------------------------------
# AII Düğüm Alt Sınıfları
# ---------------------------------------------------------------------------

class BeliefNode(AIINode):
    """
    B — İnanç Düğümü.

    Bağımsız gözlem/kanıt değişkenleridir; dış sensörler veya
    istihbarat raporlarından beslenir. Hiçbir üst düğümü olamaz.

    Attributes
    ----------
    reliability : Veri kaynağının tarihsel güvenilirliği ∈ [0, 1]
    decay_rate  : Kanıtın zamanla geçerliliğini yitirme oranı
    """

    def __init__(self, node_id: str, label: str, reliability: float = 0.8) -> None:
        super().__init__(node_id, NodeType.BELIEF, label)
        self.reliability = reliability
        self.decay_rate  = 0.05   # Saat başına olasılık düşüşü

    def decayed_probability(self, elapsed_hours: float) -> float:
        """
        Zaman geçtikçe kanıtın güvenilirliğini azalt.
        P_decayed = P * e^(-decay_rate * elapsed)
        """
        return self.probability * math.exp(-self.decay_rate * elapsed_hours)


class AxiomNode(AIINode):
    """
    X — Aksiyom Düğümü.

    Doktrinsel sabitler veya kural tabanlı çıkarım noktalarıdır.
    İnançlardan (B) ve diğer Aksiyomlardan (X) girdi alır.

    Attributes
    ----------
    doctrine_weight : Bu aksiyomun doktrindeki ağırlığı ∈ [0, 1]
    rule_fn         : Üst düğümlerin olasılıklarından bu düğümün
                      olasılığını hesaplayan özel fonksiyon (opsiyonel)
    """

    def __init__(
        self,
        node_id         : str,
        label           : str,
        doctrine_weight : float = 1.0,
        rule_fn         : Optional[Callable[..., float]] = None,
    ) -> None:
        super().__init__(node_id, NodeType.AXIOM, label)
        self.doctrine_weight = doctrine_weight
        self.rule_fn         = rule_fn   # None ise CPR tablosu kullanılır

    def compute_from_parents(self) -> float:
        """
        Eğer özel bir rule_fn varsa onu çağır; yoksa üst düğümlerin
        ağırlıklı ortalamasını kullan (varsayılan BKB davranışı).
        """
        parents = self.get_parents()
        if not parents:
            return self.probability  # Prior'u koru

        if self.rule_fn is not None:
            return self.rule_fn([p.probability for p in parents])

        # Varsayılan: ağırlıklı ortalama
        weighted_sum = sum(p.probability for p in parents)
        return weighted_sum / len(parents) * self.doctrine_weight


class GoalNode(AIINode):
    """
    G — Hedef Düğümü.

    Ajanın niyetsel hedeflerini temsil eder.
    Why-Ağı (Gerekçe Ağı) üzerindeki birincil çıkarım noktasıdır.

    Attributes
    ----------
    horizon       : Hedefin zaman ufku (kısa/uzun vadeli)
    priority      : Doktrin içindeki öncelik sırası [1..10]
    utility       : Hedefin gerçekleşmesinin faydası (kazanım matriksi)
    """

    def __init__(
        self,
        node_id  : str,
        label    : str,
        horizon  : TimeHorizon = TimeHorizon.MID_TERM,
        priority : int  = 5,
        utility  : float = 1.0,
    ) -> None:
        super().__init__(node_id, NodeType.GOAL, label)
        self.horizon  = horizon
        self.priority = priority
        self.utility  = utility


class ActionNode(AIINode):
    """
    A — Eylem Düğümü.

    Taktiksel eylemleri temsil eder. Yalnızca GoalNode'lardan girdi alır.
    How-Ağı (Eylem Ağı) üzerinde konumlanır.

    Attributes
    ----------
    cost        : Eylemin uygulama maliyeti (kaynak, zaman, risk)
    feasibility : Mevcut koşullarda uygulanabilirlik skoru ∈ [0, 1]
    preconditions : Eylemin uygulanabilmesi için gerekli ön koşullar
    """

    def __init__(
        self,
        node_id      : str,
        label        : str,
        cost         : float = 1.0,
        feasibility  : float = 1.0,
        preconditions: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(node_id, NodeType.ACTION, label)
        self.cost          = cost
        self.feasibility   = feasibility
        self.preconditions = preconditions or {}

    def effective_probability(self) -> float:
        """
        Eylemin etkin olasılığını hesapla:
        P_eff = P(hedef|kanıtlar) × uygulanabilirlik
        """
        return self.probability * self.feasibility


# ===========================================================================
# BÖLÜM 2 — Bayesyen Bilgi Tabanı (BKB) Motoru
# ===========================================================================

class BKBGraph:
    """
    Bayesian Knowledge Base (BKB) Grafı.

    Geleneksel Bayes Ağları'ndan temel farkları:
    1. Eksik olasılık dağılımlarını destekler (partial distributions).
    2. Döngüsel (cyclic) inanç ilişkilerine toleranslıdır —
       iteratif yakınsama (iterative convergence) ile çözülür.
    3. Birden fazla CPR aynı sonuç değişkenine ait olabilir.

    AII Topoloji kısıtlamaları AIINode.add_parent() tarafından
    otomatik olarak uygulanır.
    """

    def __init__(self, graph_id: str, label: str = "") -> None:
        self.graph_id = graph_id
        self.label    = label
        self._nodes   : Dict[str, AIINode] = {}
        self._cprs    : List[CPR]          = []

        logger.info(f"[BKB] Graf oluşturuldu: '{graph_id}' ({label})")

    # ------------------------------------------------------------------
    # Düğüm & CPR Yönetimi
    # ------------------------------------------------------------------

    def add_node(self, node: AIINode) -> None:
        """Grafa bir AIINode ekle."""
        if node.node_id in self._nodes:
            raise KeyError(f"Düğüm zaten mevcut: '{node.node_id}'")
        self._nodes[node.node_id] = node

    def get_node(self, node_id: str) -> AIINode:
        """ID ile düğüm getir; bulunamazsa KeyError."""
        return self._nodes[node_id]

    def add_edge(self, parent_id: str, child_id: str) -> None:
        """
        parent_id → child_id kenarı ekle.
        Topoloji kuralları AIINode.add_parent() içinde denetlenir.
        """
        parent = self.get_node(parent_id)
        child  = self.get_node(child_id)
        child.add_parent(parent)

    def add_cpr(self, cpr: CPR) -> None:
        """Grafa bir Koşullu Olasılık Kuralı ekle."""
        self._cprs.append(cpr)

    # ------------------------------------------------------------------
    # Düğüm Filtreleme Yardımcıları
    # ------------------------------------------------------------------

    def nodes_by_type(self, node_type: NodeType) -> List[AIINode]:
        return [n for n in self._nodes.values() if n.node_type == node_type]

    def iter_beliefs(self)  -> Iterator[BeliefNode]:
        return (n for n in self._nodes.values() if isinstance(n, BeliefNode))

    def iter_axioms(self)   -> Iterator[AxiomNode]:
        return (n for n in self._nodes.values() if isinstance(n, AxiomNode))

    def iter_goals(self)    -> Iterator[GoalNode]:
        return (n for n in self._nodes.values() if isinstance(n, GoalNode))

    def iter_actions(self)  -> Iterator[ActionNode]:
        return (n for n in self._nodes.values() if isinstance(n, ActionNode))

    # ------------------------------------------------------------------
    # BKB CPR Çıkarım Yardımcısı
    # ------------------------------------------------------------------

    def cpr_probability_for(
        self,
        variable_id  : str,
        value        : Any,
        known_state  : Dict[str, Any],
    ) -> Optional[float]:
        """
        Belirli bir (değişken, değer) çifti için geçerli CPR'ları bul
        ve kapsam ağırlıklı ortalama olasılığı döndür.

        BKB semantiği: Eksik koşullar görmezden gelinir (partial match).
        Hiç uygulanabilir CPR yoksa None döner (bilgi eksikliği).
        """
        applicable: List[Tuple[float, float]] = []   # (olasılık, kapsam)

        for cpr in self._cprs:
            if cpr.head_variable != variable_id:
                continue
            if cpr.head_value != value:
                continue
            if cpr.is_applicable(known_state):
                coverage = cpr.coverage(known_state)
                applicable.append((cpr.probability, coverage))

        if not applicable:
            return None

        # Kapsam ağırlıklı ortalama
        total_weight = sum(cov for _, cov in applicable)
        if total_weight == 0:
            return None

        weighted_prob = sum(p * cov for p, cov in applicable) / total_weight
        return weighted_prob

    def __len__(self) -> int:
        return len(self._nodes)

    def __repr__(self) -> str:
        counts = defaultdict(int)
        for n in self._nodes.values():
            counts[n.node_type.name] += 1
        return (
            f"<BKBGraph id={self.graph_id!r} nodes={len(self._nodes)} "
            f"cprs={len(self._cprs)} {dict(counts)}>"
        )


# ===========================================================================
# BÖLÜM 3 — Bayesyen Bilgi Odaklı Ontoloji (BKO) Füzyon Kuralları
# ===========================================================================

@dataclass
class OntologyConflict:
    """İki CPR arasında tespit edilen anlamsal çelişki."""
    cpr_a_id    : str
    cpr_b_id    : str
    variable_id : str
    conflict_type: str   # "negation" | "overlap" | "subsumption"
    resolution  : str    # Uygulanan çözüm stratejisi


class BKOFusion:
    """
    Bayesian Knowledge-Oriented Ontology (BKO) Füzyon Motoru.

    Farklı ajanlara veya kültürel parçalara ait BKB graflarını
    birleştirirken anlamsal çelişkileri çözer.

    Stratejiler:
    - PRIORITY  : Yüksek öncelikli kaynağı tercih et
    - CONSENSUS : Çelişen olasılıkların ortalamasını al
    - VETO      : Biri False iddia ediyorsa birleşik sonuç False
    """

    class Strategy(Enum):
        PRIORITY  = "priority"
        CONSENSUS = "consensus"
        VETO      = "veto"

    def __init__(self, strategy: "BKOFusion.Strategy" = Strategy.CONSENSUS) -> None:
        self.strategy  = strategy
        self.conflicts : List[OntologyConflict] = []

    def merge_graphs(
        self,
        base_graph     : BKBGraph,
        fragment_graph : BKBGraph,
        priority_map   : Optional[Dict[str, int]] = None,
    ) -> BKBGraph:
        """
        İki BKB grafını birleştir; çelişkili CPR'ları seçilen
        stratejiyle çöz.

        Parameters
        ----------
        base_graph     : Ana BKB grafı (ajan doktrini)
        fragment_graph : Eklenmek istenen parça (kültürel, taktiksel vs.)
        priority_map   : {graph_id: öncelik} sözlüğü (PRIORITY stratejisi için)

        Returns
        -------
        Yeni birleşik BKBGraph nesnesi
        """
        merged = BKBGraph(
            graph_id = f"merged_{base_graph.graph_id}_{fragment_graph.graph_id}",
            label    = f"Birleşik: {base_graph.label} + {fragment_graph.label}"
        )

        # Tüm düğümleri kopyala
        for node in base_graph._nodes.values():
            merged._nodes[node.node_id] = node
        for node in fragment_graph._nodes.values():
            if node.node_id not in merged._nodes:
                merged._nodes[node.node_id] = node

        # CPR'ları birleştir ve çelişkileri çöz
        all_cprs = list(base_graph._cprs)
        for new_cpr in fragment_graph._cprs:
            conflict = self._detect_conflict(all_cprs, new_cpr)
            if conflict:
                resolved_cpr = self._resolve_conflict(
                    new_cpr, all_cprs, conflict, priority_map
                )
                self.conflicts.append(OntologyConflict(
                    cpr_a_id     = conflict.rule_id,
                    cpr_b_id     = new_cpr.rule_id,
                    variable_id  = new_cpr.head_variable,
                    conflict_type= "overlap",
                    resolution   = self.strategy.value,
                ))
                all_cprs.append(resolved_cpr)
            else:
                all_cprs.append(new_cpr)

        merged._cprs = all_cprs
        logger.info(
            f"[BKO] Füzyon tamamlandı. "
            f"Toplam CPR: {len(all_cprs)}, Çelişki: {len(self.conflicts)}"
        )
        return merged

    def _detect_conflict(
        self, existing: List[CPR], candidate: CPR
    ) -> Optional[CPR]:
        """Aynı değişkeni, aynı koşullarla ama farklı olasılıkla iddia eden CPR'ı bul."""
        for cpr in existing:
            if (
                cpr.head_variable == candidate.head_variable
                and cpr.head_value == candidate.head_value
                and cpr.conditions == candidate.conditions
                and abs(cpr.probability - candidate.probability) > 0.05
            ):
                return cpr
        return None

    def _resolve_conflict(
        self,
        new_cpr     : CPR,
        existing    : List[CPR],
        conflict_cpr: CPR,
        priority_map: Optional[Dict[str, int]],
    ) -> CPR:
        """Çelişkiyi stratejiyle çöz ve kazanan CPR'ı döndür."""
        if self.strategy == self.Strategy.CONSENSUS:
            merged_prob = (new_cpr.probability + conflict_cpr.probability) / 2.0
            return CPR(
                head_variable = new_cpr.head_variable,
                head_value    = new_cpr.head_value,
                conditions    = new_cpr.conditions,
                probability   = merged_prob,
            )

        elif self.strategy == self.Strategy.VETO:
            veto_prob = min(new_cpr.probability, conflict_cpr.probability)
            return CPR(
                head_variable = new_cpr.head_variable,
                head_value    = new_cpr.head_value,
                conditions    = new_cpr.conditions,
                probability   = veto_prob,
            )

        else:  # PRIORITY
            # Daha yüksek öncelikli kaynağı seç
            return new_cpr if (priority_map or {}).get("fragment", 0) >= \
                              (priority_map or {}).get("base", 0) else conflict_cpr


# ===========================================================================
# BÖLÜM 4 — Varlık Niyeti (EI) Modeli: What / Why / How Ağları
# ===========================================================================

class RationaleNetwork:
    """
    Why-Ağı (Gerekçe Ağı) — EI Modelinin "Neden" bileşeni.

    Ajanın inançlarının (B) ve aksiyomlarının (X) hedeflerini (G)
    nasıl etkilediğini modelleyen ağ katmanı.

    Bu ağ, iki aşamalı çıkarım motorunun BİRİNCİ AŞAMASI için
    kullanılır: Kanıtlardan Hedef olasılıklarına ulaşılır.
    """

    def __init__(self, bkb_graph: BKBGraph) -> None:
        self.bkb = bkb_graph

    def compute_goal_probabilities(
        self,
        evidence_state : Dict[str, Any],
        max_iterations : int = 10,
        tolerance      : float = 1e-4,
    ) -> Dict[str, float]:
        """
        Faz-1 Çıkarım: Kanıt durumuna göre her Hedef'in olasılığını hesapla.

        BKB semantiği ile çalışır:
        1. Önce Belief ve Axiom düğümlerini güncelle.
        2. Ardından iteratif olarak Goal olasılıklarını yakınsatın.

        Parameters
        ----------
        evidence_state  : {node_id: gözlem_değeri} sözlüğü
        max_iterations  : Döngüsel bağımlılıklar için maksimum iterasyon
        tolerance       : Yakınsama kriteri (olasılık değişim eşiği)

        Returns
        -------
        {goal_node_id: olasılık} sözlüğü
        """
        logger.info("[WHY-NET] Faz-1 Gerekçe Ağı çıkarımı başladı.")

        # Adım 1: Kanıtları Belief düğümlerine işle
        for node_id, value in evidence_state.items():
            if node_id in self.bkb._nodes:
                node = self.bkb._nodes[node_id]
                if isinstance(node, BeliefNode):
                    node.observe(value, confidence=node.reliability)

        # Adım 2: Aksiyom düğümlerini güncelle (B → X yayılımı)
        for axiom in self.bkb.iter_axioms():
            if not axiom.is_observed:
                p = axiom.compute_from_parents()
                axiom.probability = p

        # Adım 3: Hedef olasılıklarını iteratif olarak yakınsatın
        goal_probs: Dict[str, float] = {}
        known_state = {
            n.node_id: (n.observed_value if n.is_observed else n.probability > 0.5)
            for n in self.bkb._nodes.values()
        }

        for iteration in range(max_iterations):
            max_delta = 0.0

            for goal in self.bkb.iter_goals():
                if goal.is_observed:
                    goal_probs[goal.node_id] = goal.probability
                    continue

                # CPR'lardan olasılık hesapla
                cpr_prob = self.bkb.cpr_probability_for(
                    goal.node_id, True, known_state
                )

                if cpr_prob is not None:
                    # Önce-sonra karışımı (BKB partial evidence)
                    new_prob = 0.7 * cpr_prob + 0.3 * goal.probability
                else:
                    # Üst düğümlerin ortalamasıyla yaklaştır
                    parents = goal.get_parents()
                    if parents:
                        new_prob = sum(p.probability for p in parents) / len(parents)
                    else:
                        new_prob = goal.probability

                delta = abs(new_prob - goal.probability)
                max_delta = max(max_delta, delta)
                goal.probability = new_prob
                goal_probs[goal.node_id] = new_prob
                known_state[goal.node_id] = new_prob > 0.5

            logger.debug(
                f"[WHY-NET] İterasyon {iteration+1}: max_delta={max_delta:.6f}"
            )
            if max_delta < tolerance:
                logger.info(
                    f"[WHY-NET] Yakınsama sağlandı ({iteration+1} iterasyon)."
                )
                break

        return goal_probs


class ActionNetwork:
    """
    How-Ağı (Eylem Ağı) — EI Modelinin "Nasıl" bileşeni.

    Hedeflerden (G) taktiksel eylemlere (A) geçişi modelleyen katman.
    İki aşamalı çıkarım motorunun İKİNCİ AŞAMASI burada çalışır.
    """

    def __init__(self, bkb_graph: BKBGraph) -> None:
        self.bkb = bkb_graph

    def rank_actions(
        self,
        goal_probabilities : Dict[str, float],
        top_k              : Optional[int] = None,
    ) -> List[Tuple[ActionNode, float]]:
        """
        Faz-2 Çıkarım: Hedef olasılıklarını Eylem Ağına kanıt olarak aktar
        ve eylemleri etkin olasılıklarına göre sırala.

        Parameters
        ----------
        goal_probabilities : Faz-1'den gelen {goal_id: prob} sözlüğü
        top_k              : Yalnızca en yüksek olasılıklı k eylemi döndür

        Returns
        -------
        [(ActionNode, etkin_olasılık), ...] yüksekten düşüğe sıralı liste
        """
        logger.info("[HOW-NET] Faz-2 Eylem Ağı çıkarımı başladı.")

        # Hedef olasılıklarını ilgili Goal düğümlerine işle (kanıt olarak)
        for goal_id, prob in goal_probabilities.items():
            if goal_id in self.bkb._nodes:
                goal_node = self.bkb._nodes[goal_id]
                goal_node.probability = prob

        # Her eylem için etkin olasılığı hesapla
        ranked: List[Tuple[ActionNode, float]] = []
        for action in self.bkb.iter_actions():
            parent_goals = [
                p for p in action.get_parents()
                if isinstance(p, GoalNode)
            ]

            if not parent_goals:
                base_prob = action.probability
            else:
                # Üst hedeflerin ağırlıklı maksimumu: en motive eden hedef
                utility_weighted = [
                    goal_probabilities.get(g.node_id, g.probability) * g.utility
                    for g in parent_goals
                ]
                base_prob = max(utility_weighted) if utility_weighted else 0.0

            action.probability = base_prob
            eff_prob = action.effective_probability()

            logger.debug(
                f"[HOW-NET] Eylem '{action.label}': "
                f"P={base_prob:.3f}, Uygulanabilirlik={action.feasibility:.2f}, "
                f"P_eff={eff_prob:.3f}"
            )
            ranked.append((action, eff_prob))

        # Yüksekten düşüğe sırala
        ranked.sort(key=lambda x: x[1], reverse=True)

        if top_k is not None:
            ranked = ranked[:top_k]

        logger.info(
            f"[HOW-NET] {len(ranked)} eylem sıralandı. "
            f"En olası: '{ranked[0][0].label}' ({ranked[0][1]:.3f})"
            if ranked else "[HOW-NET] Hiç eylem bulunamadı."
        )
        return ranked


class WhatNetwork:
    """
    What-Ağı (Hedef Ağı) — EI Modelinin "Ne" bileşeni.

    Ajanın kısa ve uzun vadeli hedeflerini zaman ufku ve önceliğe
    göre yöneten katalog katmanıdır.
    """

    def __init__(self) -> None:
        self._goals: Dict[str, GoalNode] = {}

    def register_goal(self, goal: GoalNode) -> None:
        self._goals[goal.node_id] = goal

    def top_priority_goals(
        self,
        horizon: Optional[TimeHorizon] = None,
        top_k  : int = 5,
    ) -> List[GoalNode]:
        """
        Belirtilen zaman ufku için en yüksek öncelikli hedefleri döndür.
        Filtre uygulanmadıysa tüm hedefleri önceliğe göre sırala.
        """
        candidates = list(self._goals.values())
        if horizon:
            candidates = [g for g in candidates if g.horizon == horizon]
        candidates.sort(key=lambda g: (g.priority, g.probability), reverse=True)
        return candidates[:top_k]

    def probabilistic_goal_weights(self) -> Dict[str, float]:
        """
        Her hedefin normalize edilmiş olasılıksal ağırlığını döndür.
        Kaynak tahsisi ve planlama modülleri için kullanılır.
        """
        total = sum(g.probability for g in self._goals.values())
        if total == 0:
            return {g_id: 0.0 for g_id in self._goals}
        return {
            g_id: g.probability / total
            for g_id, g in self._goals.items()
        }


# ===========================================================================
# BÖLÜM 5 — Sosyo-Kültürel Entegrasyon
# ===========================================================================

class CulturalFragment(BKBGraph):
    """
    Kültürel Parça (Cultural Fragment).

    Ana BKB ağına dinamik olarak dahil edilip çıkarılabilen,
    sosyal, dini veya ideolojik etmenleri temsil eden alt-BKB ağı.

    Bir CulturalFragment, şu tür düğümleri barındırır:
    - Topluluk normlarını temsil eden BeliefNode'lar
    - İdeolojik türetme kurallarını temsil eden AxiomNode'lar
    - Kültüre özgü hedeflerle ilişkili GoalNode'lar

    Attributes
    ----------
    culture_name   : Kültürün adı veya kimliği
    region         : Coğrafi/demografik bölge
    influence_score: Ana ağ üzerindeki etki gücü ∈ [0, 1]
    """

    def __init__(
        self,
        fragment_id    : str,
        culture_name   : str,
        region         : str = "unknown",
        influence_score: float = 0.5,
    ) -> None:
        super().__init__(
            graph_id = fragment_id,
            label    = f"Kültürel Parça: {culture_name} ({region})"
        )
        self.culture_name    = culture_name
        self.region          = region
        self.influence_score = influence_score
        self.is_active       = False

    def activate(self) -> None:
        """Parçayı ana çıkarım döngüsüne dahil et."""
        self.is_active = True
        logger.info(
            f"[FRAG] Kültürel parça etkinleştirildi: "
            f"'{self.culture_name}' ({self.graph_id})"
        )

    def deactivate(self) -> None:
        """Parçayı ana çıkarım döngüsünden çıkar."""
        self.is_active = False
        logger.info(
            f"[FRAG] Kültürel parça devre dışı bırakıldı: "
            f"'{self.culture_name}' ({self.graph_id})"
        )


class CommunityOfInterest:
    """
    İlgi Topluluğu (Community of Interest — COI).

    Benzer inanç sistemleri ve çıkarlara sahip ajanları gruplandırır.
    Ortak bir temel BKB'yi paylaşan, ancak bireysel CulturalFragment'larla
    uzmanlaşabilen ajan koleksiyonudur.

    DAGA §5'teki kolektif davranış modellemesi burada gerçekleşir:
    Topluluk kararları, bireysel ajan kararlarının ağırlıklı oy birleşimidir.

    Attributes
    ----------
    coi_id        : Topluluğun benzersiz kimliği
    shared_beliefs: Tüm üyelerin paylaştığı temel inanç kümeleri
    """

    def __init__(
        self,
        coi_id        : str,
        label         : str,
        shared_beliefs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.coi_id         = coi_id
        self.label          = label
        self.shared_beliefs = shared_beliefs or {}
        self._agents        : Dict[str, "ThreatAgent"] = {}
        self._fragments     : List[CulturalFragment]   = []

    def add_agent(self, agent: "ThreatAgent") -> None:
        """Topluluğa bir ajan ekle."""
        self._agents[agent.agent_id] = agent
        agent.community = self
        logger.debug(
            f"[COI] '{agent.agent_id}' ajanı '{self.coi_id}' topluluğuna eklendi."
        )

    def attach_fragment(self, fragment: CulturalFragment) -> None:
        """Tüm üye ajanlara uygulanacak bir Kültürel Parça ekle."""
        self._fragments.append(fragment)

    def collective_goal_probabilities(self) -> Dict[str, float]:
        """
        Tüm üye ajanların hedef olasılıklarının ağırlıklı ortalamasını
        hesapla (kolektif niyet tahmini).
        """
        if not self._agents:
            return {}

        combined: Dict[str, List[float]] = defaultdict(list)
        for agent in self._agents.values():
            for goal_id, prob in agent.goal_probs.items():
                combined[goal_id].append(prob)

        return {
            goal_id: sum(probs) / len(probs)
            for goal_id, probs in combined.items()
        }

    def active_fragments(self) -> List[CulturalFragment]:
        return [f for f in self._fragments if f.is_active]

    def __repr__(self) -> str:
        return (
            f"<COI id={self.coi_id!r} label={self.label!r} "
            f"agents={len(self._agents)} fragments={len(self._fragments)}>"
        )


# ===========================================================================
# BÖLÜM 6 — Tehdit Kanıt Monitörü (TEM) ve Birleşik Niyet Sistemi (FIS)
# ===========================================================================

class ThreatEvidenceMonitor:
    """
    Tehdit Kanıt Monitörü (Threat Evidence Monitor — TEM).

    Kombinatoryal patlamayı önlemek için çıkarım motoruna yalnızca
    kritik ve ilgili kanıtların beslenmesini sağlayan filtre katmanıdır.

    Filtreleme Kriterleri:
    1. Minimum güven eşiği (min_confidence)
    2. Relevance scoring — sadece aktif GoalNode'larla bağlantılı kanıtlar
    3. Temporal decay — eski kanıtlar otomatik olarak düşürülür
    4. Deduplication — aynı kaynaktan gelen tekrarlayan kanıtlar birleştirilir
    """

    def __init__(
        self,
        bkb_graph       : BKBGraph,
        min_confidence  : float = 0.3,
        max_evidence    : int   = 50,
        temporal_window_h: float = 24.0,
    ) -> None:
        self.bkb              = bkb_graph
        self.min_confidence   = min_confidence
        self.max_evidence     = max_evidence
        self.temporal_window  = temporal_window_h
        self._raw_buffer      : List[Evidence] = []
        self._filtered_cache  : Optional[List[Evidence]] = None

    def ingest(self, evidence: Evidence) -> None:
        """Ham kanıtı tampona al."""
        self._raw_buffer.append(evidence)
        self._filtered_cache = None   # Önbelleği geçersiz kıl

    def ingest_batch(self, evidences: List[Evidence]) -> None:
        """Toplu kanıt girişi."""
        for ev in evidences:
            self.ingest(ev)

    def filter_critical(self, current_time: float = 0.0) -> List[Evidence]:
        """
        Tampondaki tüm kanıtları filtrele; yalnızca kritik olanları döndür.

        Adımlar:
        1. Güven eşiği altındakileri ele.
        2. Zamansal pencere dışındakileri ele.
        3. BKB'de karşılığı olmayan düğümlere ait kanıtları ele.
        4. Relevance skoru hesapla ve en yüksek max_evidence kadarını al.

        Parameters
        ----------
        current_time : Şu anki Unix zaman damgası (saniye)

        Returns
        -------
        Kritik ve sıralanmış kanıt listesi
        """
        if self._filtered_cache is not None:
            return self._filtered_cache

        filtered: List[Tuple[Evidence, float]] = []

        seen: Dict[str, Evidence] = {}   # Deduplication
        for ev in self._raw_buffer:
            # 1. Güven filtresi
            if ev.confidence < self.min_confidence:
                continue

            # 2. Zamansal pencere filtresi
            elapsed_h = (current_time - ev.timestamp) / 3600.0
            if elapsed_h > self.temporal_window:
                continue

            # 3. BKB düğüm varlık filtresi
            if ev.variable_id not in self.bkb._nodes:
                continue

            # 4. Deduplication (aynı değişken için en yüksek güvenli kanıt)
            key = ev.variable_id
            if key not in seen or seen[key].confidence < ev.confidence:
                seen[key] = ev

        # Relevance Scoring: hedef düğümlere yakınlık + güven
        goal_ids = {g.node_id for g in self.bkb.iter_goals()}
        for ev in seen.values():
            node = self.bkb._nodes[ev.variable_id]
            # Hedeflere doğrudan bağlı mu?
            child_ids = {c.node_id for c in node.get_children()}
            relevance = ev.confidence
            if child_ids & goal_ids:
                relevance *= 1.5   # Hedeflere doğrudan bağlı kanıtları öne çıkar
            filtered.append((ev, relevance))

        # Relevance'a göre sırala ve kota uygula
        filtered.sort(key=lambda x: x[1], reverse=True)
        result = [ev for ev, _ in filtered[: self.max_evidence]]

        self._filtered_cache = result
        logger.info(
            f"[TEM] Filtreleme: {len(self._raw_buffer)} ham → "
            f"{len(result)} kritik kanıt."
        )
        return result

    def to_evidence_state(self, current_time: float = 0.0) -> Dict[str, Any]:
        """
        Filtrelenmiş kanıtları çıkarım motoru için
        {node_id: değer} sözlüğüne dönüştür.
        """
        critical = self.filter_critical(current_time)
        return {ev.variable_id: ev.value for ev in critical}


class FusedIntentSystem:
    """
    Birleşik Niyet Sistemi (Fused Intent System — FIS).

    Farklı birimlerden (platformlar, sensörler, istihbarat raporları)
    gelen verileri Abdüktif Akıl Yürütme (Abductive Reasoning) ile
    işleyerek komutan niyetine (commander's intent) çeviren
    veri füzyon modülüdür.

    Abdüktif Akıl Yürütme:
    - Gözlemden en iyi açıklamaya (explanation) ulaşma sürecidir.
    - "Bu kanıt gerçekse, en iyi açıklayan hipotez (hedef/eylem) nedir?"
    sorusunu cevaplar.
    """

    def __init__(
        self,
        inference_engine : "DAGAInferenceEngine",
    ) -> None:
        self.engine   = inference_engine
        self._reports : List[Dict[str, Any]] = []

    def receive_report(
        self,
        source    : str,
        data      : Dict[str, Any],
        timestamp : float = 0.0,
        reliability: float = 0.8,
    ) -> None:
        """
        Farklı kaynaklardan gelen veri raporunu tampona al.

        Parameters
        ----------
        source      : Raporun kaynağı (sensör adı, istihbarat birimi vs.)
        data        : {node_id: değer} formatında ham veri
        timestamp   : Raporun zaman damgası
        reliability : Kaynağın güvenilirlik skoru ∈ [0, 1]
        """
        self._reports.append({
            "source"     : source,
            "data"       : data,
            "timestamp"  : timestamp,
            "reliability": reliability,
        })
        logger.debug(
            f"[FIS] Rapor alındı: kaynak='{source}', "
            f"{len(data)} değişken, güvenilirlik={reliability:.2f}"
        )

    def fuse(self, current_time: float = 0.0) -> Dict[str, Any]:
        """
        Tüm raporları Abdüktif füzyon ile birleştir.

        Adımlar:
        1. Çakışan değişkenler için güvenilirlik ağırlıklı değer seç.
        2. TEM aracılığıyla kritik kanıtlara indir.
        3. Çıkarım motoruna besle.

        Returns
        -------
        Füzyon sonrası {node_id: değer} kanıt sözlüğü
        """
        # Adım 1: Güvenilirlik ağırlıklı füzyon
        weighted_votes: Dict[str, List[Tuple[Any, float]]] = defaultdict(list)

        for report in self._reports:
            rel = report["reliability"]
            for var_id, value in report["data"].items():
                weighted_votes[var_id].append((value, rel))

        fused_state: Dict[str, Any] = {}
        for var_id, votes in weighted_votes.items():
            # Sayısal değerler için ağırlıklı ortalama
            if all(isinstance(v, (int, float)) for v, _ in votes):
                total_w = sum(w for _, w in votes)
                fused_val = sum(v * w for v, w in votes) / total_w if total_w else 0.0
                fused_state[var_id] = fused_val
            else:
                # Kategorik: en yüksek ağırlıklı oyu seç
                vote_tally: Dict[Any, float] = defaultdict(float)
                for val, w in votes:
                    vote_tally[val] += w
                fused_state[var_id] = max(vote_tally, key=vote_tally.get)  # type: ignore

        logger.info(
            f"[FIS] Füzyon tamamlandı: {len(self._reports)} rapor → "
            f"{len(fused_state)} birleşik değişken."
        )
        return fused_state

    def abduce_intent(
        self,
        current_time: float = 0.0,
        top_k       : int   = 5,
    ) -> Dict[str, Any]:
        """
        Abdüktif Akıl Yürütme ile Komutan Niyeti Tahmini.

        Füzyon sonrası kanıtları çıkarım motoruna besler,
        en olası hedef ve eylemleri döndürür.

        Returns
        -------
        {
          "top_goals"  : [(goal_label, prob), ...],
          "top_actions": [(action_label, eff_prob), ...],
          "fused_state": {var_id: val}
        }
        """
        fused = self.fuse(current_time)

        # TEM filtrelemesi
        self.engine.tem.ingest_batch([
            Evidence(
                variable_id = var_id,
                value       = val,
                confidence  = 0.9,
                source      = "FIS",
                timestamp   = current_time,
            )
            for var_id, val in fused.items()
        ])
        critical_state = self.engine.tem.to_evidence_state(current_time)

        # İki aşamalı çıkarım
        results = self.engine.run_inference(critical_state, top_k=top_k)
        results["fused_state"] = fused
        return results


# ===========================================================================
# BÖLÜM 7 — DAGA Çıkarım Motoru (Two-Phase Inference Engine)
# ===========================================================================

class DAGAInferenceEngine:
    """
    DAGA Çıkarım Motoru (Dynamic Adversarial Game Algorithm).

    İki ardışık faz ile asimetrik tehdit niyetini çıkarır:

    ┌─────────────────────────────────────────────────────────┐
    │  FAZ-1: Gerekçe Ağı (Why-Net)                           │
    │  Kanıtlar (B) → Aksiyomlar (X) → Hedefler (G)          │
    │  Çıktı: Her Hedefin gerçekleşme olasılığı              │
    ├─────────────────────────────────────────────────────────┤
    │  FAZ-2: Eylem Ağı (How-Net)                             │
    │  Hedefler (G) → [kanıt olarak] → Eylemler (A)          │
    │  Çıktı: Eylemlerin etkin olasılıkla sıralanmış listesi │
    └─────────────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        bkb_graph   : BKBGraph,
        what_network: Optional[WhatNetwork] = None,
    ) -> None:
        self.bkb      = bkb_graph
        self.what_net = what_network or WhatNetwork()

        # Alt modüller
        self.rationale_net = RationaleNetwork(bkb_graph)
        self.action_net    = ActionNetwork(bkb_graph)
        self.tem           = ThreatEvidenceMonitor(bkb_graph)

        # Geçmiş çıkarım sonuçları (iz kaydı)
        self._history: List[Dict[str, Any]] = []

    def attach_cultural_fragment(
        self,
        fragment : CulturalFragment,
        strategy : BKOFusion.Strategy = BKOFusion.Strategy.CONSENSUS,
    ) -> None:
        """
        Kültürel Parçayı çıkarım motoruna entegre et (BKO füzyonu).
        Parça aktif olduğunda onun CPR'larını ve düğümlerini ana grafa ekler.
        """
        if not fragment.is_active:
            logger.warning(
                f"[ENGINE] '{fragment.culture_name}' parçası aktif değil. "
                f"Önce fragment.activate() çağrın."
            )
            return

        fusion = BKOFusion(strategy=strategy)
        self.bkb = fusion.merge_graphs(self.bkb, fragment)
        # Alt modüllerin referanslarını güncelle
        self.rationale_net = RationaleNetwork(self.bkb)
        self.action_net    = ActionNetwork(self.bkb)
        self.tem.bkb       = self.bkb
        logger.info(
            f"[ENGINE] '{fragment.culture_name}' parçası ana grafa füzyon edildi."
        )

    def run_inference(
        self,
        evidence_state : Optional[Dict[str, Any]] = None,
        current_time   : float = 0.0,
        top_k          : int   = 5,
    ) -> Dict[str, Any]:
        """
        İki Aşamalı DAGA Çıkarım Döngüsünü Çalıştır.

        Parameters
        ----------
        evidence_state : Önceden hazırlanmış kanıt sözlüğü (None ise TEM'den alır)
        current_time   : Çıkarımın yapıldığı zaman (temporal decay için)
        top_k          : Döndürülecek maksimum eylem sayısı

        Returns
        -------
        {
          "top_goals"  : [(goal_label, prob), ...] yüksekten düşüğe,
          "top_actions": [(action_label, eff_prob), ...] yüksekten düşüğe,
          "goal_probs" : {goal_id: prob} tam sözlük
        }
        """
        logger.info("=" * 60)
        logger.info("[ENGINE] DAGA İki Aşamalı Çıkarım Başladı")
        logger.info("=" * 60)

        # Kanıt kaynağını belirle
        if evidence_state is None:
            evidence_state = self.tem.to_evidence_state(current_time)

        # ── FAZ 1: GEREKÇE AĞI (Why-Net) ──────────────────────────────
        goal_probs = self.rationale_net.compute_goal_probabilities(evidence_state)

        logger.info(f"[FAZ-1 SONUÇ] {len(goal_probs)} hedef olasılığı hesaplandı:")
        for goal_id, prob in sorted(goal_probs.items(), key=lambda x: -x[1]):
            node = self.bkb._nodes.get(goal_id)
            label = node.label if node else goal_id
            logger.info(f"  • {label:<40} P={prob:.4f}")

        # ── FAZ 2: EYLEM AĞI (How-Net) ────────────────────────────────
        ranked_actions = self.action_net.rank_actions(goal_probs, top_k=top_k)

        logger.info(f"[FAZ-2 SONUÇ] En olası {len(ranked_actions)} eylem:")
        for rank, (action, eff_prob) in enumerate(ranked_actions, 1):
            logger.info(
                f"  {rank:>2}. {action.label:<40} P_eff={eff_prob:.4f} "
                f"(maliyet={action.cost:.1f})"
            )

        # Çıktı paketi
        result = {
            "top_goals": [
                (self.bkb._nodes[g_id].label if g_id in self.bkb._nodes else g_id, p)
                for g_id, p in sorted(goal_probs.items(), key=lambda x: -x[1])[:top_k]
            ],
            "top_actions": [
                (a.label, p) for a, p in ranked_actions
            ],
            "goal_probs": goal_probs,
        }

        self._history.append({
            "timestamp"    : current_time,
            "evidence_count": len(evidence_state),
            "result"       : result,
        })

        logger.info("[ENGINE] Çıkarım tamamlandı.")
        return result

    def inference_history(self) -> List[Dict[str, Any]]:
        """Tüm geçmiş çıkarım sonuçlarını döndür."""
        return list(self._history)


# ===========================================================================
# BÖLÜM 8 — Tehdit Ajanı (ThreatAgent): Her Şeyi Bir Arada
# ===========================================================================

class ThreatAgent:
    """
    Tehdit Ajanı — DAGA'nın temel aktör sınıfı.

    Her ajan kendi BKB grafını, EI modelini (What/Why/How),
    Kültürel Parçalarını ve çıkarım motorunu barındırır.

    Kullanım:
        agent = ThreatAgent("ALPHA-01", "Alfa Grubu Lideri")
        agent.build_bkb(...)          # Graf inşası
        agent.add_cultural_fragment(...) # Kültürel parça ekle
        results = agent.infer(evidence)  # Çıkarım yap
    """

    def __init__(
        self,
        agent_id   : str,
        label      : str,
        doctrine   : str = "generic",
    ) -> None:
        self.agent_id  = agent_id
        self.label     = label
        self.doctrine  = doctrine
        self.community : Optional[CommunityOfInterest] = None

        # Temel BKB grafı
        self.bkb = BKBGraph(
            graph_id = f"bkb_{agent_id}",
            label    = f"{label} Ana BKB"
        )

        # EI Model ağları
        self.what_net  = WhatNetwork()
        self.engine    = DAGAInferenceEngine(self.bkb, self.what_net)
        self.fis       = FusedIntentSystem(self.engine)

        # Kültürel parçalar listesi
        self._fragments: List[CulturalFragment] = []

        # Son çıkarım sonuçları
        self.goal_probs : Dict[str, float] = {}

        logger.info(f"[AGENT] Ajan oluşturuldu: '{agent_id}' ({label})")

    # ------------------------------------------------------------------
    # Düğüm & Kenar Oluşturma Yardımcıları
    # ------------------------------------------------------------------

    def add_belief(
        self, node_id: str, label: str, reliability: float = 0.8
    ) -> BeliefNode:
        node = BeliefNode(node_id, label, reliability)
        self.bkb.add_node(node)
        return node

    def add_axiom(
        self,
        node_id        : str,
        label          : str,
        doctrine_weight: float = 1.0,
        rule_fn        : Optional[Callable] = None,
    ) -> AxiomNode:
        node = AxiomNode(node_id, label, doctrine_weight, rule_fn)
        self.bkb.add_node(node)
        return node

    def add_goal(
        self,
        node_id : str,
        label   : str,
        horizon : TimeHorizon = TimeHorizon.MID_TERM,
        priority: int         = 5,
        utility : float       = 1.0,
    ) -> GoalNode:
        node = GoalNode(node_id, label, horizon, priority, utility)
        self.bkb.add_node(node)
        self.what_net.register_goal(node)
        return node

    def add_action(
        self,
        node_id     : str,
        label       : str,
        cost        : float = 1.0,
        feasibility : float = 1.0,
        preconditions: Optional[Dict[str, Any]] = None,
    ) -> ActionNode:
        node = ActionNode(node_id, label, cost, feasibility, preconditions)
        self.bkb.add_node(node)
        return node

    def connect(self, parent_id: str, child_id: str) -> None:
        """İki düğüm arasında yönlü kenar oluştur (topoloji kontrolüyle)."""
        self.bkb.add_edge(parent_id, child_id)

    def add_cpr(
        self,
        head_variable : str,
        head_value    : Any,
        conditions    : Dict[str, Any],
        probability   : float,
    ) -> CPR:
        """Ajana Koşullu Olasılık Kuralı ekle."""
        cpr = CPR(head_variable, head_value, conditions, probability)
        self.bkb.add_cpr(cpr)
        return cpr

    # ------------------------------------------------------------------
    # Kültürel Parça Yönetimi
    # ------------------------------------------------------------------

    def add_cultural_fragment(
        self,
        fragment : CulturalFragment,
        activate : bool = True,
    ) -> None:
        """Ajana kültürel bir parça ekle (isteğe bağlı olarak etkinleştir)."""
        self._fragments.append(fragment)
        if activate:
            fragment.activate()
            self.engine.attach_cultural_fragment(fragment)

    # ------------------------------------------------------------------
    # Kanıt Besleme & Çıkarım
    # ------------------------------------------------------------------

    def observe(self, node_id: str, value: Any, confidence: float = 1.0) -> None:
        """Ajan grafındaki belirli bir düğüme kanıt gir."""
        if node_id not in self.bkb._nodes:
            raise KeyError(f"Düğüm bulunamadı: '{node_id}'")
        self.bkb._nodes[node_id].observe(value, confidence)

    def receive_intel(
        self,
        source    : str,
        data      : Dict[str, Any],
        timestamp : float = 0.0,
        reliability: float = 0.8,
    ) -> None:
        """FIS aracılığıyla istihbarat raporu al."""
        self.fis.receive_report(source, data, timestamp, reliability)

    def infer(
        self,
        current_time: float = 0.0,
        top_k       : int   = 5,
    ) -> Dict[str, Any]:
        """
        Ajanın tüm mevcut kanıtlarıyla DAGA çıkarım motorunu çalıştır.
        Abdüktif FIS füzyonu → TEM filtresi → İki Aşamalı Motor.
        """
        result = self.fis.abduce_intent(current_time, top_k)
        self.goal_probs = result.get("goal_probs", {})
        return result

    def direct_infer(
        self,
        evidence_state: Dict[str, Any],
        top_k         : int = 5,
    ) -> Dict[str, Any]:
        """
        Ham kanıt sözlüğüyle doğrudan iki aşamalı çıkarım yap
        (FIS ve TEM bypass ederek).
        """
        result = self.engine.run_inference(evidence_state, top_k=top_k)
        self.goal_probs = result.get("goal_probs", {})
        return result

    def __repr__(self) -> str:
        return (
            f"<ThreatAgent id={self.agent_id!r} label={self.label!r} "
            f"doctrine={self.doctrine!r} bkb={self.bkb!r}>"
        )


# ===========================================================================
# BÖLÜM 9 — Örnek Kullanım Senaryosu
# ===========================================================================

def build_example_scenario() -> ThreatAgent:
    """
    Örnek Senaryo: Asimetrik tehdit aktörü için minimal bir DAGA grafiği.

    Topoloji:
        B1 (silahlı_kapasite)  ─┐
        B2 (motivasyon_yüksek) ─┤→ X1 (saldırı_doktrini) ─→ G1 (alan_kontrolü)
        B3 (lojistik_hazır)    ─┘                           │
                                                            └→ A1 (pusu_kur)
                                                               A2 (sabotaj)
    """
    agent = ThreatAgent(
        agent_id = "ALPHA-01",
        label    = "Alfa Grubu Komutanı",
        doctrine = "asimetrik_savaş",
    )

    # ── Düğüm Tanımları ────────────────────────────────────────────────

    # B — İnanç Düğümleri
    agent.add_belief("B_silahlı",    "Silah kapasitesi mevcut",   reliability=0.85)
    agent.add_belief("B_motivasyon", "Motivasyon yüksek",         reliability=0.90)
    agent.add_belief("B_lojistik",   "Lojistik hazır",            reliability=0.75)
    agent.add_belief("B_istihbarat", "Düşman konumu biliniyor",   reliability=0.70)

    # X — Aksiyom Düğümleri
    agent.add_axiom("X_saldırı_dok", "Saldırı Doktrini Aktif", doctrine_weight=1.2)
    agent.add_axiom("X_fırsat_pencere", "Fırsat Penceresi Açık",  doctrine_weight=0.9)

    # G — Hedef Düğümleri
    agent.add_goal("G_alan_kontrolü", "Alan Kontrolü Sağla",
                   horizon=TimeHorizon.SHORT_TERM, priority=8, utility=2.0)
    agent.add_goal("G_lojistik_kes",  "Düşman Lojistiğini Kes",
                   horizon=TimeHorizon.MID_TERM,  priority=6, utility=1.5)

    # A — Eylem Düğümleri
    agent.add_action("A_pusu",    "Pusu Kur",          cost=1.5, feasibility=0.8)
    agent.add_action("A_sabotaj", "Kritik Altyapı Sabotajı", cost=2.0, feasibility=0.6)
    agent.add_action("A_keşif",   "İstihbarat Keşfi",  cost=0.5, feasibility=0.95)

    # ── Kenar Bağlantıları (AII Topoloji Kurallarına Uygun) ─────────────

    # B → X
    agent.connect("B_silahlı",    "X_saldırı_dok")
    agent.connect("B_motivasyon", "X_saldırı_dok")
    agent.connect("B_lojistik",   "X_fırsat_pencere")
    agent.connect("B_istihbarat", "X_fırsat_pencere")

    # X → G
    agent.connect("X_saldırı_dok",    "G_alan_kontrolü")
    agent.connect("X_fırsat_pencere", "G_alan_kontrolü")
    agent.connect("X_saldırı_dok",    "G_lojistik_kes")

    # G → A
    agent.connect("G_alan_kontrolü", "A_pusu")
    agent.connect("G_alan_kontrolü", "A_sabotaj")
    agent.connect("G_lojistik_kes",  "A_sabotaj")
    agent.connect("G_alan_kontrolü", "A_keşif")

    # ── CPR Tanımlamaları ──────────────────────────────────────────────

    # Eğer saldırı doktrini aktifse ve fırsat penceresi açıksa, alan kontrolü yüksek
    agent.add_cpr(
        head_variable = "G_alan_kontrolü",
        head_value    = True,
        conditions    = {"X_saldırı_dok": True, "X_fırsat_pencere": True},
        probability   = 0.87,
    )

    # Sadece saldırı doktrini aktifse
    agent.add_cpr(
        head_variable = "G_alan_kontrolü",
        head_value    = True,
        conditions    = {"X_saldırı_dok": True},
        probability   = 0.65,
    )

    agent.add_cpr(
        head_variable = "G_lojistik_kes",
        head_value    = True,
        conditions    = {"X_saldırı_dok": True},
        probability   = 0.55,
    )

    # ── Kültürel Parça ────────────────────────────────────────────────

    frag = CulturalFragment(
        fragment_id     = "FRAG_DIN_ETK",
        culture_name    = "Dini Motivasyon Katmanı",
        region          = "Orta Doğu",
        influence_score = 0.7,
    )
    frag.add_node(BeliefNode(
        "B_dini_meşruiyet", "Eylem dini olarak meşru kabul ediliyor", reliability=0.9
    ))
    frag.add_cpr(CPR(
        head_variable = "G_alan_kontrolü",
        head_value    = True,
        conditions    = {"B_dini_meşruiyet": True},
        probability   = 0.75,
    ))
    agent.add_cultural_fragment(frag, activate=True)

    # ── İstihbarat Raporları ──────────────────────────────────────────

    import time
    now = time.time()

    agent.receive_intel(
        source      = "Uydu_Görüntü_ALFA",
        data        = {
            "B_silahlı"   : True,
            "B_lojistik"  : True,
        },
        timestamp   = now - 3600,   # 1 saat önce
        reliability = 0.85,
    )

    agent.receive_intel(
        source      = "İnsani_İstihbarat_BETA",
        data        = {
            "B_motivasyon"  : True,
            "B_istihbarat"  : True,
            "B_dini_meşruiyet": True,
        },
        timestamp   = now - 1800,   # 30 dakika önce
        reliability = 0.70,
    )

    return agent


def run_demo() -> None:
    """DAGA sisteminin tam döngüsünü gösteren demo çalıştırıcı."""
    import time

    print("\n" + "=" * 70)
    print("  DAGA — Asimetrik Tehdit Niyet Çıkarım Sistemi")
    print("  Dartmouth Üniversitesi DAGA Mimarisine Dayalı")
    print("=" * 70 + "\n")

    agent = build_example_scenario()

    print(f"[DEMO] Ajan: {agent}")
    print(f"[DEMO] BKB: {agent.bkb}\n")

    # Topluluğa Ekle
    coi = CommunityOfInterest(
        coi_id        = "COI_ALFA_GRUBU",
        label         = "Alfa Grubu Operasyonel Hücresi",
        shared_beliefs= {"ideoloji": "asimetrik_direniş"},
    )
    coi.add_agent(agent)

    print(f"[DEMO] Topluluk: {coi}\n")

    # İki Aşamalı Çıkarım
    print("[DEMO] Çıkarım motoru çalıştırılıyor...\n")
    results = agent.infer(current_time=time.time(), top_k=3)

    print("\n" + "─" * 60)
    print("  ÇIKARIM SONUÇLARI")
    print("─" * 60)

    print("\n📍 En Olası Hedefler:")
    for label, prob in results.get("top_goals", []):
        bar = "█" * int(prob * 20)
        print(f"  • {label:<35} [{bar:<20}] {prob:.1%}")

    print("\n⚡ Öngörülen Eylemler (Yüksekten Düşüğe):")
    for rank, (label, prob) in enumerate(results.get("top_actions", []), 1):
        bar = "█" * int(prob * 20)
        print(f"  {rank}. {label:<35} [{bar:<20}] {prob:.1%}")

    print("\n" + "=" * 70)
    print("  Kolektif COI Hedef Olasılıkları:")
    collective = coi.collective_goal_probabilities()
    for goal_id, prob in sorted(collective.items(), key=lambda x: -x[1]):
        node = agent.bkb._nodes.get(goal_id)
        label = node.label if node else goal_id
        print(f"  • {label:<40} {prob:.4f}")
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Doğrudan çalıştırma
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_demo()
