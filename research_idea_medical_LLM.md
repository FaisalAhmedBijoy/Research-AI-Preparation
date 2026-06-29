# CONTRAST-Med: Contrastive Evidence Attribution with Disagreement-Calibrated Confidence for Multimodal Differential Diagnosis Support

---

## Target Venue

**IEEE Journal of Biomedical and Health Informatics (JBHI)**
Impact Factor ≈ 7.7 | Scope: AI-assisted clinical decision support, medical imaging, explainability

Backup venues:
- IEEE Transactions on Medical Imaging (TMI)
- IEEE EMBC 2027 (conference version / fast track)

---

## The Core Gap (Why This Is Novel)

Every RAG system reviewed in the literature — MMed-RAG, RULE, FactMM-RAG, HeteroRAG, MEGA-RAG, MedRAGChecker, and EvidenceTrace-Med — shares one structural assumption: retrieval finds evidence *in favor of* a generated claim. The pipeline's job is to locate support and measure how well-supported the output is.

This mirrors how a lawyer argues a case, not how a clinician makes a diagnosis.

Clinical diagnosis is inherently **contrastive**: the standard of care is **differential diagnosis**, where a clinician holds multiple competing hypotheses simultaneously and rules them out by asking which evidence fits and which evidence *contradicts* each hypothesis. A system that only shows supporting evidence does not replicate — or support — this reasoning process. Worse, it can systematically *suppress* the disconfirming signal that would have prevented a wrong diagnosis.

No published system (as of June 2026) explicitly retrieves and presents contradicting evidence alongside supporting evidence at the claim level, uses the degree of inter-evidence conflict as a calibration signal for output confidence, or evaluates whether contrastive presentation changes clinician decision quality.

**CONTRAST-Med** fills that gap.

---

## Proposed Title

> **CONTRAST-Med: Contrastive Multi-Source Evidence Attribution with Disagreement-Calibrated Confidence Intervals for Multimodal Differential Diagnosis**

---

## Abstract (Draft)

Retrieval-augmented generation (RAG) systems for clinical decision support have converged on a retrieve-and-support paradigm: for each generated claim, the system finds evidence that corroborates it and reports a grounding score. This paradigm mismatches clinical practice, where differential diagnosis requires explicit engagement with *disconfirming* evidence. We introduce CONTRAST-Med, the first multimodal RAG framework for dermatological diagnosis that performs **dual-path contrastive retrieval** — retrieving both supporting and contradicting evidence for each atomic diagnostic claim — and uses the **degree of inter-evidence disagreement** as a first-class signal to calibrate output confidence intervals. For each generated claim, CONTRAST-Med produces a structured output comprising: (i) a supporting evidence trace (image region + literature sentence), (ii) a contradicting evidence trace, (iii) a disagreement score quantifying semantic conflict between the two, and (iv) a calibrated confidence interval whose width is explicitly widened by the disagreement signal. We evaluate on ISIC 2019 and HAM10000 dermoscopy benchmarks with a PubMed retrieval corpus, measuring Expected Calibration Error (ECE), coverage-risk curves, and — critically — a **clinician decision quality study** comparing flat-RAG versus CONTRAST-Med outputs on matched cases. Our results show that contrastive attribution reduces ECE by X%, improves clinician diagnostic accuracy by Y%, and that disagreement score is a stronger predictor of model error than retrieval confidence alone. We release code, the structured rating protocol, and the annotated contrastive evidence dataset.

---

## Problem Statement

Given a dermoscopic image $I$ and a generated diagnostic report $R = \{c_1, c_2, \ldots, c_n\}$ (decomposed into atomic claims), existing systems compute:

$$\text{support}(c_i) = \max_{d \in \mathcal{D}} \text{sim}(c_i, d)$$

where $\mathcal{D}$ is the retrieval corpus. They report high confidence when support is high.

CONTRAST-Med instead computes, for each claim $c_i$:

$$\text{support}(c_i) = \max_{d^+ \in \mathcal{D}} \text{sim}(c_i, d^+)$$
$$\text{contradiction}(c_i) = \max_{d^- \in \mathcal{D}} \text{contra-sim}(c_i, d^-)$$
$$\text{disagreement}(c_i) = f\bigl(\text{support}(c_i),\ \text{contradiction}(c_i)\bigr)$$

The calibrated confidence interval for claim $c_i$ is then:

$$\hat{p}(c_i) \pm \underbrace{\alpha \cdot \text{disagreement}(c_i)}_{\text{conflict-inflated margin}}$$

This is the key architectural departure: confidence is not just a function of how well-supported a claim is, but also of how strongly the corpus *disagrees* with it.

---

## Key Novelties (IEEE Contribution Claims)

| # | Contribution | What Exists | What CONTRAST-Med Adds |
|---|---|---|---|
| 1 | **Dual-path contrastive retrieval** | All RAG systems retrieve supporting evidence only | First system to retrieve both supporting AND contradicting evidence per claim |
| 2 | **Disagreement-calibrated confidence** | RULE calibrates *how much* context; double-calibration schemes fuse KG+LLM confidence | First to use evidence conflict degree as an explicit confidence inflation signal |
| 3 | **Contrastive image-region attribution** | Grad-CAM / attention maps show regions *for* a diagnosis | First to produce paired saliency maps: regions that support vs. regions that contradict each claim |
| 4 | **Differential diagnosis structured output** | Flat narrative or claim list | Hypothesis-structured output: claim + supporting trace + contradicting trace + residual uncertainty |
| 5 | **Clinician decision quality evaluation** | Faithfulness ratings (does cited evidence match?) | Does contrastive presentation improve clinician diagnostic accuracy on matched cases? |

---

## Methodology

### 3.1 Claim Decomposition

Decompose generated report $R$ into atomic claims $\{c_i\}$ using an NLI-guided sentence splitter (following MedRAGChecker's approach), extended to tag each claim with its **diagnostic polarity**: assertion of pathology, negation of differential, or uncertainty hedge.

### 3.2 Dual-Path Contrastive Retriever

**Supporting path:** Standard dense retrieval (MedCPT or BioMedBERT encoder) over a PubMed + clinical guideline corpus. Top-$K$ passages ranked by cosine similarity to $c_i$.

**Contradicting path:** Retrieve passages that are *semantically relevant* to $c_i$ but *logically inconsistent* with it. Two strategies:
- **Negation-aware retrieval:** Negate the claim embedding using a learned offset (trained on NLI contradiction pairs from MedNLI) and retrieve top-$K$ nearest neighbors.
- **Contrastive fine-tuned encoder:** Fine-tune retriever on triplets $(c_i, d^+, d^-)$ where $d^+$ is a supporting passage and $d^-$ is a contradiction passage mined from clinical literature disagreement pairs.

### 3.3 Contrastive Image-Region Attribution

For each claim $c_i$:
1. Use a cross-attention vision-language model (e.g., BioViL-T or LLaVA-Med) to extract attention weights over image patches.
2. **Support map $S_i$:** attention weights when conditioned on $c_i$ (standard).
3. **Contradiction map $\overline{S}_i$:** attention weights when conditioned on the *negation* of $c_i$.
4. **Contrastive saliency:** $\Delta_i = S_i - \overline{S}_i$ — highlights regions that distinguish the claim from its negation.

### 3.4 Disagreement Score and Confidence Calibration

$$\text{disagreement}(c_i) = \sigma\bigl(\text{NLI-contra-prob}(c_i, d^-_{\text{top}})\bigr) \cdot \text{semantic-distance}(d^+_{\text{top}}, d^-_{\text{top}})$$

Final calibrated interval:

$$CI(c_i) = \hat{p}(c_i) \pm z_{0.95} \cdot \sqrt{\hat{p}(1-\hat{p})/n + \lambda \cdot \text{disagreement}(c_i)}$$

where $\lambda$ is a learned scalar calibrated on a held-out validation set using temperature scaling.

### 3.5 Differential Diagnosis Output Formatter

Each output claim is rendered as a structured card:

```
Claim: "Asymmetric pigmentation pattern consistent with melanoma."
  ├── Supporting: [Region A, saliency score 0.82] + [NEJM 2023, Sentence 4, entailment 0.91]
  ├── Contradicting: [Region C, saliency score 0.61] + [AAD Guidelines 2024, Sentence 12, contradiction 0.74]
  ├── Disagreement: 0.68  (HIGH — confidence interval widened)
  └── Calibrated confidence: 0.71 ± 0.14
```

---

## Datasets

| Dataset | Role |
|---|---|
| **ISIC 2019** (25,331 dermoscopy images, 8 classes) | Primary evaluation benchmark |
| **HAM10000** (10,015 images, 7 classes) | Cross-dataset generalization |
| **PH2** (200 images, expert annotations) | Contrastive saliency faithfulness evaluation |
| **PubMed + AAD/BAD Clinical Guidelines** | Retrieval corpus (text evidence) |
| **MedNLI** | Training contradicting retriever |
| **Clinician annotation study** (new) | 2 board-certified dermatologists, 100 matched cases |

---

## Evaluation Plan

### Automatic Metrics
- **ECE** (Expected Calibration Error) on claim-level confidence intervals — lower is better
- **AUROC** for detecting hallucinated claims using disagreement score alone vs. support score alone
- **Coverage-risk curves**: what fraction of cases can be confidently auto-triaged at each risk threshold
- **Retrieval quality**: NDCG@5 for supporting path; Contradiction-Recall@5 for contradicting path (against manually labeled contradiction pairs)

### Attribution Faithfulness
- **Intersection-over-Union (IoU)** of contrastive saliency maps vs. expert-annotated lesion masks (PH2)
- **Faithfulness score**: does removing the top-cited supporting region change the claim confidence? Does removing top-cited contradicting region change the disagreement score?

### Clinician Decision Quality Study (Primary Human Evaluation)
- 100 dermoscopy cases, stratified by difficulty (3 tiers)
- Within-subject: each clinician sees each case twice — once with flat-RAG output (supporting evidence only), once with CONTRAST-Med output (contrastive), order counterbalanced
- Measure: diagnostic accuracy, time-to-decision, confidence calibration (clinician-reported vs. actual), and qualitative preference
- Primary hypothesis: **contrastive presentation improves diagnostic accuracy on ambiguous cases** (difficulty tier 2–3) without degrading accuracy on clear cases (tier 1)

---

## Differentiation from EvidenceTrace-Med

EvidenceTrace-Med (the closest prior work) proposes:
- Three-source fused confidence interval (retrieval + image + LLM)
- Dual **supporting** attribution (region-to-claim AND sentence-to-claim)
- Clinician faithfulness rating ("does the cited evidence support the claim?")

CONTRAST-Med differs on every axis:

| Dimension | EvidenceTrace-Med | CONTRAST-Med |
|---|---|---|
| Retrieval direction | Supporting only | Supporting + contradicting |
| Confidence calibration signal | Three-source fusion | Disagreement between support and contradiction |
| Attribution type | Dual supporting (region + sentence) | Contrastive paired attribution (support vs. contradiction maps) |
| Output structure | Diagnostic narrative with evidence links | Differential diagnosis card with explicit evidence-for / evidence-against |
| Evaluation question | Is the cited evidence faithful? | Does seeing contradicting evidence improve clinician decisions? |

These are complementary, not competing systems. A future work section could note that CONTRAST-Med's contrastive attribution could be combined with EvidenceTrace-Med's three-source confidence fusion.

---

## Expected Contributions

1. **Algorithmic:** First dual-path contrastive retrieval architecture for medical RAG, with a learnable contradiction retriever trained on MedNLI-derived triplets.
2. **Calibration:** Proof that evidence disagreement score is a better predictor of model error than retrieval confidence alone on dermoscopic diagnosis tasks.
3. **Evaluation:** A structured clinician decision quality study protocol, reusable for any clinical RAG evaluation.
4. **Dataset release:** 100 expert-annotated contrastive evidence pairs (supporting + contradicting passages per claim) for ISIC-2019 cases — the first such resource in dermatological AI.
5. **Clinical argument:** Empirical demonstration that presenting contradicting evidence (not just supporting evidence) is causally responsible for improved clinician decisions on ambiguous cases.

---

## Limitations to Acknowledge (Shows Reviewers You Are Self-Aware)

- Contradicting retriever requires MedNLI-style supervision; its quality depends on availability of high-quality NLI pairs in dermatology (currently sparse)
- Study is scoped to dermoscopy — generalization to radiology or pathology is future work
- Clinician study is single-institution; multi-site replication is needed before clinical deployment claims
- Disagreement score conflates two sources of conflict (evidence disagreement vs. image-text disagreement); future work should disentangle these

---

## Suggested Paper Structure (8 Pages IEEE Two-Column)

1. **Introduction** (1 page) — The retrieve-and-support assumption; differential diagnosis as contrastive reasoning; paper contributions
2. **Related Work** (1 page) — RAG for medical VLMs, calibration literature, attribution methods; gap table
3. **CONTRAST-Med Framework** (2.5 pages) — Claim decomposition, dual-path retriever, contrastive saliency, disagreement calibration, output formatter
4. **Experimental Setup** (0.5 page) — Datasets, baselines, metrics
5. **Results** (1.5 pages) — Automatic metrics, attribution faithfulness, clinician study results; ablation on each component
6. **Discussion** (0.5 page) — When contrastive evidence helps most; failure modes; clinical deployment considerations
7. **Conclusion** (0.25 page)
8. **References** (0.75 page)

---

## Immediate Next Steps to Start This Project

- [ ] Reproduce MedRAGChecker's claim decomposition pipeline (open source, Jan 2026) as the claim extraction backbone
- [ ] Set up ISIC 2019 + HAM10000 + PubMed retrieval pipeline (MedCPT is available on HuggingFace)
- [ ] Mine contrastive passage pairs from MedNLI and PubMed contradiction-annotated corpora
- [ ] Train negation-aware retrieval offset on MedNLI triplets
- [ ] Design clinician study protocol and submit for IRB approval early (longest lead time)

---

*Generated as a research proposal document — June 2026*
