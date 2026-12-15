"""Authored SYNTHETIC corpus content + golden Q&A spec. No real patient data anywhere.

All facts are fictional hackathon content (loosely modelled on public drug-interaction
concepts); nothing here is clinical advice. Tenants: HOSP_A, HOSP_B, HOSP_C.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Union

TENANTS = ("HOSP_A", "HOSP_B", "HOSP_C")


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]


Block = Union[str, Table]


@dataclass
class DocSpec:
    tenant: str
    key: str  # file stem == doc_id
    kind: Literal["pdf", "docx"]
    title: str
    sections: list[tuple[str, list[Block]]] = field(default_factory=list)

    @property
    def filename(self) -> str:
        return f"{self.key}.{self.kind}"


SYN = "This document is entirely synthetic, was generated for software testing, and is not clinical advice."


def _scope(tenant: str, topic: str) -> list[Block]:
    return [f"This guideline covers {topic} at {tenant}. {SYN}"]


# ============================================================================ HOSP_A
A_ANTICOAG = DocSpec("HOSP_A", "hosp_a_guideline_anticoagulation_azole", "pdf",
    "HOSP_A Clinical Guideline: Anticoagulation and Azole Antifungal Interactions", [
    ("1. SCOPE", _scope("HOSP_A", "oral anticoagulant selection and azole antifungal interaction management")),
    ("2. CYP450 INHIBITORS", [
        "Fluconazole (Diflucan, RxNorm 4450) inhibits CYP3A4 and CYP2C9. Inhibition of these enzymes raises plasma concentrations of co-prescribed substrates.",
    ]),
    ("3. CYP450 SUBSTRATES AND INTERACTIONS", [
        "Apixaban (Eliquis, RxNorm 1364430) is metabolized by CYP3A4. Fluconazole interacts with apixaban, increasing apixaban exposure and the risk of gastrointestinal bleeding.",
        "Warfarin (Coumadin, RxNorm 11289) is metabolized by CYP2C9. Fluconazole interacts with warfarin and can markedly raise the INR.",
    ]),
    ("4. INDICATIONS", [
        "Apixaban is indicated for atrial fibrillation (ICD-10 I48.91). Warfarin is indicated for atrial fibrillation (ICD-10 I48.91).",
    ]),
    ("5. DOSAGE TABLE", [
        Table(["Drug", "Indication (ICD-10)", "Standard dose", "Renal adjustment"], [
            ["apixaban (Eliquis)", "atrial fibrillation (I48.91)", "5 mg twice daily", "2.5 mg twice daily"],
            ["warfarin (Coumadin)", "atrial fibrillation (I48.91)", "INR-guided 2-10 mg daily", "none"],
        ]),
        "WARNING: Apixaban is contraindicated in active pathological bleeding. Dose adjustment of apixaban is required in chronic kidney disease (CKD, ICD-10 N18.9) when serum creatinine is at least 1.5 mg/dL with one additional risk criterion.",
        "WARNING: Warfarin is contraindicated in pregnancy.",
    ]),
    ("6. MONITORING", [
        "Check the INR within 3 days of starting fluconazole in a patient taking warfarin. Reassess the apixaban dose whenever eGFR changes.",
    ]),
])

A_LIPID = DocSpec("HOSP_A", "hosp_a_guideline_lipid_management", "pdf",
    "HOSP_A Clinical Guideline: Lipid Management and Statin Safety", [
    ("1. SCOPE", _scope("HOSP_A", "statin selection and statin safety")),
    ("2. STATIN SELECTION", [
        "Atorvastatin (Lipitor, RxNorm 83367) is indicated for hyperlipidemia (ICD-10 E78.5). Simvastatin (Zocor, RxNorm 36567) is indicated for hyperlipidemia (ICD-10 E78.5).",
    ]),
    ("3. CYP450 INHIBITORS", [
        "Fluconazole inhibits CYP3A4 and interacts with simvastatin, raising the risk of myopathy.",
    ]),
    ("4. CYP450 SUBSTRATES", [
        "Simvastatin is metabolized by CYP3A4. Atorvastatin is metabolized by CYP3A4.",
    ]),
    ("5. DOSAGE TABLE", [
        Table(["Drug", "Indication (ICD-10)", "Starting dose", "Maximum dose"], [
            ["atorvastatin (Lipitor)", "hyperlipidemia (E78.5)", "10-20 mg daily", "80 mg daily"],
            ["simvastatin (Zocor)", "hyperlipidemia (E78.5)", "10-20 mg nightly", "40 mg nightly"],
        ]),
        "WARNING: Simvastatin is contraindicated in hepatic impairment (ICD-10 K76.9) and pregnancy.",
    ]),
    ("6. FOLLOW-UP", ["Repeat the lipid panel 6 to 12 weeks after starting therapy."]),
])

A_DIABETES = DocSpec("HOSP_A", "hosp_a_guideline_diabetes_ckd", "pdf",
    "HOSP_A Clinical Guideline: Type 2 Diabetes in Chronic Kidney Disease", [
    ("1. SCOPE", _scope("HOSP_A", "glycemic management in patients with chronic kidney disease")),
    ("2. FIRST-LINE THERAPY", [
        "Metformin (Glucophage, RxNorm 6809) is indicated for type 2 diabetes mellitus (ICD-10 E11.9). Metformin is contraindicated in chronic kidney disease when eGFR is below 30 mL/min.",
        "Lisinopril (Zestril, RxNorm 29046) is indicated for hypertension (ICD-10 I10). Dose adjustment of lisinopril is required in chronic kidney disease (ICD-10 N18.9).",
    ]),
    ("3. DOSAGE TABLE", [
        Table(["eGFR (mL/min)", "Metformin action", "Lisinopril action"], [
            ["45 or higher", "full dose", "usual dose"],
            ["30 to 44", "reduce dose by 50 percent", "start 2.5-5 mg"],
            ["below 30", "stop metformin", "specialist review"],
        ]),
        "WARNING: Metformin is contraindicated in chronic kidney disease with eGFR below 30 mL/min.",
    ]),
])

A_SOP_PA = DocSpec("HOSP_A", "hosp_a_sop_prior_authorization", "docx",
    "HOSP_A SOP-PA-100: Prior Authorization Handling", [
    ("Purpose", [f"This SOP defines prior authorization (PA) handling at HOSP_A. {SYN}"]),
    ("Drugs Requiring Prior Authorization", [
        "Apixaban (Eliquis) requires prior authorization under rule PA-101. Clopidogrel (Plavix) does not require prior authorization when the generic is dispensed.",
        Table(["Rule", "Drug", "Criteria", "Turnaround"], [
            ["PA-101", "apixaban (Eliquis)", "documented I48.91 and eGFR within 90 days", "72 hours standard, 24 hours urgent"],
        ]),
    ]),
    ("Coverage Policy and Appeals", [
        "Coverage determinations at HOSP_A are governed by CMS coverage policy. Appeals must be filed within 60 days of a denial.",
        "Denied requests are escalated to the Clinical Compliance Auditor within 5 business days.",
    ]),
])

A_SOP_FORM = DocSpec("HOSP_A", "hosp_a_sop_formulary_tiers", "docx",
    "HOSP_A SOP-FM-200: Formulary Tiers", [
    ("Purpose", [f"This SOP lists formulary tiers and copays at HOSP_A. {SYN}"]),
    ("Tier Table", [
        Table(["Tier", "Description", "Examples", "Copay"], [
            ["Tier 1", "generic", "warfarin, metformin, lisinopril, atorvastatin", "5 USD"],
            ["Tier 2", "preferred brand", "Lipitor, Zestril", "25 USD"],
            ["Tier 3", "non-preferred brand, prior authorization required", "Eliquis", "60 USD"],
        ]),
    ]),
    ("Placement Notes", [
        "Eliquis (apixaban) is placed in Tier 3 and requires prior authorization. Warfarin (Coumadin) is placed in Tier 1.",
    ]),
])

# ============================================================================ HOSP_B
B_AMIO_WARF = DocSpec("HOSP_B", "hosp_b_guideline_amiodarone_warfarin", "pdf",
    "HOSP_B Clinical Guideline: Amiodarone and Warfarin Co-Management", [
    ("1. SCOPE", _scope("HOSP_B", "co-management of amiodarone and warfarin")),
    ("2. CYP450 INHIBITION", [
        "Amiodarone (Cordarone, RxNorm 703) inhibits CYP2C9 and CYP3A4. Warfarin (Coumadin, RxNorm 11289) is metabolized by CYP2C9.",
    ]),
    ("3. MANAGEMENT", [
        "Amiodarone interacts with warfarin and raises the INR. Reduce the warfarin dose by 30 to 50 percent when amiodarone is started.",
    ]),
    ("4. INDICATIONS", [
        "Amiodarone is indicated for atrial fibrillation (ICD-10 I48.91). Warfarin is indicated for atrial fibrillation (ICD-10 I48.91).",
    ]),
    ("5. DOSAGE TABLE", [
        Table(["Scenario", "Warfarin adjustment", "INR check"], [
            ["amiodarone started", "reduce dose 30-50 percent", "weekly for 6 weeks"],
            ["amiodarone stopped", "increase dose gradually", "weekly for 8 weeks"],
        ]),
        "WARNING: Warfarin is contraindicated in pregnancy.",
    ]),
])

B_NSAID = DocSpec("HOSP_B", "hosp_b_guideline_nsaid_anticoagulant", "pdf",
    "HOSP_B Clinical Guideline: NSAID Use in Anticoagulated Patients", [
    ("1. SCOPE", _scope("HOSP_B", "analgesic selection for patients taking anticoagulants")),
    ("2. ADVERSE INTERACTIONS", [
        "Ibuprofen (Advil, RxNorm 5640) interacts with warfarin, increasing the risk of gastrointestinal bleeding. Aspirin (RxNorm 1191) interacts with warfarin and also raises bleeding risk.",
    ]),
    ("3. CONTRAINDICATIONS", [
        "Ibuprofen is contraindicated in heart failure and in chronic kidney disease.",
    ]),
    ("4. ALTERNATIVES TABLE", [
        Table(["Analgesic", "Use with warfarin", "Main concern"], [
            ["ibuprofen (Advil)", "avoid", "bleeding and renal injury"],
            ["acetaminophen", "preferred", "hepatic dose cap"],
        ]),
        "WARNING: Ibuprofen is contraindicated in chronic kidney disease and heart failure.",
    ]),
])

B_PPI = DocSpec("HOSP_B", "hosp_b_guideline_ppi_clopidogrel", "pdf",
    "HOSP_B Clinical Guideline: Proton Pump Inhibitors and Clopidogrel", [
    ("1. SCOPE", _scope("HOSP_B", "acid suppression in patients taking clopidogrel")),
    ("2. CYP450 INHIBITION", [
        "Omeprazole (Prilosec, RxNorm 7646) inhibits CYP2C19. Omeprazole interacts with clopidogrel and reduces its antiplatelet effect.",
    ]),
    ("3. CYP450 SUBSTRATES", [
        "Clopidogrel (Plavix, RxNorm 32968) is metabolized by CYP2C19 to its active form. Omeprazole is indicated for gastroesophageal reflux disease (ICD-10 K21.9).",
    ]),
    ("4. DOSAGE TABLE", [
        Table(["Drug", "Indication (ICD-10)", "Dose", "Note"], [
            ["omeprazole (Prilosec)", "GERD (K21.9)", "20 mg daily", "avoid with clopidogrel"],
            ["clopidogrel (Plavix)", "stroke (I63.9)", "75 mg daily", "needs CYP2C19"],
        ]),
        "WARNING: Avoid concomitant omeprazole and clopidogrel. Omeprazole dose escalation is contraindicated in hepatic impairment (ICD-10 K76.9).",
    ]),
])

B_SOP_RENAL = DocSpec("HOSP_B", "hosp_b_sop_renal_dose_adjustment", "docx",
    "HOSP_B SOP-RD-300: Renal Dose Adjustment Policy", [
    ("Purpose", [f"This policy standardizes renal dose adjustment at HOSP_B. {SYN}"]),
    ("Dose Adjustment Table", [
        Table(["Drug", "eGFR 45 to 59", "eGFR 30 to 44", "eGFR below 30"], [
            ["metformin", "full dose", "reduce dose by 50 percent", "contraindicated"],
            ["digoxin", "monitor level", "reduce dose by 50 percent", "specialist review"],
            ["apixaban", "usual dose", "2.5 mg twice daily if criteria met", "specialist review"],
        ]),
        "Metformin requires dose adjustment when eGFR is 30 to 44. Metformin is contraindicated in chronic kidney disease when eGFR is below 30.",
    ]),
    ("Monitoring", [
        "The pharmacy reassesses renal function every 90 days for patients on adjusted doses. Dose adjustments are documented in the EHR by the clinical pharmacist.",
    ]),
])

B_SOP_PA = DocSpec("HOSP_B", "hosp_b_sop_prior_authorization", "docx",
    "HOSP_B SOP-PA-400: Prior Authorization Rules", [
    ("Purpose", [f"This SOP defines prior authorization rules at HOSP_B. {SYN}"]),
    ("Anticoagulant Rule", [
        "Rule PA-204: anticoagulant therapy for patients with atrial fibrillation and chronic kidney disease is governed by prior authorization and requires a nephrology consult.",
        "Clopidogrel brand (Plavix) requires prior authorization under rule PA-205.",
    ]),
    ("Turnaround and Appeals", [
        Table(["Request type", "Turnaround"], [["standard", "48 hours"], ["urgent", "12 hours"]]),
        "Coverage determinations at HOSP_B are governed by CMS coverage policy. Appeals must be filed within 30 days of a denial.",
    ]),
])

# ============================================================================ HOSP_C
C_HF = DocSpec("HOSP_C", "hosp_c_guideline_heart_failure_digoxin", "pdf",
    "HOSP_C Clinical Guideline: Digoxin in Heart Failure", [
    ("1. SCOPE", _scope("HOSP_C", "digoxin use in heart failure")),
    ("2. INDICATIONS", [
        "Digoxin (Lanoxin, RxNorm 3407) is indicated for heart failure (ICD-10 I50.9). Dose adjustment of digoxin is required in chronic kidney disease (ICD-10 N18.9).",
    ]),
    ("3. INTERACTIONS", [
        "Amiodarone (Cordarone, RxNorm 703) interacts with digoxin and increases the digoxin concentration. Reduce the digoxin dose by 50 percent when amiodarone is started.",
    ]),
    ("4. DOSAGE TABLE", [
        Table(["Drug", "Indication (ICD-10)", "Usual dose", "Renal adjustment"], [
            ["digoxin (Lanoxin)", "heart failure (I50.9)", "0.125-0.25 mg daily", "0.0625-0.125 mg daily"],
        ]),
        "WARNING: Digoxin dose adjustment is required in chronic kidney disease; toxicity risk rises when amiodarone is co-prescribed.",
    ]),
])

C_RIVA = DocSpec("HOSP_C", "hosp_c_guideline_amiodarone_rivaroxaban", "pdf",
    "HOSP_C Clinical Guideline: Amiodarone and Rivaroxaban", [
    ("1. SCOPE", _scope("HOSP_C", "anticoagulation with rivaroxaban in patients taking amiodarone")),
    ("2. CYP450 INTERACTIONS", [
        "Amiodarone (Cordarone, RxNorm 703) inhibits CYP3A4. Rivaroxaban (Xarelto, RxNorm 1114195) is metabolized by CYP3A4.",
        "Amiodarone interacts with rivaroxaban and increases rivaroxaban exposure. Rivaroxaban is indicated for atrial fibrillation (ICD-10 I48.91).",
    ]),
    ("3. DOSAGE TABLE", [
        Table(["Drug", "Indication (ICD-10)", "Standard dose", "Renal adjustment"], [
            ["rivaroxaban (Xarelto)", "atrial fibrillation (I48.91)", "20 mg once daily", "15 mg once daily"],
        ]),
        "WARNING: Rivaroxaban is contraindicated in hepatic impairment (ICD-10 K76.9). Dose adjustment of rivaroxaban is required in chronic kidney disease (ICD-10 N18.9): use 15 mg once daily when creatinine clearance is 15 to 50 mL/min.",
    ]),
])

C_SSRI = DocSpec("HOSP_C", "hosp_c_guideline_depression_bleeding", "pdf",
    "HOSP_C Clinical Guideline: SSRI Therapy and Bleeding Risk", [
    ("1. SCOPE", _scope("HOSP_C", "SSRI prescribing and bleeding-risk mitigation")),
    ("2. INDICATIONS AND INTERACTIONS", [
        "Sertraline (Zoloft, RxNorm 36437) is indicated for major depressive disorder (ICD-10 F32.9). Sertraline interacts with aspirin (RxNorm 1191), increasing the risk of gastrointestinal bleeding.",
    ]),
    ("3. DOSAGE TABLE", [
        Table(["Drug", "Indication (ICD-10)", "Starting dose", "Bleeding precaution"], [
            ["sertraline (Zoloft)", "depression (F32.9)", "50 mg daily", "review aspirin use"],
        ]),
        "WARNING: Aspirin is contraindicated in active gastrointestinal bleeding (ICD-10 K92.2).",
    ]),
])

C_TB = DocSpec("HOSP_C", "hosp_c_guideline_tuberculosis_rifampin", "pdf",
    "HOSP_C Clinical Guideline: Rifampin Enzyme Induction", [
    ("1. SCOPE", _scope("HOSP_C", "rifampin therapy and enzyme-induction interactions")),
    ("2. CYP450 INDUCERS", [
        "Rifampin (Rifadin, RxNorm 9384) is indicated for tuberculosis (ICD-10 A15.9). Rifampin induces CYP3A4 and CYP2C9.",
    ]),
    ("3. CYP450 SUBSTRATES AND INTERACTIONS", [
        "Atorvastatin (Lipitor, RxNorm 83367) is metabolized by CYP3A4. Rifampin interacts with atorvastatin and lowers statin exposure.",
        "Warfarin (Coumadin, RxNorm 11289) is metabolized by CYP2C9. Rifampin interacts with warfarin and lowers the INR, so the warfarin dose must be increased.",
    ]),
    ("4. DOSAGE TABLE", [
        Table(["Drug", "Effect of rifampin", "Action"], [
            ["warfarin (Coumadin)", "INR falls", "increase dose, check INR twice weekly"],
            ["atorvastatin (Lipitor)", "lower exposure", "consider higher statin dose"],
        ]),
        "WARNING: Rifampin is contraindicated in hepatic impairment (ICD-10 K76.9) when liver enzymes exceed five times the upper limit.",
    ]),
])

C_SOP_HIPAA = DocSpec("HOSP_C", "hosp_c_sop_hipaa_disha_privacy_manual", "docx",
    "HOSP_C SOP-PV-500: HIPAA / DISHA Privacy Manual", [
    ("Purpose", [f"This manual sets privacy and PHI handling rules at HOSP_C, aligned with HIPAA and DISHA-style consent principles. {SYN}"]),
    ("PHI Redaction Tokens", [
        "All PHI must be redacted before text is sent to any language model. Redaction uses the tokens below.",
        Table(["PHI type", "Redaction token", "Example (synthetic)"], [
            ["patient name", "[NAME]", "Jane Doe-Test"],
            ["medical record number", "[MRN]", "MRN-C-00000000"],
            ["social security number", "[SSN]", "000-00-0000"],
            ["phone number", "[PHONE]", "(555) 010-0000"],
        ]),
    ]),
    ("Minimum Necessary and Access Logging", [
        "Staff may access only the minimum necessary PHI for their role. Access logs are retained for 6 years.",
    ]),
    ("Breach Notification", [
        "Breaches must be reported to the Privacy Officer within 72 hours of discovery. Affected individuals must be notified within 60 days of discovery, in accordance with HIPAA.",
    ]),
])

C_SOP_FORM = DocSpec("HOSP_C", "hosp_c_sop_formulary_tiers_prior_auth", "docx",
    "HOSP_C SOP-FM-600: Formulary Tiers and Prior Authorization", [
    ("Purpose", [f"This SOP lists formulary tiers and prior authorization rules at HOSP_C. {SYN}"]),
    ("Tier Table", [
        Table(["Tier", "Description", "Examples"], [
            ["Tier 1", "generic", "warfarin, digoxin, metformin, atorvastatin"],
            ["Tier 3", "non-preferred brand, prior authorization required", "Xarelto"],
        ]),
        "Xarelto (rivaroxaban) is placed in Tier 3. Atorvastatin is placed in Tier 1.",
    ]),
    ("Prior Authorization Rules", [
        "Rivaroxaban (Xarelto) requires prior authorization under rule PA-601. Criteria: documented I48.91 and creatinine clearance within 30 days.",
        "Standard turnaround is 5 business days and urgent turnaround is 24 hours. Coverage determinations at HOSP_C are governed by CMS coverage policy.",
    ]),
])

DOCS: list[DocSpec] = [
    A_ANTICOAG, A_LIPID, A_DIABETES, A_SOP_PA, A_SOP_FORM,
    B_AMIO_WARF, B_NSAID, B_PPI, B_SOP_RENAL, B_SOP_PA,
    C_HF, C_RIVA, C_SSRI, C_TB, C_SOP_HIPAA, C_SOP_FORM,
]

# ============================================================================ FHIR (synthetic PHI seeds)
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
ICD10 = "http://hl7.org/fhir/sid/icd-10-cm"

PATIENTS = {
    "HOSP_A": dict(id="pt-a-001", given=["Maria"], family="Quillfeather", mrn="MRN-A-00482913", ssn="000-12-4821",
                   phone="(555) 010-4417", email="maria.quillfeather@example.test", dob="1951-03-14", sub="SUB-A-7741920"),
    "HOSP_B": dict(id="pt-b-001", given=["Dmitri"], family="Okonkwo-Vance", mrn="MRN-B-00771245", ssn="000-45-9032",
                   phone="(555) 010-7782", email="dmitri.okonkwo@example.test", dob="1947-11-02", sub="SUB-B-3380417"),
    "HOSP_C": dict(id="pt-c-001", given=["Priya"], family="Hallowell-Banerjee", mrn="MRN-C-00915530", ssn="000-78-1156",
                   phone="(555) 010-2290", email="priya.hallowell@example.test", dob="1958-07-29", sub="SUB-C-5520836"),
}

# (id, rxnorm, display, reason icd, reason display, dosage)
FHIR_PLAN = {
    "HOSP_A": dict(
        conditions=[("ckd", "N18.9", "Chronic kidney disease"), ("af", "I48.91", "Atrial fibrillation")],
        meds=[("apixaban", "1364430", "Eliquis", ("I48.91", "Atrial fibrillation"), "5 mg twice daily"),
              ("fluconazole", "4450", "Diflucan", None, "150 mg once")],
        cuds=[("interaction", ("4450", "Diflucan"), ("1364430", "Eliquis"), "Increased apixaban exposure and bleeding risk")],
        plan="Gold Rx Tier 3 - PA-101", payor="Synthetic Health Plan A"),
    "HOSP_B": dict(
        conditions=[("af", "I48.91", "Atrial fibrillation"), ("ckd", "N18.9", "Chronic kidney disease")],
        meds=[("warfarin", "11289", "Coumadin", ("I48.91", "Atrial fibrillation"), "INR-guided daily dose"),
              ("amiodarone", "703", "Cordarone", ("I48.91", "Atrial fibrillation"), "200 mg daily")],
        cuds=[("interaction", ("703", "Cordarone"), ("11289", "Coumadin"), "Raised INR"),
              ("contraindication", ("5640", "Advil"), ("N18.9", "Chronic kidney disease"), None)],
        plan="Silver Rx - PA-204 anticoagulant rule", payor="Synthetic Health Plan B"),
    "HOSP_C": dict(
        conditions=[("hf", "I50.9", "Heart failure"), ("ckd", "N18.9", "Chronic kidney disease")],
        meds=[("rivaroxaban", "1114195", "Xarelto", ("I48.91", "Atrial fibrillation"), "15 mg once daily"),
              ("amiodarone", "703", "Cordarone", ("I48.91", "Atrial fibrillation"), "200 mg daily")],
        cuds=[("interaction", ("703", "Cordarone"), ("1114195", "Xarelto"), "Increased rivaroxaban exposure")],
        plan="Platinum Rx Tier 3 - PA-601", payor="Synthetic Health Plan C"),
}

# ============================================================================ GOLDEN SET SPEC
# (tenant, hops, question, answer, [node_ids], [(doc_key, needle), ...])
G = dict[str, object]


def _g(tenant, hops, q, a, nodes, support):
    return dict(tenant_id=tenant, hop_count=hops, question=q, gold_answer=a,
                gold_node_ids=nodes, support=support)


A_AC, A_LIP, A_DM = A_ANTICOAG.key, A_LIPID.key, A_DIABETES.key
A_PA, A_FM = A_SOP_PA.key, A_SOP_FORM.key
B_AW, B_NS, B_PP, B_RD, B_PA = B_AMIO_WARF.key, B_NSAID.key, B_PPI.key, B_SOP_RENAL.key, B_SOP_PA.key
C_H, C_R, C_S, C_T, C_HI, C_FM = C_HF.key, C_RIVA.key, C_SSRI.key, C_TB.key, C_SOP_HIPAA.key, C_SOP_FORM.key

SINGLE_HOP = [
    _g("HOSP_A", 1, "What is the standard prior authorization turnaround for apixaban under rule PA-101 at HOSP_A?",
       "72 hours standard (24 hours urgent).", ["DRUG:apixaban", "POLICY:prior_authorization"],
       [(A_PA, "72 hours standard, 24 hours urgent")]),
    _g("HOSP_A", 1, "Which formulary tier is Eliquis (apixaban) placed in at HOSP_A?",
       "Tier 3 (non-preferred brand, prior authorization required).", ["DRUG:apixaban"],
       [(A_FM, "Eliquis (apixaban) is placed in Tier 3 and requires prior authorization")]),
    _g("HOSP_A", 1, "Which formulary tier is warfarin (Coumadin) placed in at HOSP_A?",
       "Tier 1 (generic).", ["DRUG:warfarin"], [(A_FM, "Warfarin (Coumadin) is placed in Tier 1")]),
    _g("HOSP_A", 1, "Within how many days must a prior authorization denial be appealed at HOSP_A?",
       "Within 60 days of a denial.", ["POLICY:prior_authorization"],
       [(A_PA, "Appeals must be filed within 60 days of a denial")]),
    _g("HOSP_A", 1, "Which regulation or policy governs coverage determinations at HOSP_A?",
       "CMS coverage policy.", ["REGULATION:cms_coverage"],
       [(A_PA, "Coverage determinations at HOSP_A are governed by CMS coverage policy")]),
    _g("HOSP_B", 1, "What are the standard and urgent prior authorization turnaround times at HOSP_B?",
       "Standard 48 hours; urgent 12 hours.", ["POLICY:prior_authorization"],
       [(B_PA, "| standard | 48 hours |")]),
    _g("HOSP_B", 1, "What dose action does HOSP_B require for metformin when eGFR is 30 to 44?",
       "Reduce the metformin dose by 50 percent.", ["DRUG:metformin", "CONDITION:chronic_kidney_disease"],
       [(B_RD, "Metformin requires dose adjustment when eGFR is 30 to 44")]),
    _g("HOSP_B", 1, "Is metformin allowed at HOSP_B when eGFR is below 30?",
       "No; metformin is contraindicated in chronic kidney disease when eGFR is below 30.",
       ["DRUG:metformin", "CONDITION:chronic_kidney_disease"],
       [(B_RD, "Metformin is contraindicated in chronic kidney disease when eGFR is below 30")]),
    _g("HOSP_B", 1, "Which prior authorization rule applies to the Plavix brand at HOSP_B?",
       "Rule PA-205.", ["DRUG:clopidogrel"],
       [(B_PA, "Clopidogrel brand (Plavix) requires prior authorization under rule PA-205")]),
    _g("HOSP_B", 1, "How often does the pharmacy reassess renal function for patients on adjusted doses at HOSP_B?",
       "Every 90 days.", [], [(B_RD, "reassesses renal function every 90 days")]),
    _g("HOSP_C", 1, "Within how long must affected individuals be notified of a breach at HOSP_C?",
       "Within 60 days of discovery (HIPAA).", ["REGULATION:hipaa"],
       [(C_HI, "Affected individuals must be notified within 60 days of discovery")]),
    _g("HOSP_C", 1, "What redaction token is used for a social security number at HOSP_C?",
       "[SSN]", [], [(C_HI, "| social security number | [SSN] |")]),
    _g("HOSP_C", 1, "How long are PHI access logs retained at HOSP_C?",
       "6 years.", [], [(C_HI, "Access logs are retained for 6 years")]),
    _g("HOSP_C", 1, "Which prior authorization rule applies to Xarelto (rivaroxaban) at HOSP_C?",
       "Rule PA-601.", ["DRUG:rivaroxaban", "POLICY:prior_authorization"],
       [(C_FM, "Rivaroxaban (Xarelto) requires prior authorization under rule PA-601")]),
    _g("HOSP_C", 1, "Who must receive a breach report within 72 hours of discovery at HOSP_C?",
       "The Privacy Officer.", ["REGULATION:hipaa"],
       [(C_HI, "Breaches must be reported to the Privacy Officer within 72 hours of discovery")]),
]

TWO_HOP = [
    _g("HOSP_A", 2, "Which CYP enzyme links the azole antifungal fluconazole to the anticoagulant apixaban?",
       "CYP3A4: fluconazole inhibits CYP3A4 and apixaban is metabolized by CYP3A4.",
       ["DRUG:fluconazole", "ENZYME:cyp3a4", "DRUG:apixaban"],
       [(A_AC, "Fluconazole (Diflucan, RxNorm 4450) inhibits CYP3A4 and CYP2C9"),
        (A_AC, "Apixaban (Eliquis, RxNorm 1364430) is metabolized by CYP3A4")]),
    _g("HOSP_A", 2, "Why does fluconazole raise the INR in a patient taking Coumadin?",
       "Fluconazole inhibits CYP2C9, which metabolizes warfarin (Coumadin), raising warfarin exposure and the INR.",
       ["DRUG:fluconazole", "ENZYME:cyp2c9", "DRUG:warfarin"],
       [(A_AC, "Fluconazole (Diflucan, RxNorm 4450) inhibits CYP3A4 and CYP2C9"),
        (A_AC, "Warfarin (Coumadin, RxNorm 11289) is metabolized by CYP2C9")]),
    _g("HOSP_A", 2, "Through which enzyme does fluconazole increase myopathy risk with simvastatin?",
       "CYP3A4 (fluconazole inhibits it; simvastatin is metabolized by it).",
       ["DRUG:fluconazole", "ENZYME:cyp3a4", "DRUG:simvastatin"],
       [(A_LIP, "Fluconazole inhibits CYP3A4 and interacts with simvastatin"),
        (A_LIP, "Simvastatin is metabolized by CYP3A4")]),
    _g("HOSP_A", 2, "Which drug that interacts with fluconazole requires prior authorization at HOSP_A, and under which rule?",
       "Apixaban (Eliquis), under rule PA-101.", ["DRUG:fluconazole", "DRUG:apixaban", "POLICY:prior_authorization"],
       [(A_AC, "Fluconazole interacts with apixaban"),
        (A_PA, "Apixaban (Eliquis) requires prior authorization under rule PA-101")]),
    _g("HOSP_A", 2, "Which drug that interacts with fluconazole requires a dose adjustment in chronic kidney disease (ICD-10 N18.9)?",
       "Apixaban (Eliquis).", ["DRUG:fluconazole", "DRUG:apixaban", "CONDITION:chronic_kidney_disease"],
       [(A_AC, "Fluconazole interacts with apixaban"),
        (A_AC, "Dose adjustment of apixaban is required in chronic kidney disease (CKD, ICD-10 N18.9)")]),
    _g("HOSP_B", 2, "By how much should the warfarin dose be reduced when amiodarone is started, and via which enzyme does the interaction occur?",
       "Reduce warfarin by 30 to 50 percent; amiodarone inhibits CYP2C9, which metabolizes warfarin.",
       ["DRUG:amiodarone", "ENZYME:cyp2c9", "DRUG:warfarin"],
       [(B_AW, "Amiodarone (Cordarone, RxNorm 703) inhibits CYP2C9 and CYP3A4"),
        (B_AW, "Reduce the warfarin dose by 30 to 50 percent when amiodarone is started")]),
    _g("HOSP_B", 2, "Which common analgesic should be avoided in an atrial fibrillation patient taking Coumadin, and why?",
       "Ibuprofen (Advil): it interacts with warfarin and increases gastrointestinal bleeding risk.",
       ["DRUG:ibuprofen", "DRUG:warfarin", "CONDITION:atrial_fibrillation"],
       [(B_NS, "Ibuprofen (Advil, RxNorm 5640) interacts with warfarin, increasing the risk of gastrointestinal bleeding"),
        (B_AW, "Warfarin is indicated for atrial fibrillation (ICD-10 I48.91)")]),
    _g("HOSP_B", 2, "Which enzyme does omeprazole inhibit that clopidogrel needs for activation?",
       "CYP2C19.", ["DRUG:omeprazole", "ENZYME:cyp2c19", "DRUG:clopidogrel"],
       [(B_PP, "Omeprazole (Prilosec, RxNorm 7646) inhibits CYP2C19"),
        (B_PP, "Clopidogrel (Plavix, RxNorm 32968) is metabolized by CYP2C19")]),
    _g("HOSP_B", 2, "Which drug that interacts with warfarin is contraindicated in both heart failure and chronic kidney disease?",
       "Ibuprofen.", ["DRUG:ibuprofen", "DRUG:warfarin", "CONDITION:heart_failure", "CONDITION:chronic_kidney_disease"],
       [(B_NS, "Ibuprofen (Advil, RxNorm 5640) interacts with warfarin"),
        (B_NS, "Ibuprofen is contraindicated in heart failure and in chronic kidney disease")]),
    _g("HOSP_C", 2, "Amiodarone raises the concentration of which heart-failure drug, and what dose reduction is advised?",
       "Digoxin; reduce the digoxin dose by 50 percent.", ["DRUG:amiodarone", "DRUG:digoxin", "CONDITION:heart_failure"],
       [(C_H, "Amiodarone (Cordarone, RxNorm 703) interacts with digoxin and increases the digoxin concentration"),
        (C_H, "Digoxin (Lanoxin, RxNorm 3407) is indicated for heart failure (ICD-10 I50.9)")]),
    _g("HOSP_C", 2, "Which CYP enzyme induced by rifampin metabolizes atorvastatin (Lipitor)?",
       "CYP3A4.", ["DRUG:rifampin", "ENZYME:cyp3a4", "DRUG:atorvastatin"],
       [(C_T, "Rifampin (Rifadin, RxNorm 9384) is indicated for tuberculosis (ICD-10 A15.9). Rifampin induces CYP3A4 and CYP2C9"),
        (C_T, "Atorvastatin (Lipitor, RxNorm 83367) is metabolized by CYP3A4")]),
    _g("HOSP_C", 2, "What happens to the INR when rifampin is given to a patient on Coumadin, and why?",
       "The INR falls: rifampin induces CYP2C9, which metabolizes warfarin, so the warfarin dose must be increased.",
       ["DRUG:rifampin", "ENZYME:cyp2c9", "DRUG:warfarin"],
       [(C_T, "Rifampin (Rifadin, RxNorm 9384) is indicated for tuberculosis (ICD-10 A15.9). Rifampin induces CYP3A4 and CYP2C9"),
        (C_T, "Rifampin interacts with warfarin and lowers the INR")]),
    _g("HOSP_C", 2, "Which drug that interacts with amiodarone needs a renal dose adjustment at HOSP_C?",
       "Rivaroxaban (Xarelto): use 15 mg once daily when creatinine clearance is 15 to 50 mL/min.",
       ["DRUG:amiodarone", "DRUG:rivaroxaban", "CONDITION:chronic_kidney_disease"],
       [(C_R, "Amiodarone interacts with rivaroxaban and increases rivaroxaban exposure"),
        (C_R, "Dose adjustment of rivaroxaban is required in chronic kidney disease")]),
    _g("HOSP_C", 2, "Which prior authorization rule applies to the anticoagulant that amiodarone interacts with at HOSP_C?",
       "Rule PA-601 (rivaroxaban / Xarelto).", ["DRUG:amiodarone", "DRUG:rivaroxaban", "POLICY:prior_authorization"],
       [(C_R, "Amiodarone interacts with rivaroxaban"),
        (C_FM, "Rivaroxaban (Xarelto) requires prior authorization under rule PA-601")]),
    _g("HOSP_C", 2, "For which bleeding condition is aspirin contraindicated in a patient whose SSRI sertraline interacts with it?",
       "Active gastrointestinal bleeding (ICD-10 K92.2).", ["DRUG:sertraline", "DRUG:aspirin", "CONDITION:gi_bleeding"],
       [(C_S, "Sertraline interacts with aspirin (RxNorm 1191), increasing the risk of gastrointestinal bleeding"),
        (C_S, "Aspirin is contraindicated in active gastrointestinal bleeding (ICD-10 K92.2)")]),
]

THREE_HOP = [
    _g("HOSP_A", 3, "Which co-prescribed anticoagulant, metabolized by an enzyme that fluconazole inhibits, needs dose adjustment in chronic kidney disease?",
       "Apixaban (Eliquis): fluconazole inhibits CYP3A4, apixaban is metabolized by CYP3A4, and apixaban requires dose adjustment in CKD.",
       ["DRUG:fluconazole", "ENZYME:cyp3a4", "DRUG:apixaban", "CONDITION:chronic_kidney_disease"],
       [(A_AC, "Fluconazole (Diflucan, RxNorm 4450) inhibits CYP3A4 and CYP2C9"),
        (A_AC, "Apixaban (Eliquis, RxNorm 1364430) is metabolized by CYP3A4"),
        (A_AC, "Dose adjustment of apixaban is required in chronic kidney disease")]),
    _g("HOSP_A", 3, "Fluconazole inhibits an enzyme that metabolizes a co-prescribed anticoagulant; which prior authorization rule governs that anticoagulant at HOSP_A?",
       "Rule PA-101 (apixaban / Eliquis), via CYP3A4.",
       ["DRUG:fluconazole", "ENZYME:cyp3a4", "DRUG:apixaban", "POLICY:prior_authorization"],
       [(A_AC, "Fluconazole (Diflucan, RxNorm 4450) inhibits CYP3A4 and CYP2C9"),
        (A_AC, "Apixaban (Eliquis, RxNorm 1364430) is metabolized by CYP3A4"),
        (A_PA, "Apixaban (Eliquis) requires prior authorization under rule PA-101")]),
    _g("HOSP_A", 3, "Which conditions contraindicate the statin whose CYP3A4 metabolism is inhibited by fluconazole?",
       "Simvastatin is contraindicated in hepatic impairment (K76.9) and pregnancy.",
       ["DRUG:fluconazole", "ENZYME:cyp3a4", "DRUG:simvastatin", "CONDITION:hepatic_impairment", "CONDITION:pregnancy"],
       [(A_AC, "Fluconazole (Diflucan, RxNorm 4450) inhibits CYP3A4 and CYP2C9"),
        (A_LIP, "Simvastatin is metabolized by CYP3A4"),
        (A_LIP, "Simvastatin is contraindicated in hepatic impairment (ICD-10 K76.9) and pregnancy")]),
    _g("HOSP_B", 3, "Which condition contraindicates the anticoagulant whose CYP2C9 metabolism is inhibited by amiodarone?",
       "Pregnancy (warfarin is contraindicated in pregnancy).",
       ["DRUG:amiodarone", "ENZYME:cyp2c9", "DRUG:warfarin", "CONDITION:pregnancy"],
       [(B_AW, "Amiodarone (Cordarone, RxNorm 703) inhibits CYP2C9 and CYP3A4"),
        (B_AW, "Warfarin (Coumadin, RxNorm 11289) is metabolized by CYP2C9"),
        (B_AW, "WARNING: Warfarin is contraindicated in pregnancy")]),
    _g("HOSP_B", 3, "Ibuprofen interacts adversely with warfarin, which is used for atrial fibrillation; which prior authorization rule governs anticoagulant therapy for atrial fibrillation patients who also have chronic kidney disease?",
       "Rule PA-204 (requires a nephrology consult).",
       ["DRUG:ibuprofen", "DRUG:warfarin", "CONDITION:atrial_fibrillation", "CONDITION:chronic_kidney_disease", "POLICY:prior_authorization"],
       [(B_NS, "Ibuprofen (Advil, RxNorm 5640) interacts with warfarin"),
        (B_AW, "Warfarin is indicated for atrial fibrillation (ICD-10 I48.91)"),
        (B_PA, "Rule PA-204: anticoagulant therapy for patients with atrial fibrillation and chronic kidney disease")]),
    _g("HOSP_B", 3, "Which brand-name prior authorization rule applies to the antiplatelet drug whose CYP2C19 activation is blocked by omeprazole?",
       "Rule PA-205 (Plavix / clopidogrel).",
       ["DRUG:omeprazole", "ENZYME:cyp2c19", "DRUG:clopidogrel", "POLICY:prior_authorization"],
       [(B_PP, "Omeprazole (Prilosec, RxNorm 7646) inhibits CYP2C19"),
        (B_PP, "Clopidogrel (Plavix, RxNorm 32968) is metabolized by CYP2C19"),
        (B_PA, "Clopidogrel brand (Plavix) requires prior authorization under rule PA-205")]),
    _g("HOSP_C", 3, "Which prior authorization rule governs the anticoagulant that is metabolized by an enzyme inhibited by amiodarone at HOSP_C?",
       "Rule PA-601 (rivaroxaban / Xarelto), via CYP3A4.",
       ["DRUG:amiodarone", "ENZYME:cyp3a4", "DRUG:rivaroxaban", "POLICY:prior_authorization"],
       [(C_R, "Amiodarone (Cordarone, RxNorm 703) inhibits CYP3A4"),
        (C_R, "Rivaroxaban (Xarelto, RxNorm 1114195) is metabolized by CYP3A4"),
        (C_FM, "Rivaroxaban (Xarelto) requires prior authorization under rule PA-601")]),
    _g("HOSP_C", 3, "What renal dose is used for the anticoagulant metabolized by the CYP enzyme that amiodarone inhibits?",
       "Rivaroxaban 15 mg once daily when creatinine clearance is 15 to 50 mL/min.",
       ["DRUG:amiodarone", "ENZYME:cyp3a4", "DRUG:rivaroxaban", "CONDITION:chronic_kidney_disease"],
       [(C_R, "Amiodarone (Cordarone, RxNorm 703) inhibits CYP3A4"),
        (C_R, "Rivaroxaban (Xarelto, RxNorm 1114195) is metabolized by CYP3A4"),
        (C_R, "use 15 mg once daily when creatinine clearance is 15 to 50 mL/min")]),
    _g("HOSP_C", 3, "Rifampin induces an enzyme that metabolizes a statin; which formulary tier is that statin in at HOSP_C?",
       "Tier 1 (atorvastatin, via CYP3A4).",
       ["DRUG:rifampin", "ENZYME:cyp3a4", "DRUG:atorvastatin"],
       [(C_T, "Rifampin (Rifadin, RxNorm 9384) is indicated for tuberculosis (ICD-10 A15.9). Rifampin induces CYP3A4 and CYP2C9"),
        (C_T, "Atorvastatin (Lipitor, RxNorm 83367) is metabolized by CYP3A4"),
        (C_FM, "Atorvastatin is placed in Tier 1")]),
    _g("HOSP_C", 3, "A patient with major depressive disorder takes Zoloft; for which gastrointestinal condition must the interacting antiplatelet be avoided?",
       "Active gastrointestinal bleeding (aspirin; ICD-10 K92.2).",
       ["CONDITION:major_depression", "DRUG:sertraline", "DRUG:aspirin", "CONDITION:gi_bleeding"],
       [(C_S, "Sertraline (Zoloft, RxNorm 36437) is indicated for major depressive disorder (ICD-10 F32.9)"),
        (C_S, "Sertraline interacts with aspirin (RxNorm 1191)"),
        (C_S, "Aspirin is contraindicated in active gastrointestinal bleeding (ICD-10 K92.2)")]),
]

GOLDEN_SPEC = SINGLE_HOP + TWO_HOP + THREE_HOP
