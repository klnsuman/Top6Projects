"""Write data/synthetic/notes.jsonl: 20 hand-written, fully synthetic notes (no real patient data).

Each note targets specific guideline behaviour; `tests` says which. Gold codes are ICD-10-CM FY2027 and are
checked as billable by tests/test_icd.py. These notes exist so the pipeline can be developed and tested
without credentialed data; MIMIC-IV-Note results replace them once access is granted.
"""
import json
from pathlib import Path

NOTES = [
 ("s01", "inpatient", ["J18.9", "E11.22", "N18.31", "I12.9", "Z79.4"], "combination DM+CKD, HTN+CKD, insulin status",
  """DISCHARGE SUMMARY
History of Present Illness: 68 year old man with type 2 diabetes mellitus on insulin, hypertension and chronic kidney disease stage 3a admitted with fever, productive cough and a right lower lobe infiltrate.
Hospital Course: Treated for community acquired pneumonia with ceftriaxone and azithromycin. Blood glucose managed with basal-bolus insulin. Creatinine stable at baseline, eGFR 52.
Discharge Diagnoses:
1. Community acquired pneumonia, right lower lobe
2. Type 2 diabetes mellitus with diabetic chronic kidney disease
3. Chronic kidney disease stage 3a
4. Hypertension
5. Long term use of insulin"""),
 ("s02", "inpatient", ["I11.0", "I50.33", "I48.0", "Z79.01"], "HTN + heart failure combination, AF specificity",
  """DISCHARGE SUMMARY
HPI: 74 year old woman with hypertension and paroxysmal atrial fibrillation on apixaban presented with dyspnea and leg edema.
Hospital Course: Echo showed preserved ejection fraction 60% with diastolic dysfunction. Diuresed with IV furosemide. Rate controlled.
Discharge Diagnoses:
1. Acute on chronic diastolic heart failure
2. Hypertension
3. Paroxysmal atrial fibrillation
4. Long term current use of anticoagulant (apixaban)"""),
 ("s03", "inpatient", ["R07.9", "K21.9"], "negation: MI ruled out, no pneumonia, denies diabetes",
  """DISCHARGE SUMMARY
HPI: 52 year old man with chest pain at rest. Denies diabetes. No history of coronary disease.
Hospital Course: Serial troponins negative and stress test normal; myocardial infarction was ruled out. Chest x-ray showed no evidence of pneumonia. Symptoms improved with pantoprazole.
Discharge Diagnoses:
1. Chest pain
2. Gastroesophageal reflux disease"""),
 ("s04", "inpatient", ["J18.9", "J44.9"], "uncertain dx inpatient coded as established (II.H); ruled-out PE not coded",
  """DISCHARGE SUMMARY
HPI: 70 year old woman with COPD presenting with fever and cough.
Hospital Course: CTA chest negative, pulmonary embolism ruled out. Treated with ceftriaxone for suspected community acquired pneumonia with clinical improvement. COPD stable on home inhalers.
Discharge Diagnoses:
1. Suspected community acquired pneumonia
2. Chronic obstructive pulmonary disease"""),
 ("s05", "outpatient", ["R51.9"], "uncertain dx outpatient NOT coded; code the symptom (IV.H)",
  """CLINIC NOTE
Chief complaint: headache for 3 days.
Assessment: Headache. Possible migraine, will trial sumatriptan and keep a headache diary. Return in 2 weeks."""),
 ("s06", "inpatient", ["N17.9", "Z85.038", "Z80.3", "Z87.891"], "personal vs family history Z codes",
  """DISCHARGE SUMMARY
HPI: 66 year old man admitted with acute kidney injury after poor oral intake, creatinine 2.4 from baseline 1.0.
Past Medical History: History of colon cancer, status post resection 2019, no recurrence. Former smoker, quit 10 years ago.
Family History: Mother with breast cancer.
Hospital Course: IV fluids, creatinine improved to 1.2.
Discharge Diagnoses:
1. Acute kidney injury"""),
 ("s07", "inpatient", ["A41.51", "N39.0", "B96.20"], "sepsis with organism, UTI + organism code",
  """DISCHARGE SUMMARY
HPI: 81 year old woman with fever, dysuria and hypotension.
Hospital Course: Urine and blood cultures grew Escherichia coli. Treated for sepsis due to E. coli with urinary tract infection as the source.
Discharge Diagnoses:
1. Sepsis due to Escherichia coli
2. Urinary tract infection due to E. coli"""),
 ("s08", "inpatient", ["I13.0", "I50.22", "N18.4"], "HTN + HF + CKD -> I13 with companions",
  """DISCHARGE SUMMARY
HPI: 77 year old man with hypertension, chronic systolic heart failure and chronic kidney disease stage 4.
Hospital Course: Admitted for medication adjustment and volume management. Ejection fraction 30%.
Discharge Diagnoses:
1. Chronic systolic heart failure
2. Hypertension
3. Chronic kidney disease stage 4"""),
 ("s09", "inpatient", ["E11.65", "E11.22", "N18.2", "E78.5"], "multiple diabetic complications, CKD stage 2",
  """DISCHARGE SUMMARY
HPI: 59 year old woman with type 2 diabetes admitted with blood glucose above 450.
Hospital Course: Insulin drip then transitioned to oral agents. Urine albumin elevated; diabetic chronic kidney disease stage 2.
Discharge Diagnoses:
1. Type 2 diabetes mellitus with hyperglycemia
2. Type 2 diabetes mellitus with diabetic chronic kidney disease, CKD stage 2
3. Hyperlipidemia"""),
 ("s10", "inpatient", ["S52.502A", "W19.XXXA"], "injury 7th character + external cause",
  """DISCHARGE SUMMARY
HPI: 72 year old woman fell at home and sustained a closed fracture of the left distal radius.
Hospital Course: Closed reduction and splinting, initial encounter. Orthopedics follow-up in one week.
Discharge Diagnoses:
1. Closed fracture of lower end of left radius, initial encounter
2. Fall, initial encounter"""),
 ("s11", "inpatient", ["J96.01", "J44.1", "F17.210"], "acute respiratory failure + COPD exacerbation + tobacco",
  """DISCHARGE SUMMARY
HPI: 63 year old man who smokes one pack of cigarettes per day presented with worsening dyspnea, oxygen saturation 84% on room air.
Hospital Course: Required BiPAP for acute respiratory failure with hypoxia due to COPD exacerbation. Steroids and nebulizers given.
Discharge Diagnoses:
1. Acute respiratory failure with hypoxia
2. Chronic obstructive pulmonary disease with acute exacerbation
3. Nicotine dependence, cigarettes"""),
 ("s12", "outpatient", ["M79.662"], "rule-out outpatient: code the symptom",
  """CLINIC NOTE
Chief complaint: left calf pain for 4 days.
Assessment: Pain in left lower leg. Rule out deep vein thrombosis; venous duplex ordered today. Ice and elevation."""),
 ("s13", "outpatient", ["F33.1", "F41.1"], "mental health specificity",
  """CLINIC NOTE
Follow-up visit.
Assessment:
1. Major depressive disorder, recurrent, moderate - continue sertraline.
2. Generalized anxiety disorder - continue therapy."""),
 ("s14", "outpatient", ["E03.9", "E66.9", "Z68.35", "G47.33"], "BMI Z code with obesity",
  """CLINIC NOTE
Assessment:
1. Hypothyroidism, on levothyroxine.
2. Obesity, BMI 35.4.
3. Obstructive sleep apnea, uses CPAP nightly."""),
 ("s15", "inpatient", ["A08.4", "E86.0"], "'likely' coded inpatient; appendicitis negated",
  """DISCHARGE SUMMARY
HPI: 30 year old man with vomiting and diarrhea for two days.
Hospital Course: CT abdomen without signs of appendicitis. Likely viral gastroenteritis; treated with IV fluids for dehydration.
Discharge Diagnoses:
1. Likely viral gastroenteritis
2. Dehydration"""),
 ("s16", "inpatient", ["I50.21", "I25.10", "Z95.1"], "status Z code (bypass graft)",
  """DISCHARGE SUMMARY
HPI: 69 year old man with coronary artery disease, status post coronary artery bypass graft in 2015, presenting with acute systolic heart failure.
Hospital Course: Diuresis, ejection fraction 35%. No angina during admission.
Discharge Diagnoses:
1. Acute systolic heart failure
2. Coronary artery disease of native coronary artery without angina
3. Presence of coronary artery bypass graft"""),
 ("s17", "inpatient", ["I12.0", "N18.6", "D63.1", "Z99.2"], "ESRD: HTN combination stage 5/6 + manifestation code",
  """DISCHARGE SUMMARY
HPI: 58 year old woman with end stage renal disease on hemodialysis and hypertension.
Hospital Course: Hemoglobin 7.9; anemia in chronic kidney disease treated with erythropoietin at dialysis.
Discharge Diagnoses:
1. End stage renal disease
2. Hypertension
3. Anemia in chronic kidney disease
4. Dependence on renal dialysis"""),
 ("s18", "outpatient", ["I10", "E78.5"], "simple chronic conditions",
  """CLINIC NOTE
Assessment:
1. Essential hypertension, well controlled.
2. Hyperlipidemia."""),
 ("s19", "inpatient", ["J13", "J45.20"], "organism-specific pneumonia, asthma specificity",
  """DISCHARGE SUMMARY
HPI: 24 year old woman with mild intermittent asthma presenting with fever and pleuritic chest pain.
Hospital Course: Sputum and blood cultures grew Streptococcus pneumoniae. Treated with ceftriaxone. Asthma uncomplicated during stay.
Discharge Diagnoses:
1. Pneumonia due to Streptococcus pneumoniae
2. Mild intermittent asthma, uncomplicated"""),
 ("s20", "inpatient", ["N30.00", "E87.1"], "cystitis specificity + electrolyte",
  """DISCHARGE SUMMARY
HPI: 77 year old woman with dysuria and confusion.
Hospital Course: Urinalysis consistent with acute cystitis without hematuria. Sodium 124; hyponatremia corrected slowly with fluid restriction.
Discharge Diagnoses:
1. Acute cystitis without hematuria
2. Hyponatremia"""),
]

if __name__ == "__main__":
    out = Path(__file__).with_name("notes.jsonl")
    with open(out, "w") as f:
        for nid, setting, gold, tests, text in NOTES:
            f.write(json.dumps({"note_id": nid, "setting": setting, "gold": gold, "tests": tests, "text": text}) + "\n")
    print(f"wrote {len(NOTES)} notes -> {out}")
