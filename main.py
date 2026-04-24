import os
import io
from typing import List, Dict, Any

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# ----------------------------------------------------------------
# App
# ----------------------------------------------------------------

app = FastAPI(
    title="Hospital Fraud Detection API",
    description=(
        "Uses LangChain + OpenAI GPT-4o to analyse hospital prescriptions "
        "and classify each record as LEGITIMATE, SUSPICIOUS, or FRAUD."
    ),
    version="2.0.0",
)

# ----------------------------------------------------------------
# LangChain / OpenAI setup
# ----------------------------------------------------------------

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    api_key=OPENAI_API_KEY,
)

FRAUD_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a senior medical fraud analyst at a health insurance company.
Your job is to review hospital prescription records and detect fraud.

Rules:
1. LEGITIMATE  - The prescribed medicine is a well-known, standard treatment for the current diagnosis.
2. SUSPICIOUS  - The medicine does NOT match the current diagnosis, but the patient has been
                 prescribed that same medicine for a DIFFERENT diagnosis in their previous visit history.
                 This could be a continuation of prior treatment or a billing irregularity.
3. FRAUD       - The medicine does NOT match the current diagnosis AND it has NEVER appeared
                 in the patient's previous prescription history. This strongly indicates a
                 fraudulent or fabricated prescription.

You must respond with ONLY valid JSON in this exact format, no extra text:
{{
  "category": "LEGITIMATE or SUSPICIOUS or FRAUD",
  "reason": "<one clear sentence explaining why>"
}}""",
    ),
    (
        "human",
        """Analyse this prescription record:

Patient            : {customer_name}
Doctor             : {doctor} ({specialization})
Current Diagnosis  : {diagnosis}
Medicine Prescribed: {medicine}

Patient's previous prescription history (all past visits):
{previous_history}

Classify this record as LEGITIMATE, SUSPICIOUS, or FRAUD and explain why.""",
    ),
])

chain = FRAUD_PROMPT | llm | JsonOutputParser()

# ----------------------------------------------------------------
# Required columns
# ----------------------------------------------------------------

REQUIRED_SHEET1_COLS = [
    "Customer Name", "Doctor Attended", "Doctor Specialization",
    "Diagnosis by Doctor", "Medicines Prescribed",
    "Consultation Fee", "Medicine Cost", "Total Cost",
]
REQUIRED_SHEET2_COLS = ["Customer Name", "Medicines Prescribed", "Diagnosis"]


# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------

def build_history_text(customer: str, prev_df: pd.DataFrame) -> str:
    mask = prev_df["Customer Name"].str.strip().str.lower() == customer.strip().lower()
    history = prev_df.loc[mask].copy()

    if history.empty:
        return "No previous records found for this patient."

    lines = []
    for _, row in history.iterrows():
        date = str(row.get("Visit Date", "unknown date")).strip()
        diag = str(row.get("Diagnosis", "unknown")).strip()
        med  = str(row.get("Medicines Prescribed", "unknown")).strip()
        lines.append(f"  - {date}: Diagnosed with '{diag}', prescribed '{med}'")

    return "\n".join(lines)


async def analyse_record(row: pd.Series, prev_df: pd.DataFrame) -> Dict[str, Any]:
    customer  = str(row["Customer Name"]).strip()
    doctor    = str(row["Doctor Attended"]).strip()
    spec      = str(row["Doctor Specialization"]).strip()
    diagnosis = str(row["Diagnosis by Doctor"]).strip()
    medicine  = str(row["Medicines Prescribed"]).strip()

    history_text = build_history_text(customer, prev_df)

    ai_result = await chain.ainvoke({
        "customer_name":    customer,
        "doctor":           doctor,
        "specialization":   spec,
        "diagnosis":        diagnosis,
        "medicine":         medicine,
        "previous_history": history_text,
    })

    return {
        "customer_name":         customer,
        "doctor_attended":       doctor,
        "doctor_specialization": spec,
        "diagnosis":             diagnosis,
        "medicine_prescribed":   medicine,
        "consultation_fee":      row["Consultation Fee"],
        "medicine_cost":         row["Medicine Cost"],
        "total_cost":            row["Total Cost"],
        "category":              ai_result.get("category", "UNKNOWN"),
        "reason":                ai_result.get("reason", ""),
    }


# ----------------------------------------------------------------
# Routes
# ----------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    return {
        "service":  "Hospital Fraud Detection API",
        "model":    "gpt-4o via LangChain",
        "docs":     "/docs",
        "endpoint": "POST /detect-fraud",
    }


@app.post("/detect-fraud", tags=["Fraud Detection"])
async def detect_fraud(file: UploadFile = File(...)):
    """
    Upload an Excel file with two sheets:
    - Sheet 1 (Current Records): today's patient visits.
    - Sheet 2 (Previous Records): full prescription history per patient.

    OpenAI GPT-4o via LangChain analyses each record and returns:
    - LEGITIMATE : medicine is appropriate for the diagnosis.
    - SUSPICIOUS : medicine does not match diagnosis but appears in patient history.
    - FRAUD      : medicine matches neither diagnosis nor any prior prescription.
    """
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY environment variable is not set.",
        )

    if not file.filename.lower().endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Only .xlsx / .xls files are accepted.")

    content = await file.read()

    try:
        current_df  = pd.read_excel(io.BytesIO(content), sheet_name=0)
        previous_df = pd.read_excel(io.BytesIO(content), sheet_name=1)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse Excel file: {exc}")

    missing1 = [c for c in REQUIRED_SHEET1_COLS if c not in current_df.columns]
    if missing1:
        raise HTTPException(status_code=422, detail=f"Sheet 1 missing columns: {missing1}")

    missing2 = [c for c in REQUIRED_SHEET2_COLS if c not in previous_df.columns]
    if missing2:
        raise HTTPException(status_code=422, detail=f"Sheet 2 missing columns: {missing2}")

    results: List[Dict[str, Any]] = []
    summary = {"LEGITIMATE": 0, "SUSPICIOUS": 0, "FRAUD": 0}

    for _, row in current_df.iterrows():
        record = await analyse_record(row, previous_df)
        results.append(record)
        cat = record.get("category", "UNKNOWN")
        if cat in summary:
            summary[cat] += 1

    fraud_cases      = [r for r in results if r["category"] == "FRAUD"]
    suspicious_cases = [r for r in results if r["category"] == "SUSPICIOUS"]

    return JSONResponse({
        "file":             file.filename,
        "model":            "gpt-4o",
        "total_records":    len(results),
        "summary":          summary,
        "fraud_cases":      fraud_cases,
        "suspicious_cases": suspicious_cases,
        "all_records":      results,
    })
