from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import numpy as np
import cv2
import os
import io
from deepface import DeepFace
import uvicorn
# ค่าพื้นฐาน ปรับได้ตามการวิเคราะห์ ROC/EER ของคุณ
MODEL = "ArcFace"
DETECTOR = "retinaface"
DIST_METRIC = "cosine"
THRESH = 0.35

app = FastAPI(title="Face Verify API", version="1.0.0")

# CORS (ปรับ origin ตามจริง)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ที่เก็บ embeddings ในหน่วยความจำ {employee_id: [np.ndarray, np.ndarray, ...]}
EMP_DB: Dict[str, List[np.ndarray]] = {}

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ---------- Utilities ----------
def read_image_from_upload(file: UploadFile) -> np.ndarray:
    content = file.file.read()
    data = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image")
    return img

def compute_embedding_from_image(img_bgr: np.ndarray) -> np.ndarray:
    # DeepFace.represent รองรับ img_path หรือ np.ndarray (BGR/RGB ก็ให้ผลเหมือนกันถ้าพบหน้า)
    reps = DeepFace.represent(
        img_path=img_bgr,
        model_name=MODEL,
        detector_backend=DETECTOR,
        enforce_detection=True
    )
    if not reps:
        raise HTTPException(status_code=422, detail="No face detected")
    emb = np.array(reps[0]["embedding"], dtype=np.float32)
    return emb

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return float(1 - np.dot(a, b) / denom)

def save_employee_embeddings(emp_id: str):
    # บันทึกเป็น .npy ต่อคน
    path = os.path.join(MODELS_DIR, f"{emp_id}.npy")
    if emp_id in EMP_DB and len(EMP_DB[emp_id]) > 0:
        arr = np.stack(EMP_DB[emp_id], axis=0)
        np.save(path, arr)

def load_all_embeddings():
    # โหลด embeddings เข้าหน่วยความจำ (ถ้ามีไฟล์อยู่)
    for fname in os.listdir(MODELS_DIR):
        if fname.endswith(".npy"):
            emp_id = os.path.splitext(fname)[0]
            arr = np.load(os.path.join(MODELS_DIR, fname))
            EMP_DB[emp_id] = [arr[i].astype(np.float32) for i in range(arr.shape[0])]

# โหลดตอนสตาร์ท
load_all_embeddings()

# ---------- Schemas ----------
class VerifyResponse(BaseModel):
    employee_id: str
    match: bool
    distance: float
    threshold: float

class EnrollResponse(BaseModel):
    employee_id: str
    templates: int

# ---------- Routes ----------
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "detector": DETECTOR, "metric": DIST_METRIC, "threshold": THRESH}

@app.get("/employees")
def list_employees():
    return {"employees": list(EMP_DB.keys())}

@app.post("/enroll", response_model=EnrollResponse)
async def enroll(
    employee_id: str = Form(...),
    image: UploadFile = File(...)
):
    """
    ลงทะเบียนพนักงาน:
    - ส่ง employee_id เป็น Form field
    - ส่งภาพใบหน้าเป็นไฟล์ image (jpeg/png)
    สามารถเรียกซ้ำเพื่อเพิ่มหลาย template ต่อคนได้
    """
    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=400, detail="image must be jpeg or png")

    img = read_image_from_upload(image)
    emb = compute_embedding_from_image(img)

    if employee_id not in EMP_DB:
        EMP_DB[employee_id] = []
    EMP_DB[employee_id].append(emb)

    # บันทึกลงดิสก์เพื่อความคงทน
    save_employee_embeddings(employee_id)

    return EnrollResponse(employee_id=employee_id, templates=len(EMP_DB[employee_id]))

@app.post("/verify", response_model=VerifyResponse)
async def verify(
    employee_id: str = Form(...),
    image: UploadFile = File(...)
):
    """
    ตรวจสอบใบหน้ากับ employee_id ที่ระบุ
    - ส่ง employee_id เป็น Form field
    - ส่งภาพใบหน้าเป็นไฟล์ image (jpeg/png)
    """
    if employee_id not in EMP_DB or len(EMP_DB[employee_id]) == 0:
        raise HTTPException(status_code=404, detail="Employee not enrolled")

    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=400, detail="image must be jpeg or png")

    img = read_image_from_upload(image)
    emb = compute_embedding_from_image(img)

    # คำนวณระยะกับทุก template แล้วเอาค่าน้อยสุด
    dists = [cosine_distance(emb, t) for t in EMP_DB[employee_id]]
    dist = min(dists) if len(dists) > 0 else 1.0
    match = dist < THRESH

    return VerifyResponse(
        employee_id=employee_id,
        match=match,
        distance=dist,
        threshold=THRESH
    )

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)
