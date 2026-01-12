from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import List, Dict, Optional
import numpy as np
import cv2
import os
import io
from deepface import DeepFace
import uvicorn
from datetime import datetime
from dotenv import load_dotenv

# โหลดค่าจากไฟล์ .env
load_dotenv()

# ค่าพื้นฐาน ปรับได้ตามการวิเคราะห์ ROC/EER ของคุณ
MODEL = "ArcFace"
DETECTOR = "retinaface"
DIST_METRIC = "cosine"
THRESH = 0.35

# อ่าน API Key จาก .env
API_KEY = os.getenv("API_KEY", "")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")

# ถ้าไม่มี ADMIN_API_KEY ให้ใช้ API_KEY แทน
if not ADMIN_API_KEY:
    ADMIN_API_KEY = API_KEY

print(f"API_KEY loaded: {API_KEY[:5]}..." if API_KEY else "API_KEY not found")

app = FastAPI(title="Face Verify API", version="1.0.0")

# CORS (ปรับ origin ตามจริง)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ที่เก็บ embeddings ในหน่วยความจำ {employee_code: [np.ndarray, np.ndarray, ...]}
EMP_DB: Dict[str, List[np.ndarray]] = {}

# กำหนดโฟลเดอร์หลักสำหรับเก็บโมเดล
BASE_MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(BASE_MODELS_DIR, exist_ok=True)

# ตัวตรวจสอบ Bearer Token
security = HTTPBearer()

# ---------- Authentication ----------
def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """
    ตรวจสอบความถูกต้องของ API Key
    """
    token = credentials.credentials
    
    # ตรวจสอบว่าเป็น API Key ที่ถูกต้องหรือไม่
    if token == ADMIN_API_KEY:
        return {"role": "admin", "name": "Administrator"}
    elif token == API_KEY:
        return {"role": "user", "name": "User"}
    else:
        raise HTTPException(
            status_code=401,
            detail="Invalid API Key",
            headers={"WWW-Authenticate": "Bearer"},
        )

# ฟังก์ชันสำหรับสร้างและรับพาธของโฟลเดอร์ตามปีและเดือน
def get_models_dir(create=True):
    now = datetime.now()
    year_dir = str(now.year)
    month_dir = f"{now.month:02d}"
    
    year_path = os.path.join(BASE_MODELS_DIR, year_dir)
    month_path = os.path.join(year_path, month_dir)
    
    if create:
        os.makedirs(year_path, exist_ok=True)
        os.makedirs(month_path, exist_ok=True)
    
    return month_path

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
    # บันทึกเป็น .npy ต่อคน ในโฟลเดอร์ตามปี/เดือน
    models_dir = get_models_dir()
    path = os.path.join(models_dir, f"{emp_id}.npy")
    if emp_id in EMP_DB and len(EMP_DB[emp_id]) > 0:
        arr = np.stack(EMP_DB[emp_id], axis=0)
        np.save(path, arr)
        
        # สร้างไฟล์ index เพื่อบันทึกตำแหน่งล่าสุดของไฟล์
        index_path = os.path.join(BASE_MODELS_DIR, f"{emp_id}.index")
        with open(index_path, "w") as f:
            f.write(os.path.relpath(path, BASE_MODELS_DIR))

def get_employee_file_path(emp_id: str) -> str:
    """
    ค้นหาตำแหน่งไฟล์ล่าสุดของพนักงาน
    """
    # ตรวจสอบจากไฟล์ index ก่อน
    index_path = os.path.join(BASE_MODELS_DIR, f"{emp_id}.index")
    if os.path.exists(index_path):
        with open(index_path, "r") as f:
            rel_path = f.read().strip()
            return os.path.join(BASE_MODELS_DIR, rel_path)
    
    # ถ้าไม่มีไฟล์ index ให้ค้นหาในทุกโฟลเดอร์
    for year in os.listdir(BASE_MODELS_DIR):
        year_path = os.path.join(BASE_MODELS_DIR, year)
        if not os.path.isdir(year_path) or not year.isdigit():
            continue
            
        for month in os.listdir(year_path):
            month_path = os.path.join(year_path, month)
            if not os.path.isdir(month_path) or not month.isdigit():
                continue
                
            file_path = os.path.join(month_path, f"{emp_id}.npy")
            if os.path.exists(file_path):
                return file_path
                
    return None

def load_all_embeddings():
    # โหลด embeddings เข้าหน่วยความจำ (ถ้ามีไฟล์อยู่)
    # วนหาทุกโฟลเดอร์ปี/เดือน
    for year in os.listdir(BASE_MODELS_DIR):
        year_path = os.path.join(BASE_MODELS_DIR, year)
        if not os.path.isdir(year_path):
            continue
            
        if year.isdigit():  # เป็นโฟลเดอร์ปี
            for month in os.listdir(year_path):
                month_path = os.path.join(year_path, month)
                if not os.path.isdir(month_path):
                    continue
                    
                if month.isdigit():  # เป็นโฟลเดอร์เดือน
                    for fname in os.listdir(month_path):
                        if fname.endswith(".npy"):
                            emp_id = os.path.splitext(fname)[0]
                            arr = np.load(os.path.join(month_path, fname))
                            EMP_DB[emp_id] = [arr[i].astype(np.float32) for i in range(arr.shape[0])]

# โหลดตอนสตาร์ท
load_all_embeddings()

# ---------- Schemas ----------
class VerifyResponse(BaseModel):
    employee_code: str
    match: bool
    distance: float
    threshold: float

class EnrollResponse(BaseModel):
    employee_code: str
    templates: int

# ---------- Routes ----------
@app.get("/health")
def health(user_info: dict = Depends(verify_api_key)):
    """
    ตรวจสอบสถานะระบบ
    """
    return {
        "status": "ok", 
        "model": MODEL, 
        "detector": DETECTOR, 
        "metric": DIST_METRIC, 
        "threshold": THRESH,
        "user": user_info["name"]
    }

@app.get("/employees")
def list_employees(
    page: int = 1, 
    limit: int = 10,
    user_info: dict = Depends(verify_api_key)
):
    """
    แสดงรายชื่อพนักงานทั้งหมดแบบแบ่งหน้า
    - page: หน้าที่ต้องการ (เริ่มจาก 1)
    - limit: จำนวนรายการต่อหน้า
    """
    all_employees = list(EMP_DB.keys())
    
    # คำนวณ pagination
    total_employees = len(all_employees)
    total_pages = max(1, (total_employees + limit - 1) // limit)  # Ceiling division
    
    # ตรวจสอบและปรับค่า page ให้อยู่ในช่วงที่ถูกต้อง
    page = max(1, min(page, total_pages))
    
    # คำนวณ start และ end index
    start_idx = (page - 1) * limit
    end_idx = min(start_idx + limit, total_employees)
    
    # ดึงข้อมูลตามช่วง
    paginated_employees = all_employees[start_idx:end_idx]
    
    return {
        "employees": paginated_employees,
        "pagination": {
            "total": total_employees,
            "page": page,
            "limit": limit,
            "total_pages": total_pages
        }
    }

@app.post("/enroll", response_model=EnrollResponse)
async def enroll(
    employee_code: str = Form(...),
    image: UploadFile = File(...),
    user_info: dict = Depends(verify_api_key)
):
    """
    ลงทะเบียนพนักงาน:
    - ส่ง employee_code เป็น Form field
    - ส่งภาพใบหน้าเป็นไฟล์ image (jpeg/png)
    สามารถเรียกซ้ำเพื่อเพิ่มหลาย template ต่อคนได้
    """
    # ตรวจสอบสิทธิ์ (เฉพาะ admin สามารถลงทะเบียนได้)
    if user_info["role"] != "admin":
        raise HTTPException(status_code=403, detail="Permission denied. Admin role required")
        
    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=400, detail="image must be jpeg or png")

    img = read_image_from_upload(image)
    emb = compute_embedding_from_image(img)

    if employee_code not in EMP_DB:
        EMP_DB[employee_code] = []
    EMP_DB[employee_code].append(emb)

    # บันทึกลงดิสก์เพื่อความคงทน
    save_employee_embeddings(employee_code)

    return EnrollResponse(employee_code=employee_code, templates=len(EMP_DB[employee_code]))

@app.post("/verify", response_model=VerifyResponse)
async def verify(
    employee_code: str = Form(...),
    image: UploadFile = File(...),
    user_info: dict = Depends(verify_api_key)
):
    """
    ตรวจสอบใบหน้ากับ employee_code ที่ระบุ
    - ส่ง employee_code เป็น Form field
    - ส่งภาพใบหน้าเป็นไฟล์ image (jpeg/png)
    """
    if employee_code not in EMP_DB or len(EMP_DB[employee_code]) == 0:
        raise HTTPException(status_code=404, detail="Employee not enrolled")

    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=400, detail="image must be jpeg or png")

    img = read_image_from_upload(image)
    emb = compute_embedding_from_image(img)

    # คำนวณระยะกับทุก template แล้วเอาค่าน้อยสุด
    dists = [cosine_distance(emb, t) for t in EMP_DB[employee_code]]
    dist = min(dists) if len(dists) > 0 else 1.0
    match = dist < THRESH

    return VerifyResponse(
        employee_code=employee_code,
        match=match,
        distance=dist,
        threshold=THRESH
    )

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)