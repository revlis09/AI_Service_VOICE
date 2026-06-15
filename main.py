import os
from fastapi import FastAPI, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session, joinedload
from typing import List, Optional

import models
import schemas
from database import engine, get_db
from ml_model import process_complaint

# 데이터베이스 테이블 생성 (애플리케이션 시작 시 자동 구축)
models.Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="학생 민원·건의문 작성 도우미",
    description="FastAPI + SQLAlchemy ORM + HuggingFace ML 모델 기반 학생 건의안 정제 서비스",
    version="1.0.0"
)

# Static 및 Templates 절대 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(BASE_DIR, "static")
templates_dir = os.path.join(BASE_DIR, "templates")

# 디렉토리가 없을 시 임시 생성
if not os.path.exists(static_dir):
    os.makedirs(static_dir)
if not os.path.exists(templates_dir):
    os.makedirs(templates_dir)

app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=templates_dir)

# --- WEB PAGE ROUTES ---

@app.get("/", response_class=HTMLResponse)
def read_root(request: Request, db: Session = Depends(get_db)):
    """메인 대시보드 페이지 serving"""
    users = db.query(models.User).all()
    suggestions = db.query(models.Suggestion).order_by(models.Suggestion.created_at.desc()).all()
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "users": users, "suggestions": suggestions}
    )

# --- USER API ENDPOINTS ---

@app.post("/api/users", response_model=schemas.UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(user: schemas.UserCreate, db: Session = Depends(get_db)):
    """새로운 학생(사용자) 정보 등록 또는 기존 사용자 반환"""
    db_user = db.query(models.User).filter(
        models.User.name == user.name, 
        models.User.grade == user.grade
    ).first()
    
    if db_user:
        return db_user
        
    new_user = models.User(name=user.name, grade=user.grade)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user

@app.get("/api/users", response_model=List[schemas.UserResponse])
def get_users(db: Session = Depends(get_db)):
    """등록된 모든 학생 프로필 반환"""
    return db.query(models.User).all()

# --- SUGGESTION API ENDPOINTS ---

@app.post("/api/suggestions", status_code=status.HTTP_201_CREATED)
def create_suggestion(payload: schemas.SuggestionCreate, db: Session = Depends(get_db)):
    """학생의 민원을 분석(ML)하여 정제된 건의문을 생성하고 DB에 저장"""
    # 작성자 존재 여부 확인
    user = db.query(models.User).filter(models.User.id == payload.user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, 
            detail="선택한 학생 프로필을 찾을 수 없습니다."
        )
        
    # ML 모델 가동 (카테고리 분석, 톤 분석, 정중한 문체 변환)
    analysis = process_complaint(payload.original_text)
    
    # DB 인스턴스 생성
    new_suggestion = models.Suggestion(
        user_id=payload.user_id,
        original_text=payload.original_text,
        category=analysis["category"],
        generated_title=analysis["generated_title"],
        generated_content=analysis["generated_content"]
    )
    
    db.add(new_suggestion)
    db.commit()
    db.refresh(new_suggestion)

    # tone_label 등 ML 분석 결과를 함께 반환 (JS에서 배지 업데이트에 필요)
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={
            "id": new_suggestion.id,
            "user_id": new_suggestion.user_id,
            "original_text": new_suggestion.original_text,
            "category": new_suggestion.category,
            "generated_title": new_suggestion.generated_title,
            "generated_content": new_suggestion.generated_content,
            "created_at": new_suggestion.created_at.isoformat(),
            "tone_label": analysis["tone_label"],
            "tone_score": analysis["tone_score"],
            "is_hf_used": analysis["is_hf_used"],
        }
    )

@app.get("/api/suggestions", response_model=List[schemas.SuggestionResponse])
def get_suggestions(
    category: Optional[str] = None, 
    search: Optional[str] = None, 
    db: Session = Depends(get_db)
):
    """건의문 전체 검색 및 카테고리 필터링"""
    query = db.query(models.Suggestion).options(joinedload(models.Suggestion.user))
    
    # 카테고리 필터링
    if category and category != "전체":
        query = query.filter(models.Suggestion.category == category)
        
    # 검색어 처리 (원문, 생성된 제목, 생성된 내용에서 대소문자 구분 없이 검색)
    if search:
        search_filter = f"%{search}%"
        query = query.filter(
            models.Suggestion.original_text.ilike(search_filter) |
            models.Suggestion.generated_title.ilike(search_filter) |
            models.Suggestion.generated_content.ilike(search_filter)
        )
        
    return query.order_by(models.Suggestion.created_at.desc()).all()

@app.delete("/api/suggestions/{suggestion_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_suggestion(suggestion_id: int, db: Session = Depends(get_db)):
    """건의문 삭제 API"""
    db_suggestion = db.query(models.Suggestion).filter(models.Suggestion.id == suggestion_id).first()
    if not db_suggestion:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, 
            detail="삭제할 건의문을 찾을 수 없습니다."
        )
    db.delete(db_suggestion)
    db.commit()
    return JSONResponse(content={"message": "성공적으로 삭제되었습니다."})
