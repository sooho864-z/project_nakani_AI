# MAIN.py

import os
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
import analyzer

# --- ✨ 여기가 수정된 핵심 부분입니다! (Lifespan) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 서버의 생명주기(lifespan) 동안 실행될 로직입니다.
    서버가 켜질 때 (yield 이전) 모델 예열 및 필요 데이터 로드를 수행합니다.
    """
    print("FastAPI 서버가 시작 준비에 들어갑니다.")
    
    # 1. 모델 예열
    analyzer.initialize_model()
    
    # 2. interview.json 파일 로드
    try:
        # 현재 파일(MAIN.py)의 위치를 기준으로 interview.json의 동적 경로 생성
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_dir, '..'))
        json_path = os.path.join(project_root, '02. web', 'malhaebom', 'public', 'autobiography', 'interview.json')
        
        with open(json_path, 'r', encoding='utf-8') as f:
            interview_data = json.load(f)
        
        # 로드한 데이터를 app.state에 저장하여 다른 곳에서 사용 가능
        app.state.interview_questions = interview_data
        print("interview.json 파일 로드 성공!")
        # 로드된 데이터 샘플 출력 (카테고리 0의 첫번째 질문)
        print(f"  -> 샘플 질문: {app.state.interview_questions['questions'][0]['question']}")

    except FileNotFoundError:
        print(f"경고: interview.json 파일을 찾을 수 없습니다. 경로: {json_path}")
        app.state.interview_questions = None
    except Exception as e:
        print(f"interview.json 파일 로드 중 오류 발생: {e}")
        app.state.interview_questions = None

    yield
    
    # 서버가 종료될 때 실행될 코드 (필요시)
    print("FastAPI 서버가 종료됩니다.")

# FastAPI 앱을 생성할 때, lifespan을 지정해줍니다.
app = FastAPI(lifespan=lifespan)
# ----------------------------------------------------

# --- API 데이터 형식 정의 (이전과 동일) ---
class AnalysisRequest(BaseModel):
    question_text: str
    answer_text: str
    response_time: float
    audio_duration: float

class AnalysisResponse(BaseModel):
    final_score: float
    details: dict
    answer_text: str # 분석된 텍스트를 포함하도록 필드 추가

# --- API 엔드포인트 (수정됨) ---
@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_interview(request: AnalysisRequest):
    print(f"분석 서버: 요청 수신: {request.answer_text[:30]}...")

    # 기존 면접 분석 (40점 만점)
    scores = analyzer.run_full_analysis(
        question=request.question_text,
        answer_text=request.answer_text,
        response_time=request.response_time,
        audio_duration=request.audio_duration
    )
    final_score = sum(scores.values())
    print(f"분석 서버: 'interview' 분석 완료: 최종 점수 {final_score}/40")

    return AnalysisResponse(
        final_score=final_score,
        details=scores,
        answer_text=request.answer_text # 응답에 분석된 텍스트 추가
    )

# --- 추가된 API 엔드포인트 ---
@app.get("/questions")
async def get_interview_questions():
    """
    서버 시작 시 로드된 interview.json 파일의 내용을 반환합니다.
    """
    if app.state.interview_questions:
        return app.state.interview_questions
    else:
        return {"error": "Interview questions not loaded or file not found."}
