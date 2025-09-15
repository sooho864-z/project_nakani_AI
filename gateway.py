# gateway.py

import requests
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import time
import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import io
import os
import json
from datetime import datetime
from pydantic import BaseModel
from typing import List, Dict, Any
from contextlib import asynccontextmanager
import torchaudio

# --- Pydantic 모델 정의 ---
class ScoreDetail(BaseModel):
    response_time: float
    repetition: float
    avg_sentence_length: float
    appropriateness: float
    recall: float
    grammar: float

class InterviewResult(BaseModel):
    question: str
    answer: str
    scores: ScoreDetail

class InterviewSession(BaseModel):
    results: List[InterviewResult]

# --- Whisper STT 모델 초기화 ---
STT_MODEL_ID = "openai/whisper-small"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Whisper 모델을 로드합니다. 장치: {device}")
try:
    stt_processor = WhisperProcessor.from_pretrained(STT_MODEL_ID)
    stt_model = WhisperForConditionalGeneration.from_pretrained(STT_MODEL_ID).to(device)
    print("Whisper 모델 로드 완료.")
except Exception as e:
    print(f"Whisper 모델 로드 실패: {e}")
    stt_model = None
    stt_processor = None

# --- DB 설정 ---
DB_FILE = "interview_results.json"

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 시작 시 DB 파일 확인 및 생성
    if not os.path.exists(DB_FILE):
        with open(DB_FILE, 'w', encoding='utf-8') as f:
            json.dump({"interviews": []}, f, ensure_ascii=False, indent=2)
    print("데이터베이스 파일 확인 완료.")
    yield
    # 서버 종료 시 로직 (필요 시)

app = FastAPI(lifespan=lifespan)

# CORS 미들웨어 추가
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174"],  # 클라이언트 주소들
    allow_credentials=True,
    allow_methods=["*"],  # 모든 HTTP 메소드 허용
    allow_headers=["*"],  # 모든 HTTP 헤더 허용
)

ANALYSIS_SERVER_URL = "http://127.0.0.1:8000/analyze"

async def run_stt(audio_file: UploadFile):
    if not stt_model or not stt_processor:
        raise RuntimeError("STT 모델이 초기화되지 않았습니다.")
    
    # 파일 확장자 체크 - 더 많은 형식 지원
    allowed_extensions = ['.wav', '.mp3', '.m4a', '.webm', '.ogg']
    file_extension = os.path.splitext(audio_file.filename.lower())[1]
    if file_extension not in allowed_extensions:
        raise ValueError(f"지원하지 않는 오디오 포맷입니다. 지원 형식: {', '.join(allowed_extensions)}")
    
    audio_bytes = await audio_file.read()
    
    # 임시 파일로 저장하여 처리
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
        temp_file.write(audio_bytes)
        temp_file_path = temp_file.name
    
    try:
        # torchaudio로 직접 로드 시도
        waveform, sampling_rate = torchaudio.load(temp_file_path)
    except Exception as e:
        # torchaudio 로드 실패 시 librosa 사용
        try:
            waveform, sampling_rate = librosa.load(temp_file_path, sr=None, mono=True)
            waveform = torch.tensor(waveform).unsqueeze(0)  # (1, samples) 형태로 변환
        except Exception as librosa_error:
            # 임시 파일 정리
            os.unlink(temp_file_path)
            raise RuntimeError(f"오디오 파일을 읽는 중 오류 발생: {e}. librosa 시도도 실패: {librosa_error}")
    
    # 임시 파일 정리
    os.unlink(temp_file_path)
    
    if sampling_rate != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sampling_rate, new_freq=16000)
        waveform = resampler(waveform)
        sampling_rate = 16000
    
    waveform = waveform.squeeze().numpy()
    input_features = stt_processor(waveform, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    forced_decoder_ids = stt_processor.get_decoder_prompt_ids(language="ko", task="transcribe")
    predicted_ids = stt_model.generate(input_features, forced_decoder_ids=forced_decoder_ids)
    transcription = stt_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return transcription

@app.post("/process-audio")
async def process_audio_pipeline(audio_file: UploadFile = File(...), question_text: str = Form(...), response_time: float = Form(...), audio_duration: float = Form(...)):
    start_time = time.time()
    print(f"게이트웨이: 음성 분석 요청 수신 (질문: {question_text})")
    try:
        transcribed_text = await run_stt(audio_file)
        if not transcribed_text: raise ValueError("STT 결과가 비어있습니다.")
        
        analysis_payload = {
            "question_text": question_text,
            "answer_text": transcribed_text,
            "response_time": response_time,
            "audio_duration": audio_duration
        }
        analysis_response = requests.post(ANALYSIS_SERVER_URL, json=analysis_payload, timeout=120)
        analysis_response.raise_for_status()
        final_result = analysis_response.json()
        print(f"게이트웨이: 음성 분석 완료 (소요 시간: {time.time() - start_time:.2f}초)")
        return final_result
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": f"파이프라인 처리 중 오류 발생: {e}"})

@app.get("/interviews")
async def get_interview_history():
    """
    저장된 모든 면접 기록을 반환합니다.
    """
    try:
        with open(DB_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        return {"interviews": []}
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": f"데이터를 읽는 중 오류 발생: {e}"})

@app.post("/interviews")
async def save_interview_session(session_data: InterviewSession):
    """
    전체 면접 세션 결과를 받아서 저장합니다.
    """
    try:
        with open(DB_FILE, 'r', encoding='utf-8') as f:
            db_data = json.load(f)

        # 각 질문의 점수 합계를 계산하고 질문 수로 나누어 평균 점수 계산
        total_scores = [sum(result.scores.dict().values()) for result in session_data.results]
        total_score = sum(total_scores) // len(total_scores) if total_scores else 0
        
        new_interview = {
            "id": int(datetime.now().timestamp()),
            "date": datetime.now().strftime("%Y-%m-%d"),
            "total_score": total_score,
            "summary": session_data.results[0].answer if session_data.results else "요약 없음",
            "results": [result.dict() for result in session_data.results]
        }

        db_data["interviews"].insert(0, new_interview)
        with open(DB_FILE, 'w', encoding='utf-8') as f:
            json.dump(db_data, f, ensure_ascii=False, indent=2)

        return {"message": "면접 결과가 성공적으로 저장되었습니다.", "id": new_interview["id"]}
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": f"데이터를 저장하는 중 오류 발생: {e}"})

if __name__ == "__main__":
    import uvicorn
    print("게이트웨이 서버를 시작합니다...")
    print("서버 주소: http://127.0.0.1:8081")
    uvicorn.run(app, host="127.0.0.1", port=8081)