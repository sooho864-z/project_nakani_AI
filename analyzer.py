# analyzer.py

from collections import Counter
import kss
from konlpy.tag import Okt
from sentence_transformers import SentenceTransformer, util
from custom_spell_checker import check_spelling

# --- 1. 모델 및 객체 초기화 ---
tokenizer = None
embedding_model = None
try:
    tokenizer = Okt()
    embedding_model = SentenceTransformer('jhgan/ko-sroberta-multitask')
    print("분석 모듈 준비 완료: 형태소 분석기 및 임베딩 모델 로드 성공")
except Exception as e:
    print(f"분석 모듈 초기화 실패: {e}")

def initialize_model():
    if embedding_model:
        print("AI 모델 예열을 시작합니다...")
        embedding_model.encode("모델 예열 중", convert_to_tensor=True)
        print("AI 모델 예열 완료!")
    else:
        print("⚠️ AI 모델이 로드되지 않아 예열을 건너뜁니다.")

# --- 2. 새로운 채점 기준에 따른 분석 함수 ---

def score_response_time(response_time_seconds):
    """반응 시간 점수 (4, 2, 0점)"""
    if response_time_seconds < 3:
        return 4
    elif 3 <= response_time_seconds <= 6:
        return 2
    else:
        return 0

def score_repetition(text):
    """반복어 점수 (4, 2, 0점)"""
    if not tokenizer: return 0
    content_morphs = [word for word, tag in tokenizer.pos(text) if tag in ['Noun', 'Verb', 'Adjective']]
    if not content_morphs: return 4
    
    word_counts = Counter(content_morphs)
    repetition_count = sum(count - 1 for count in word_counts.values() if count > 1)
    repetition_ratio = (repetition_count / len(content_morphs)) * 100 if len(content_morphs) > 0 else 0
    
    if repetition_ratio <= 10: # 반복 비율이 10% 이하
        return 4
    elif repetition_ratio <= 25: # 반복 비율이 25% 이하
        return 2
    else:
        return 0

def score_avg_sentence_length(text):
    """평균 문장 길이 점수 (4, 2, 0점)"""
    try:
        sentences = kss.split_sentences(text)
    except:
        sentences = text.split('.') # kss 오류 발생 시 단순 분리
        
    if not sentences: return 0
    
    total_words = 0
    for sentence in sentences:
        total_words += len(sentence.split())
        
    avg_len = total_words / len(sentences)
    
    if 8 <= avg_len <= 15:
        return 4
    elif 5 <= avg_len < 8 or 15 < avg_len <= 20:
        return 2
    else:
        return 0

def score_appropriateness_and_recall(question, answer_text):
    """화행 적절성(12점) 및 회상성(8점) 점수"""
    if not embedding_model or not question.strip() or not answer_text.strip():
        return 0, 0 # 적절성, 회상성 점수 동시 반환
        
    embedding1 = embedding_model.encode(question, convert_to_tensor=True)
    embedding2 = embedding_model.encode(answer_text, convert_to_tensor=True)
    
    cosine_score = util.pytorch_cos_sim(embedding1, embedding2).item()
    similarity = (cosine_score + 1) / 2 # 0~1 사이 값으로 정규화
    
    # 화행 적절성 점수 (12, 6, 0)
    if similarity >= 0.75:
        appropriateness_score = 12
    elif similarity >= 0.5:
        appropriateness_score = 6
    else:
        appropriateness_score = 0
        
    # 회상성 점수 (8, 4, 0)
    if similarity >= 0.75:
        recall_score = 8
    elif similarity >= 0.5:
        recall_score = 4
    else:
        recall_score = 0
        
    return appropriateness_score, recall_score

def score_grammar(text):
    """문법 완성도 점수 (8, 4, 0점)"""
    text = text.strip()
    if not text: return 8
    
    error_count = check_spelling(text)
    text_len = len(text)
    errors_per_100_chars = (error_count / text_len) * 100 if text_len > 0 else 0
    
    if errors_per_100_chars == 0:
        return 8
    elif errors_per_100_chars <= 10: # 100글자당 오류 10개 미만
        return 4
    else:
        return 0

# --- 3. 모든 분석을 통합하는 메인 함수 ---
def run_full_analysis(question, answer_text, response_time, audio_duration):
    # 답변이 너무 짧거나 오디오가 너무 짧으면 0점 처리
    if (not answer_text or 
        len(answer_text.strip()) < 5 or 
        audio_duration < 3.0):  # 3초 미만이면 0점
        return {
            "response_time": 0,
            "repetition": 0,
            "avg_sentence_length": 0,
            "appropriateness": 0,
            "recall": 0,
            "grammar": 0
        }
    
    appropriateness, recall = score_appropriateness_and_recall(question, answer_text)
    
    scores = {
        "response_time": score_response_time(response_time),
        "repetition": score_repetition(answer_text),
        "avg_sentence_length": score_avg_sentence_length(answer_text),
        "appropriateness": appropriateness,
        "recall": recall,
        "grammar": score_grammar(answer_text)
    }
    
    # 디버깅을 위한 로그 추가
    print(f"분석 결과: {scores}")
    print(f"총점: {sum(scores.values())}/40")
    
    return scores


