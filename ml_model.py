import re
import logging
from typing import Dict, Tuple
from datetime import datetime

# 로깅 설정
logger = logging.getLogger("ml_model")
logging.basicConfig(level=logging.INFO)

# HuggingFace pipeline 및 torch 로드 시도
HF_AVAILABLE = False
classifier = None

try:
    from transformers import pipeline
    # 다국어 감정 분석 모델 로드 (1~5 Stars 분류)
    # CPU 환경에서 가볍게 동작하도록 설정
    classifier = pipeline(
        "sentiment-analysis", 
        model="nlptown/bert-base-multilingual-uncased-sentiment",
        device=-1 # CPU 강제 사용
    )
    HF_AVAILABLE = True
    logger.info("HuggingFace 모델이 성공적으로 로드되었습니다.")
except Exception as e:
    logger.warning(f"HuggingFace 로드 실패 (로컬 폴백 모드로 작동합니다): {e}")

# 카테고리 정의 및 핵심 키워드
CATEGORIES = {
    "시설": ["화장실", "교실", "에어컨", "난방", "온수", "히터", "복도", "운동장", "체육관", "급식실", "매점", "책상", "의자", "사물함", "전등", "문", "창문", "고장", "파손", "수리", "식판", "시설", "식당"],
    "급식": ["급식", "반찬", "맛", "맛없", "메뉴", "배식", "식사", "고기", "김치", "국", "밥", "영양사", "숟가락", "젓가락"],
    "학업/수업": ["수업", "시험", "성적", "평가", "공부", "교과서", "선생님", "질문", "학업", "동아리", "수행평가", "중간고사", "기말고사", "과제", "프린트", "야자", "자습"],
    "교칙/생활": ["교복", "두발", "벌점", "상점", "규칙", "지각", "교칙", "핸드폰", "휴대폰", "스마트폰", "체육복", "등교", "하교", "외출", "자치회", "축제", "매점"]
}

# 비속어 및 감정적 표현 필터링/치환 사전
FILTER_WORDS = {
    "존나": "매우",
    "개": "매우",
    "존맛탱": "매우 맛있는",
    "존맛": "매우 맛있는",
    "맛없어": "맛이 다소 부족하여",
    "노어이": "당황스러우며",
    "어이없": "이해하기 어려우며",
    "짜증": "불편함이 있으며",
    "화남": "우려가 되며",
    "빡침": "불편함이 크며",
    "미친": "심각한",
    "쓰레기": "개선이 필요한 상태",
    "최악": "다소 미흡한 상태",
    "비싸": "가격이 다소 높게 책정되어",
    "왜이래": "원활하지 않아",
    "안나와": "정상적으로 작동하지 않아"
}

def clean_text(text: str) -> str:
    """감정적인 은어나 비속어를 부드러운 단어로 치환하고 문체 정제"""
    cleaned = text
    for slang, polite in FILTER_WORDS.items():
        cleaned = re.sub(slang, polite, cleaned)
        
    # 문체 정제 (반말, 통신체 -> 정중한 표현)
    cleaned = re.sub(r'해주셈|해줘|해라|해주세요', '해주시길 부탁드립니다', cleaned)
    cleaned = re.sub(r'요\.|요$', '습니다.', cleaned)
    cleaned = re.sub(r'(?<!니)다\.|(?<!니)다$', '습니다.', cleaned)
    cleaned = re.sub(r'네\.|네$', '습니다.', cleaned)
    cleaned = re.sub(r'어\.|어$', '습니다.', cleaned)
    
    # 잦은 띄어쓰기 및 구두점 정리
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def extract_keywords(text: str) -> list:
    """텍스트에서 명사형 키워드들을 추출 (간이 명사 추출기)"""
    # 한글 문자열만 남김
    hangul_text = re.sub(r'[^가-힣\s]', '', text)
    # 공백 기준으로 토큰화 후 2글자 이상 단어 추출
    words = [w for w in hangul_text.split() if len(w) >= 2]
    # 불용어 처리 (건의, 제안, 진짜 등 제외)
    stopwords = {"진짜", "너무", "정말", "진짜로", "왜", "어떻게", "하고", "해서", "합니다"}
    keywords = [w for w in words if w not in stopwords]
    return list(dict.fromkeys(keywords)) # 중복 제거

def classify_category(text: str) -> str:
    """키워드 매칭을 통해 건의문의 카테고리를 분류"""
    scores = {cat: 0 for cat in CATEGORIES}
    
    for cat, keywords in CATEGORIES.items():
        for keyword in keywords:
            if keyword in text:
                scores[cat] += 2  # 정확한 키워드 매칭은 높은 가점
                
    # 가장 점수가 높은 카테고리 반환 (동점 시 시설 우선, 기본값은 기타)
    best_cat = max(scores, key=scores.get)
    if scores[best_cat] == 0:
        return "기타"
    return best_cat

def analyze_tone_offline(text: str) -> Tuple[str, float]:
    """오프라인 톤 분석기 (감정 키워드를 통해 스코어 계산)"""
    negative_words = ["불편", "고장", "맛없", "비싸", "춥", "덥", "짜증", "화", "부서", "어둡", "먼지", "소음", "냄새", "느려"]
    positive_words = ["감사", "부탁", "바랍", "원합", "좋겠", "도움", "건의", "희망", "감사합", "고맙"]
    
    neg_count = sum(1 for w in negative_words if w in text)
    pos_count = sum(1 for w in positive_words if w in text)
    
    score = 3.0  # 기본 중립
    if neg_count > pos_count:
        score = 1.5
    elif pos_count > neg_count:
        score = 4.5
        
    if score <= 2:
        return "강한 불만 / 개선 요망", score
    elif score >= 4:
        return "정중함 / 건전한 건의", score
    else:
        return "중립적 / 일반 요청", score

def analyze_tone(text: str) -> Tuple[str, float]:
    """HuggingFace 모델 또는 폴백을 활용하여 텍스트의 톤을 분석"""
    if HF_AVAILABLE and classifier:
        try:
            result = classifier(text)[0]
            # nlptown 모델 결과 형식: [{'label': '1 star', 'score': 0.85}]
            label = result['label']
            stars = int(label.split()[0]) # 1 ~ 5
            
            if stars <= 2:
                return f"강한 불만 / 개선 요망 (HF {stars}★)", float(stars)
            elif stars == 3:
                return f"중립적 / 일반 요청 (HF {stars}★)", float(stars)
            else:
                return f"정중함 / 건전한 건의 (HF {stars}★)", float(stars)
        except Exception as e:
            logger.error(f"HF Inference 오류로 인한 폴백 작동: {e}")
            return analyze_tone_offline(text)
    else:
        return analyze_tone_offline(text)

def generate_proposal(original_text: str, category: str, tone_label: str) -> Tuple[str, str]:
    """원본 건의 내용과 분석 결과를 바탕으로 논리적인 제목과 내용 생성"""
    keywords = extract_keywords(original_text)
    topic = keywords[0] if keywords else "교내 생활 환경"
    
    # 1. 제목 생성
    if category == "시설":
        title = f"교내 {topic} 시설 점검 및 조속한 개선 건의"
    elif category == "급식":
        title = f"학교 급식 {topic} 관련 메뉴 개선 및 품질 향상 요청"
    elif category == "학업/수업":
        title = f"학생 학업 능률 향상을 위한 {topic} 개선 제안"
    elif category == "교칙/생활":
        title = f"학생 자치 및 권리 보장을 위한 {topic} 규정 완화 건의"
    else:
        title = f"학교 생활 환경 개선을 위한 건의 ({topic} 관련)"

    # 2. 내용 생성 (서론 - 본론 - 결론의 논리 구조화)
    polite_text = clean_text(original_text)
    
    introduction = (
        "안녕하세요. 우리 학교의 발전을 위해 애써주시는 교장 선생님과 모든 선생님들께 깊이 감사드립니다.\n"
        f"다름이 아니라 교내 **{category}** 부분과 관련하여 학생들이 일상 속에서 겪고 있는 애로사항을 전달드리고자 건의글을 작성하게 되었습니다."
    )
    
    body = (
        f"[현황 및 문제점]\n"
        f"최근 학우들 사이에서 다음과 같은 불편함이 지속적으로 제기되고 있습니다:\n"
        f"\"{polite_text}\"\n\n"
        f"이러한 상황은 학생들의 원활한 학교 생활 및 학업 집중도에 지장을 초래할 수 있는 사안으로 판단됩니다.\n\n"
        f"[개선 건의 사항]\n"
        f"상기 명시된 문제를 해결하고 보다 나은 학교 환경을 구축하기 위해 다음 사항들을 검토해 주시기를 정중히 건의드립니다.\n"
        f"1. 불편함이 제기된 {topic}에 대한 조속한 현장 점검 및 실태 조사를 요청드립니다.\n"
        f"2. 학생들의 목소리를 반영하여 단기적 보수와 더불어 지속 가능한 개선 방안을 수립해 주시길 부탁드립니다."
    )
    
    conclusion = (
        "[기대 효과]\n"
        f"위 건의 사항들이 수용된다면 학생들이 보다 위생적이고 쾌적한 환경에서 학업에 전념할 수 있을 것이며, "
        "학교에 대한 학생들의 신뢰도 한층 높아질 것으로 기대합니다.\n\n"
        "늘 학생들의 건강하고 행복한 학교 생활을 위해 헌신해 주셔서 다시 한번 감사드립니다.\n"
        f"작성일자: {datetime.now().strftime('%Y년 %m월 %d일')}"
    )
    
    content = f"{introduction}\n\n{body}\n\n{conclusion}"
    
    return title, content

def process_complaint(text: str) -> Dict[str, str]:
    """민원 텍스트를 입력받아 종합 분석 및 건의문 생성을 수행하는 메인 함수"""
    category = classify_category(text)
    tone_label, tone_score = analyze_tone(text)
    generated_title, generated_content = generate_proposal(text, category, tone_label)
    
    return {
        "category": category,
        "tone_label": tone_label,
        "tone_score": str(tone_score),
        "generated_title": generated_title,
        "generated_content": generated_content,
        "is_hf_used": str(HF_AVAILABLE)
    }
