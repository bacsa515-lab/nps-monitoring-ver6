import streamlit as st
import requests
import pandas as pd
import math
import json
from datetime import datetime
import plotly.express as px
import google.generativeai as genai # 제미나이 라이브러리 추가

# --- Streamlit 페이지 기본 설정 ---
st.set_page_config(page_title="국민연금X지식인사이드 영상 모니터링", layout="wide")

# ==========================================
# 🚨 API 키 세팅 (코드 내부에 숨김)
# ==========================================
YOUTUBE_API_KEY = "AIzaSyATRxtdb3zvf5MePNh6yfwS5Xb-ZGqeIG8" 
GEMINI_API_KEY = "AIzaSyBnZLccNNaqaN2T8KppVs4R-gxtL5p1c14" # 발급받은 Gemini API 키 입력

# 제미나이 API 환경 설정
genai.configure(api_key=GEMINI_API_KEY)

# --- 기능 함수 ---
def get_video_id(url):
    import re
    pattern = r"(?:https?:\/\/)?(?:www\.|m\.)?(?:youtube\.com\/(?:[^\/\n\s]+\/\S+\/|(?:v|e(?:mbed)?|shorts|live)\/|.*[?&]v=)|youtu\.be\/)([a-zA-Z0-9_-]{11})"
    match = re.search(pattern, url)
    return match.group(1) if match else None

def generate_trend_curve(published_at, total_views):
    start_date = datetime.strptime(published_at[:10], "%Y-%m-%d")
    end_date = datetime.now()
    duration_days = (end_date - start_date).days
    
    labels, data = [], []
    for i in range(6):
        point_date = start_date + pd.Timedelta(days=int(duration_days * (i / 5)))
        labels.append(point_date.strftime("%y.%m.%d"))
        
        view_point = 0 if i == 0 else int(total_views * math.log10((i * 1.8) + 1))
        if i == 5 or view_point > total_views:
            view_point = total_views
        data.append(view_point)
    return labels, data

def analyze_comments_with_gemini(comments_list):
    """제미나이 API를 활용한 대량 댓글 문맥 분석 (Batch 처리)"""
    # 제미나이 모델 로드 (가장 빠르고 저렴한 flash 모델 사용)
    model = genai.GenerativeModel('gemini-1.5-flash')
    
    analyzed_data = []
    chunk_size = 50 # 한 번에 제미나이에게 보낼 댓글 수 (안정성을 위해 50개씩 묶어서 처리)
    
    for i in range(0, len(comments_list), chunk_size):
        chunk = comments_list[i:i + chunk_size]
        
        # 제미나이에게 내릴 프롬프트(명령) 작성
        prompt = f"""
        당신은 국민연금공단(NPS)의 홍보 및 위기관리 최고 전문가입니다. 
        아래 제공된 유튜브 댓글 목록을 분석하여 각 댓글마다 [감성, 분류, 핵심키워드]를 JSON 배열 형태로 반환해주세요.
        
        [분석 기준]
        1. 감성: '긍정', '부정', '중립' 중 택 1 (비꼬는 표현, 억지 칭찬은 '부정'으로 처리)
        2. 분류: 'CEO', '기초연금', '퇴직연금', '기금운용', '연금제도', '조직운영', '기타' 중 택 1
        3. 핵심키워드: 댓글의 핵심을 관통하는 명사형 단어 1개 (최대 7글자, 예: 세금낭비, 수익률, 고갈우려 등)
        
        [출력 형식 제한]
        반드시 마크다운 없이 아래와 같은 순수 JSON 배열만 출력하세요:
        [
            {{"번호": 1, "감성": "부정", "분류": "연금제도", "주요 키워드": "강제가입"}},
            {{"번호": 2, "감성": "긍정", "분류": "기금운용", "주요 키워드": "수익률"}}
        ]
        
        [댓글 목록]
        """
        for idx, text in enumerate(chunk):
            # 따옴표나 특수문자로 인한 JSON 파싱 에러 방지
            safe_text = text.replace('\n', ' ').replace('"', "'")
            prompt += f"{i + idx + 1}. {safe_text}\n"
            
        try:
            # 제미나이에게 분석 요청
            response = model.generate_content(prompt)
            # 응답 텍스트에서 JSON 부분만 추출
            result_text = response.text.strip()
            if result_text.startswith("```json"):
                result_text = result_text[7:-3]
            elif result_text.startswith("```"):
                result_text = result_text[3:-3]
                
            # JSON 파싱하여 리스트에 추가
            chunk_result = json.loads(result_text.strip())
            
            # 원본 댓글 내용 매핑
            for j, res in enumerate(chunk_result):
                res["댓글 내용"] = chunk[j]
                analyzed_data.append(res)
                
        except Exception as e:
            # API 에러나 JSON 파싱 에러 발생 시 기본값으로 처리 후 계속 진행
            for j, text in enumerate(chunk):
                analyzed_data.append({
                    "번호": i + j + 1, "감성": "분석오류", "분류": "기타", "주요 키워드": "오류", "댓글 내용": text
                })
                
    return analyzed_data

@st.cache_data(show_spinner=False)
def fetch_and_analyze(video_id, yt_api_key):
    # 1. 비디오 통계 수집
    stats_url = f"https://www.googleapis.com/youtube/v3/videos?part=statistics,snippet&id={video_id}&key={yt_api_key}"
    res = requests.get(stats_url).json()
    
    if "items" not in res or len(res["items"]) == 0:
        return None, "영상 정보를 불러올 수 없거나 유튜브 API 키가 유효하지 않습니다."
    
    stats = res["items"][0]["statistics"]
    snippet = res["items"][0]["snippet"]
    
    view_count = int(stats.get("viewCount", 0))
    like_count = int(stats.get("likeCount", 0))
    pub_date = snippet["publishedAt"]
    
    trend_labels, trend_data = generate_trend_curve(pub_date, view_count)
    
    # 2. 댓글 수집 (제한 없이 모두 수집)
    comments = []
    next_token = ""
    
    while True: 
        cmt_url = f"https://www.googleapis.com/youtube/v3/commentThreads?part=snippet&videoId={video_id}&maxResults=100&key={yt_api_key}"
        if next_token:
            cmt_url += f"&pageToken={next_token}"
            
        cmt_res = requests.get(cmt_url)
        if cmt_res.status_code != 200:
            break
            
        cmt_data = cmt_res.json()
        for item in cmt_data.get("items", []):
            comments.append(item["snippet"]["topLevelComment"]["snippet"]["textOriginal"])
            
        next_token = cmt_data.get("nextPageToken", "")
        if not next_token:
            break
            
    # 3. 제미나이 API를 활용한 분석 실행
    if comments:
        analyzed_data = analyze_comments_with_gemini(comments)
        df = pd.DataFrame(analyzed_data)
    else:
        df = pd.DataFrame()
    
    return {
        "view_count": view_count,
        "like_count": like_count,
        "comment_count": len(comments),
        "pub_date": pub_date[:10],
        "trend_labels": trend_labels,
        "trend_data": trend_data,
        "df": df
    }, None

# --- UI 구성 ---
st.title("📊 국민연금X지식인사이드 영상 모니터링 (AI 분석)")
st.markdown("유튜브 API로 댓글을 수집하고, **제미나이(Gemini) 인공지능**이 문맥을 이해하여 정밀한 감성 분석을 진행합니다.")

# ==========================================
# 🚨 분석할 URL 변경 시 아래 변수값을 수정하세요 🚨
# ==========================================
video_url = "https://youtu.be/MZSKvau458U?si=liPsgRMQAy43hLDw"

if video_url:
    video_id = get_video_id(video_url)
    if not video_id:
        st.error("유효하지 않은 유튜브 URL입니다.")
    else:
        with st.spinner("유튜브 댓글 수집 및 제미나이 AI 분석 중입니다. 데이터 양에 따라 1~2분 소요될 수 있습니다..."):
            result, error = fetch_and_analyze(video_id, YOUTUBE_API_KEY)
            
        if error:
            st.error(error)
        else:
            st.success("AI 기반 분석이 완료되었습니다!")
            
            # 메트릭 및 차트 렌더링 영역 (기존과 동일)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("총 조회수", f"{result['view_count']:,}회")
            m2.metric("좋아요 수", f"{result['like_count']:,}개")
            m3.metric("수집된 전체 댓글 수", f"{result['comment_count']:,}개")
            m4.metric("영상 게시일", result['pub_date'])
            
            st.markdown("---")
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.subheader("📈 누적 조회수 추이")
                fig_trend = px.line(x=result['trend_labels'], y=result['trend_data'], markers=True)
                fig_trend.update_traces(line_color='#004792', fill='tozeroy')
                fig_trend.update_layout(xaxis_title="", yaxis_title="조회수", margin=dict(l=0, r=0, t=30, b=0))
                st.plotly_chart(fig_trend, use_container_width=True)
                
            df = result['df']
            
            with c2:
                st.subheader("😊 AI 감성 분포")
                if not df.empty:
                    sent_counts = df['감성'].value_counts().reset_index()
                    fig_pie = px.pie(sent_counts, names='감성', values='count', 
                                     color='감성', color_discrete_map={'긍정':'#4caf50', '부정':'#f44336', '중립':'#9e9e9e', '분석오류':'#000000'}, hole=0.4)
                    fig_pie.update_traces(textinfo='percent+label', textfont_size=14, textfont_color='white')
                    fig_pie.update_layout(margin=dict(l=0, r=0, t=30, b=0), showlegend=False)
                    st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.info("댓글 데이터가 없습니다.")

            with c3:
                st.subheader("📊 주제별 AI 감성 현황")
                if not df.empty:
                    cat_sent = df.groupby(['분류', '감성']).size().reset_index(name='count')
                    cat_total = cat_sent.groupby('분류')['count'].transform('sum')
                    cat_sent['percent'] = (cat_sent['count'] / cat_total * 100).round(1)
                    
                    fig_bar = px.bar(cat_sent, y='분류', x='percent', color='감성', orientation='h',
                                     color_discrete_map={'긍정':'#4caf50', '부정':'#f44336', '중립':'#9e9e9e', '분석오류':'#000000'}, text='percent')
                    fig_bar.update_traces(texttemplate='%{text}%', textposition='inside', textfont_color='white')
                    fig_bar.update_layout(barmode='stack', yaxis_title="", xaxis_title="비율(%)", margin=dict(l=0, r=0, t=30, b=0), showlegend=False)
                    st.plotly_chart(fig_bar, use_container_width=True)
                else:
                    st.info("댓글 데이터가 없습니다.")
                    
            st.markdown("---")
            
            st.subheader("📝 AI 전체 댓글 분석 데이터")
            
            if not df.empty:
                def color_sentiment(val):
                    color = '#e3f2fd' if val == '긍정' else '#ffebee' if val == '부정' else '#f5f5f5'
                    text_color = '#1976d2' if val == '긍정' else '#d32f2f' if val == '부정' else '#616161'
                    return f'background-color: {color}; color: {text_color}; font-weight: bold;'
                
                # '번호' 컬럼이 문자열/숫자 혼재될 수 있으므로 정수화
                df['번호'] = pd.to_numeric(df['번호'], errors='coerce').fillna(0).astype(int)
                
                styled_df = df.style.map(color_sentiment, subset=['감성']).hide(axis="index")
                html_table = styled_df.to_html(table_attributes='class="custom-table"')
                
                custom_css = f"""
                <style>
                .table-container {{ max-height: 600px; overflow-y: auto; border: 1px solid #e0e0e0; border-radius: 8px; padding: 10px; background-color: white; }}
                .custom-table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
                .custom-table th {{ background-color: #f8f9fa; font-weight: bold; text-align: center !important; padding: 10px; position: sticky; top: 0; z-index: 1; border-bottom: 2px solid #ddd; }}
                .custom-table td {{ padding: 10px; border-bottom: 1px solid #eee; vertical-align: middle; }}
                .custom-table th:nth-child(1), .custom-table td:nth-child(1) {{ width: 7%; text-align: center; }}
                .custom-table th:nth-child(2), .custom-table td:nth-child(2) {{ width: 8%; text-align: center; }}
                .custom-table th:nth-child(3), .custom-table td:nth-child(3) {{ width: 12%; text-align: center; }}
                .custom-table th:nth-child(4), .custom-table td:nth-child(4) {{ width: 15%; text-align: center; }}
                .custom-table th:nth-child(5), .custom-table td:nth-child(5) {{ width: 58%; white-space: pre-wrap !important; word-break: break-word; line-height: 1.5; }}
                </style>
                <div class="table-container">{html_table}</div>
                """
                st.markdown(custom_css, unsafe_allow_html=True)
                st.write("")
                
                excel_data = df.to_csv(index=False).encode('utf-8-sig')
                st.download_button(
                    label="📥 AI 분석 결과 엑셀(CSV) 파일로 다운로드",
                    data=excel_data,
                    file_name=f"국민연금_제미나이_분석_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                )