# 공개 이탈·유지 데이터 후보

공개 설명과 스키마만 조사했다. 아래는 각 서비스의 실제 데이터다. 새 데이터 파일을 내려받거나 분석을 실행하지 않았다. 규모는 출처가 명시한 원본 또는 표의 단위다.

| 후보 | 라이선스 | 규모 | 날짜별 로그 | 무작위 처치 | 방법 점검 용도 | 확인한 출처 |
| --- | --- | --- | --- | --- | --- | --- |
| Orange Belgium churn uplift | CC BY-NC-ND(OpenML 표기) | 11,896명 | 공개 설명은 익명화한 가입자 특징과 캠페인 후 이탈 여부를 제공한다. 일별 이벤트 로그는 확인되지 않았다. | 있음. 고위험 가입자 중 대조군을 무작위 배정했다. | 이탈 방지 캠페인의 효과 추정과 대상 선정. 기존 검증에 사용. | [OpenML 메타데이터](https://www.openml.org/api/v1/json/data/45580), [저자 논문 §2–4, 표 1](https://arxiv.org/html/2312.07206v1) |
| Hillstrom MineThatData | 저자 공개 페이지에 명시된 라이선스 없음 | 64,000명 | 없음. 최근 구매까지의 개월 수와 캠페인 후 2주 요약을 제공한다. | 있음. 상품군별 이메일과 미발송에 무작위 배정했다. | 방문·구매 반응에 대한 효과 추정. 기존 검증에 사용. | [저자 공개 설명](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) |
| KKBox 구독 이탈 대회 | 대회 규칙 페이지에서 데이터 사용 조건을 확인하지 못했다. | 주최 측 논문 표 2 기준 학습 970,961행, 이용 로그 18,396,363행 | 있음. 일별 청취와 날짜가 있는 구독 거래. | 공개 스키마에 배정 필드가 없다. | 이용 기간과 이탈 정의를 바꿔 시간 분할 평가. 사용 조건 확인 후 진행 가능. | [Kaggle 개요](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/overview), [대회 규칙](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules), [주최 측 논문 §2.1, 표 2](https://sdlinpaper.csie.ntu.edu.tw/publications/Conference/Music%20Recommendation%20and%20Churn%20Prediction..pdf#page=1), [참가자 저장소의 열 설명](https://github.com/mkhoin/WSDM_2018) |
| UCI Online Retail II | CC BY 4.0 | 1,067,371행 | 있음. 거래 일시와 고객 식별자가 있다. | 공개 스키마에 배정 필드가 없다. | 구매 간격에 따른 관찰 창·검열 처리 점검. 재구매를 유지의 대리 지표로 정의해야 한다. | [UCI 원본 메타데이터](https://archive.ics.uci.edu/dataset/502/online%2Bretail) |

공개 후보로는 관찰 창 산정과 효과 추정 절차를 점검할 수 있다. 포켓트윈의 복귀 기준과 지원 효과를 검증하려면 실제 서비스 로그와 지원·보류 기록이 필요하다.
