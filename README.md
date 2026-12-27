# neuro-evidence-agent

뇌과학 논문을 찾아 근거 문장과 함께 답하는 에이전트입니다. 같은 모델과 같은 질문으로 단일 에이전트와 멀티에이전트를 비교하고, 가장 잦은 실패를 고친 전후를 측정합니다.

> **상태: 개발 중.** 방식 A, B, C를 개발용 질문 10개로 돌려 보며 고치는 단계입니다. 시험용 질문으로 비교한 결과는 아직 없습니다.

## 비교할 방식

| 방식 | 내용 | 상태 |
| --- | --- | --- |
| A | 논문 없이 모델만 답하기 | 구현 |
| B | 논문 검색을 쓰는 에이전트 하나 | 구현 |
| C | 계획, 검색, 검증, 비판, 보고로 나눈 멀티에이전트(LangGraph) | 구현 |
| C+ | C에서 검색 담당에게 원래 질문도 넘긴 것 | 구현 |

C+에서 고친 실패는 개발용 질문에서 골랐습니다. C의 검색 70번 중 24번은 질문의 핵심어 없이 나갔고(B는 21번 중 0번), `nea searches`로 다시 셀 수 있습니다.

## 실행

```bash
pip install -e ".[dev]"
cp .env.example .env     # Windows: copy .env.example .env, 그다음 키 입력
nea build                # papers.csv의 논문을 받아 papers.db 생성
nea search "plasma p-tau217 amyloid PET"
nea run A --limit 1      # 개발용 질문 하나 실행
nea cost
nea pairs practice --per-agent 10 --seed 20261227   # 사람이 채점할 쌍 뽑기
nea judge practice       # 사람 채점을 저장한 뒤 Claude CLI로 채점(로그인된 claude 필요)
nea agree practice       # 사람과 AI 채점의 일치도
nea evaluate             # 시험용 답과 주장 전체를 AI로 채점하고 방식별로 비교
pytest
```

`nea select`는 논문 목록 `data/corpus/papers.csv`를 처음 한 번 만들 때만 씁니다. 목록이 있으면 덮어쓰지 않습니다.

## 지키는 규칙

- **논문은 고정합니다.** 원문의 SHA-256을 기록하고, 다르면 DB를 만들지 않습니다.
- **근거 문장은 코드가 확인합니다.** 모델이 준 문장이 그 논문에 없으면 인용 오류입니다. 따옴표, 붙임표, 공백, 대소문자 차이만 허용합니다. 본문의 인용 번호와 표, 그림은 저장할 때 뺍니다.
- **비용 한도를 넘길 수 있는 호출은 보내지 않습니다.** 한도와 단가는 `configs/default.toml`에 있습니다.
- **모든 실행을 남깁니다.** `runs/`에 모델 이름, 프롬프트, 원본 출력, 토큰, 시간을 저장합니다.
- **채점 기준은 [v1.0](docs/labeling_guideline.md)으로 고정했습니다.**
- **사람 채점은 방식을 가리고 합니다.** 채점 화면(`labeling/index.html`)에 넣는 `screen.json`에는 실행 번호가 없습니다. 채점자는 Claude가 옮긴 한국어 번역(주장, 인용 문장, 문단)을 읽고 판정합니다. 영어 원문은 펼쳐 볼 수 있습니다. AI 채점은 영어 원문을 읽으므로, 두 채점의 차이에는 번역의 영향이 섞일 수 있습니다.
- **시험용 질문 30개는 구현하지 않은 AI가 만들고 검사했습니다.** 근거 논문과 문장이 자료에 있는지 확인했지만, 사람이 하나씩 검토하지는 않았습니다.
- 시험용 질문은 모든 방식을 고정한 뒤에만 엽니다. [고정 기록](docs/freeze.md)

## 데이터

논문은 [PMC Article Datasets](https://registry.opendata.aws/ncbi-pmc)에서 받으며 CC0와 CC BY만 씁니다. 원문과 DB는 저장소에 올리지 않습니다. 이 프로젝트는 NLM이나 NIH의 보증을 받지 않았고, 최신 데이터를 반영하지 않을 수 있습니다. 의료 조언이 아닙니다.
