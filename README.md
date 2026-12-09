# WINN/CIN

CIN-T-R1-iso가 학습 격자보다 큰 문제에서도 국소 규칙을 반복해 정답에 도달하는지, 같은 정확도에 필요한 실행 시간과 메모리는 얼마인지 연구한다. 3차원 셀의 여섯 면은 이웃과 상태를 공유한다. 방향 있는 면 게이트가 이전 상태와 주변 유출·유입을 읽고, 셀 내용물은 이전 게이트를 통해 보존적으로 이동한다. 학습된 Phase 2 모델은 계수 6개이며, v0.3은 내용물 결합 κ_h를 0으로 고정한 5계수 변형을 제안한다.

**Phase 2 판정은 Revise다.** 기존 보고서에서 무작위 전달 성공률은 학습 R1-iso의 경우 4³에서 98.4%, 6³에서 95.0%, 8³에서 65.6%였다. 4³의 반복을 24회에서 48회로 늘리면 85.8%로 떨어졌다. 12³·144회에서는 학습 규칙 50.2%, 수작업 규칙 96.9%였다. 일부 시드별 원자료가 누락되어 있다. 보존형 NCA는 800회 학습과 제한된 학습률 탐색만 거쳤다. 효율과 일반화 우위는 열린 질문이다.

| 자료 | 위치 |
|---|---|
| 연구 원안·독립 검수·수학 명세·과거 보고서 | [연구 기록](research/) · [v0.3 명세](research/phase2/WINN_CIN_Research_Spec_v0.3.md) |
| 실험 코드·환경·결과·중단 기록·체크포인트 | [Phase 2 원자료](reference/phase2/) |
| 기록의 근거와 한계 | [연구 현황](docs/RESEARCH_STATUS.md) |
| 연구 순서와 종료 조건 | [로드맵](docs/ROADMAP.md) · [Rev.3](prompts/CODEX_3060_Phase3_Rev3.md) |
| 무결성과 복원 | [재현 절차](docs/REPRODUCIBILITY.md) · [원본 목록](SHA256SUMS.txt) |
| 이전 인계 내용과 결정 | [이력](history/) · [결정 기록](docs/DECISIONS.md) |

다음 검증 순서는 Deep Thinking의 미로·prefix sum 출력 비교, 반복을 늘릴 때의 성능 하락, 충분히 학습한 보존형 NCA 비교다. 15쌍 곱 간섭, WINN 확장, 계층형 큐브, 희소 연산 최적화는 보류한다.

이 연구 브랜치의 RTX 3060 실행 결과와 재현 명령은 [Phase 3 개발 보고서](docs/PHASE3_DEVELOPMENT_REPORT.md), [실험 규약](docs/EXPERIMENT_PROTOCOL.md), [Claude Code 인계서](docs/CLAUDE_CODE_HANDOFF.md)에 있다.
