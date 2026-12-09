# Phase 3 Rev.2 — RTX 3060 착수

**현재 유효한 연구 지시서는 `prompts/CODEX_3060_Phase3_Rev2.md` 하나다.** 기존 개발 지시서와 로드맵은 역사/공통 구현 참고용이며 충돌 시 Rev.2 우선. 기존 v0.3 수학 명세와 Phase 2 데이터는 원본 그대로 유지한다.

1. 새 전용 폴더에 풀고 SHA256SUMS.txt를 확인한다.
2. Codex에 Rev.2 지시서와 패키지 루트를 전달한다.
3. D0 → Deep Thinking 기준선/과제 규약 → overthinking pilot → 보존형 NCA 설정 순으로 작업하고 독립 검수 인계 후 STOP.
4. Claude Code는 별도 worktree에서 Rev.2를 기준으로 검수한다. 이전 검수 지시서의 공통 테스트만 참고한다.

계층형, 곱 간섭 확장, WINN, 희소 최적화는 보류. 실제 서버 실행 결과는 이 패키지에 포함되지 않는다.
