> **2026-12-09 Rev.2 정정:** 시작은 `START_HERE.md`와 `prompts/CODEX_3060_Phase3_Rev2.md`를 따른다. 아래 기존 시작 절차는 역사적 기록으로 보존되며 우선하지 않는다.

# WINN/CIN Phase 3 — 연구 자료 및 개발 인계 패키지

2026-12-08 | 원본 연구 기록 + 신규 개발 지시서

## 시작 방법

1. 이 ZIP을 RTX 3060 연구 서버의 새로운 전용 폴더에 압축 해제한다. 기존 프로젝트를 덮어쓰지 않는다.
2. `prompts/WINN_CIN_Phase3_Roadmap.md`로 범위를 확인한다.
3. Codex에게 `prompts/CODEX_Phase3_Development.md`를 전달하고, 압축 해제한 패키지 루트를 읽도록 한다. 첫 작업은 D0~D2 및 D3~D4 pilot/설정이다.
4. Codex 후보 커밋과 보고서가 준비된 뒤 Claude Code를 별도 worktree에서 실행하고 `prompts/CLAUDE_CODE_Phase3_Review.md`를 전달한다.
5. 검수 결과에 따라 수정하고 본실험을 진행한다. 실제 개발/학습을 이 패키지 생성 단계에서 수행한 것은 아니다.

## 자료 구조

- `research/phase0/` — v0.1 원안 및 Claude 독립 검수.
- `research/phase1/` — v0.2 명세, 후속 연구 보고서, 원래 재현 코드/JSON/표.
- `research/phase2/` — v0.3 명세, Phase 2 보고서 및 요약표.
- `originals/` — 사용자 제공 Phase 2 ZIP 원본 그대로.
- `reference/phase2/` — 원본 ZIP 64개 파일을 실행 편의를 위해 추출한 사본(코드, JSON, NPZ, 환경 기록; 실패 파일 포함).
- `prompts/` — 새로 작성한 Codex/Claude Code 지시서와 로드맵.
- `SHA256SUMS.txt` — 자신을 제외한 모든 파일의 SHA-256 목록(UTF-8).

중복 자료는 Phase 1 원본과 Phase 2 전달본의 보존을 위해 의도적으로 포함했다. `cin_lab.py`, `results_all.json`, `p2_summary.md`의 중복 사본은 바이트 단위로 일치함을 확인했다. 프로젝트와 무관한 BIO 자료는 제외했다.

Linux에서 압축 해제 후 패키지 루트에서 `sha256sum -c SHA256SUMS.txt`로 확인할 수 있다. Windows에서는 PowerShell Get-FileHash 또는 Python으로 해시를 확인한다. 연구 원본은 읽기 전용으로 취급하고 원본 코드 실행 결과는 별도 디렉터리에 저장한다. `environment.lock.json`은 당시 Linux 환경 기록이며 다른 OS/CUDA에서 설치 성공을 보장하지 않는다.

## 상태

Phase 2 원본 판정 Revise. 본 개발 지시서의 목표는 연구 엔진 구축과 검증이다. 현재 GPU 검증, 대규모 비교 학습, 신규성 입증은 미완료다. 원본 ZIP과 신규 ZIP의 CRC 검증, 포함 파일 해시 일치 검사는 수행했다. 기존 연구 코드의 전체 학습 재실행은 수행하지 않았다.
