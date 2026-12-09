# Claude Code 독립 검수 인계 · Phase 3 Rev.3

**검수 대상 코드는 `b9f4236dff8f2be9d13623b424bd1271a228e98c`다.** 이 문서를 추가한 바로 다음 커밋이 인계용 HEAD다. 원격 비공개 저장소의 main 기준선은 `12446a49ad065e557160eee0017e4e3a82d87243`이며 연구 결과는 로컬 `research/phase3`에 있다. [GitHub 저장소](https://github.com/stickleetoto/WINN-CIN) · [검수 Issue #6](https://github.com/stickleetoto/WINN-CIN/issues/6)

공유 면 게이트의 반복 추론이 알고리즘 일반화나 실측 효율에 이점을 주는지를 검토한다. 제출 판정은 **Revise**다. 4³ 지평 하락을 재현했고 κ_h 고정 효과가 관측됐으나 해결 기준에 미달했다. CIN 어댑터의 유용한 정확도와 충분히 튜닝한 NCA 대비 우위는 미검증이다. 코드 작성자의 자체 테스트 6개가 통과했다. 독립 검수 결과는 아직 없다.

## 검수용 checkout

이 서버의 독립 검수 경로는 `C:\Users\stick\.codex\worktrees\winn-cin-phase3-review\WINN-CIN`이다. 개발 checkout은 `E:\인공지능 개발\WINN-CIN`이다. 검수 경로에서 아래 명령으로 코드·결과와 인계 문서의 차이를 구분한다.

```bash
git status --short --branch
git rev-parse HEAD
git diff --name-only b9f4236dff8f2be9d13623b424bd1271a228e98c HEAD
git diff --exit-code 12446a49ad065e557160eee0017e4e3a82d87243 HEAD -- reference/ research/ history/ SHA256SUMS.txt
python3 benchmarks/verify_handoff.py --archive '/mnt/d/영상/WINN_CIN_3060_Phase3_Rev2_Handoff.zip'
```

깨끗한 검수 worktree에서는 원격에 제외한 안쪽 ZIP이 없어 local_originals가 84다. 외부 인계 ZIP을 지정하면 zip_originals=85, inner_files=64여야 한다. 기존 서버의 격리 환경을 이용해 검수 checkout의 테스트를 실행할 수 있다. 아래 명령은 WSL에서 검수 루트를 현재 디렉터리로 둔다.

```bash
dev='/mnt/e/인공지능 개발/WINN-CIN'
PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest \
  "$dev/.venv-wsl/bin/python" -m unittest discover -s tests -v
```

데이터 재취득, 고정 버전, 전체 재실행 명령은 [재현 지침](REPRODUCE_PHASE3.md)에 있다. 데이터와 설치 환경을 새로 만들 때는 E:의 충분한 여유 공간을 사용한다. 원본 JSON은 후보 SHA에 보존돼 있으므로 재실행 결과는 검수 checkout에서 비교한다.

## 독립 확인 항목

1. **자료와 범위.** G0의 비공개 상태, main의 commit/tree, 6개 Issues와 원본 SHA를 확인한다. 스케일 버그 중단 기록과 누락된 과거 12³ 시드 결과의 출처를 대조한다. [G0](G0.md)
2. **동역학과 정밀도.** PyTorch IsoRule과 JAX P2Model에서 이전 게이트로 수송하는지, 양쪽 구현이 같은 면을 반대 부호로 읽는지 확인한다. D0의 초기 정밀도 실패를 재현할 때만 JAX 기본 정밀도를 쓴다. 정상 실행은 highest를 고정한다. CPU·GPU 수렴 오차, 총량·L1·벽, 유한성 검사 및 작은 경사 갱신을 확인한다.
3. **Deep Thinking 평가.** 원본 NPY/PTH 해시와 분할 인덱스를 다시 만들고 실제 입력 중복을 검사한다. BFS·prefix 정답이 CIN 입력을 통해 전달되지 않는지 확인한다. 공식 get_predicted, 벽 마스크와 모든 위치 일치 조건, progressive의 detach, 선형 readout 비용을 검토한다. 소형 재학습과 저자 체크포인트의 예산을 따로 비교한다.
4. **지평 하락과 ablation.** E2 phase2_replay의 30개 시드별 G-1 성공률을 원자료와 대조한다. 새 12³ 16개 표본에는 혼합 연결 사례가 없었다. κ_h=0은 미세조정 없이도 같은 성공 개수가 나왔다. 이 사후 대조를 독립 증거로 확대하지 말고 새 개발 split에서 추가 학습 효과를 확인한다. 목표 유출량·성공 유지율·표본별 오차를 함께 본다.
5. **비용과 NCA.** GPU 동기화, warm-up, 모델/배치 크기, 3회 latency 원자료, 추가 할당 peak의 정의를 점검한다. E3의 시드 1개·업데이트 2회와 본실험 후보 예산을 구분한다. 학습률·폭 선택용 validation과 새 최종 test의 분리를 검토한다.

검수 뒤 단계별 PASS/PARTIAL/BLOCKED/NOT RUN 및 Continue/Revise/Pivot/Stop 판단을 남긴다. 이번 제출은 본실험·E4·연구 브랜치 push 전에서 종료했다. [개발 보고서](PHASE3_DEVELOPMENT_REPORT.md) · [실험 규약](EXPERIMENT_PROTOCOL.md) · [실측 결과](../experiments/)
