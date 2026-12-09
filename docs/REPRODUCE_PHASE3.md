# Phase 3 실행 재현

검증 대상은 Windows의 기존 Ubuntu 24.04 WSL2와 RTX 3060이다. research/phase3 또는 검수 후보 SHA의 저장소 루트에서 실행한다. [.gitignore](../.gitignore)가 가상환경, 공개 자료 사본, 데이터 및 신규 체크포인트를 제외한다. Python 3.12용 의존성은 [requirements-wsl.txt](../configs/requirements-wsl.txt)에 있다.

```bash
python3 -m venv .venv-wsl
.venv-wsl/bin/python -m pip install -r configs/requirements-wsl.txt
git clone https://github.com/aks2203/deep-thinking.git external/deep-thinking
git -C external/deep-thinking checkout --detach 152fb1182fb5dc11275859407ceec46102c20e42
git clone https://github.com/aks2203/easy-to-hard-data.git external/easy-to-hard-data
git -C external/easy-to-hard-data checkout --detach 5c9e54c44eb1ca0986854a92506e3ff1376b6de0
.venv-wsl/bin/python benchmarks/fetch_data.py
curl -fL 'https://drive.usercontent.google.com/download?export=download&confirm=t&id=1I855ix-fvKCt02yw8tK_zZUw1ma9NUfQ' -o local-data/prefix_sums_official.pth
curl -fL 'https://drive.usercontent.google.com/download?export=download&confirm=t&id=1v1UR3thjujtYw_gT56T9iznzLyiB2uXY' -o local-data/mazes_official.pth
bash benchmarks/run_wsl.sh d0
bash benchmarks/run_wsl.sh tests
bash benchmarks/run_wsl.sh e1
bash benchmarks/run_wsl.sh e2
bash benchmarks/run_wsl.sh e3
.venv-wsl/bin/python benchmarks/plot_curves.py
```

이 서버의 Ubuntu는 ensurepip가 없어 표준 venv 생성이 pip 설치 단계에서 멈췄다. 이 경우 다음으로 가상환경을 준비한 뒤 위의 requirements 설치부터 이어간다. PyPI wheel 해시를 확인하고 가상환경에만 pip를 설치한다.

```bash
python3 -m venv --without-pip .venv-wsl
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp" PIP_NO_CACHE_DIR=1
.venv-wsl/bin/python - <<'PY'
import hashlib, json, pathlib, subprocess, sys, urllib.request
meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/pip/25.2/json"))
wheel = next(item for item in meta["urls"] if item["filename"].endswith(".whl"))
data = urllib.request.urlopen(wheel["url"]).read()
assert hashlib.sha256(data).hexdigest() == wheel["digests"]["sha256"]
path = pathlib.Path(".cache") / wheel["filename"]
path.write_bytes(data)
import os
env = dict(os.environ, PYTHONPATH=str(path.resolve()))
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--ignore-installed", str(path)], env=env, check=True)
PY
```

E:의 프로젝트 임시·캐시 공간을 사용했다. 실제 설치에서는 DT 유틸리티와 플롯 라이브러리를 각각 external/dt-extra, external/plot에 격리했다. 기존 환경에서 플롯 명령에는 `PYTHONPATH=external/plot`을 지정한다. 전체 패키지 버전은 [환경 기록](../experiments/environment.json)에 있다.

E2의 중단된 학습은 동일한 설정·arm으로 재실행하면 마지막 완료된 Adam 업데이트 이후부터 이어진다. 정상 종료된 실험을 처음부터 재현하려면 깨끗한 checkout에서 시작한다. 오래된 설정과 체크포인트가 섞이면 오류를 낸다. 학습 곡선과 최종 6계수는 소형 JSON에 남기고 optimizer 체크포인트는 로컬에 둔다. E1·E3 smoke는 짧은 재시작 단위다.

E3 후보 하나의 명령 형식은 `bash benchmarks/run_wsl.sh e3 --candidate cNCA --width 16 --lr .003 --updates 2 --seeds 1 --out experiments/e3_candidate.json`이다. 이번 실행에서는 전체 탐색 예산을 사용하지 않았다. 검수용 split과 본실험용 미공개 test를 구분한다. 자세한 입출력·계산 비용 정의는 [실험 규약](EXPERIMENT_PROTOCOL.md)을 참고한다.
