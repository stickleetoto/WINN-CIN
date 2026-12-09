"""p2_aggregate.py -- merge the Phase 2 result files into p2_results_all.json and write p2_summary.md (tables only)."""
import json, os
import numpy as np
from scipy import stats

G_FILES = ['p2_suiteG_part0.json', 'p2_suiteG_part1.json', 'p2_suiteG_part2.json', 'p2_suiteG_part3.json']
P_FILES = ['p2_suiteP_part0.json', 'p2_suiteP_part1.json', 'p2_suiteP_part2.json', 'p2_suiteP_part3.json']
OTHER = ['r0_results', 'p2_handbuilt', 'p2_r3_extra', 'p2_hier', 'p2_winn', 'p2_winn_hard', 'p2_timing', 'p2_sparse']
G_TESTS = ['val_4', 'big_6', 'big_8', 'values_x3', 'negative_values', 'sources_5', 'no_walls', 'noise_0.1']
G_ORDER = ['T-signed-R1', 'T-signed-R1-iso', 'T-signed-R2', 'T-dual-R1', 'T-signed-F1', 'T-signed-F2', 'T-signed-F3',
           'Tstateless-signed-M3', 'Tstatic-signed', 'NCA-M4-H8', 'cNCA-M3-H8', 'CIN-F2']
TEST_NAMES = {'all_patterns': '전 패턴', 'noise_0.1': '잡음 0.1', 'train_patterns': '학습 패턴 6개', 'held_out': '보류 패턴 2개',
              'in_range': '학습 범위', 'x1_1.5to3': 'x₁ 범위 밖 (1.5~3)', 'values_1.5to3': '값 범위 밖 (1.5~3)',
              'K8': 'K=8', 'K4': 'K=4', 'K12_unseen_length': 'K=12 (처음 보는 길이)'}
m = lambda v: float(np.mean(v))


def load(files):
    out = []
    for f in files:
        if os.path.exists(f):
            out += json.load(open(f))
    return out


def solved(v, thr=0.9):
    return int(sum(x >= thr for x in v))


def main():
    G, P = load(G_FILES), load(P_FILES)
    Gd = {r['model']: r for r in G}
    allres = {'suiteG': G, 'suiteP': P}
    for name in OTHER:
        if os.path.exists(name + '.json'):
            allres[name] = json.load(open(name + '.json'))
    L = []
    # ---------------- Suite G
    L += ['### G-1. 무작위 전달 과제: 시험별 성공률 (시드 10개 평균)', '',
          '| 모델 | 성공 시드 | 4³ 새 배치 | 6³ | 8³ | 값 ×3 | 음수 값 | 출발 5개 | 벽 없음 | 잡음 0.1 |', '|---|---|---|---|---|---|---|---|---|---|']
    hb = allres.get('p2_r3_extra', {}).get('handbuilt')
    if hb:
        L.append('| 손으로 만든 R1-iso (학습 없음) | 해당 없음 | ' + ' | '.join(f"{m(hb[t]['success']):.3f}" for t in G_TESTS) + ' |')
    for lab in G_ORDER:
        if lab in Gd:
            r = Gd[lab]
            L.append(f"| {lab} | {solved(r['tests']['val_4']['success'])}/10 | " + ' | '.join(f"{m(r['tests'][t]['success']):.3f}" for t in G_TESTS) + ' |')
        else:
            L.append(f'| {lab} | NOT RUN | ' + ' | '.join(['–'] * len(G_TESTS)) + ' |')
    L += ['', '성공 시드 = 4³ 새 배치에서 성공률 0.9 이상인 시드 수. 표본 하나의 성공 = 목표 큐브 내용물의 상대오차 0.15 이하.', '']
    L += ['### G-2. 비용, 상태 수, 학습 안정성', '',
          '| 모델 | 상태/큐브 | 규칙 파라미터 | MAC/큐브 | 선택 학습률 | 4³ 성공률 시드 범위 | 최종 손실 (평균) | 다른 학습률의 4³ 성공률 | 학습+평가 시간(초) |', '|---|---|---|---|---|---|---|---|---|']
    for lab in G_ORDER:
        if lab not in Gd:
            continue
        r = Gd[lab]
        v = r['tests']['val_4']['success']
        best = str(r['best_lr'])
        other = [k for k in r['lrs'] if k != best][0]
        fl = m(r['lrs'][best]['loss_curve'][-1][1:])
        L.append(f"| {lab} | {r['state_floats_per_cell']} | {r['n_rule_params']} | {r['macs_per_cell']} | {best} | {min(v):.2f}–{max(v):.2f} | {fl:.4f} | "
                 f"{m(r['lrs'][other]['val_success']):.3f} | {r['seconds']:.0f} |")
    L += ['', '시간은 다른 작업과 2코어를 나눠 쓴 상태의 벽시계 시간이라 모델 간 비교에는 쓰지 말 것. 비용 비교는 T-1 표를 쓴다.', '']
    L += ['### G-3. 연결 여부별 성공률 (4³ 새 배치)', '', '| 모델 | 출발지가 모두 목표와 연결 | 모두 단절 |', '|---|---|---|']
    if hb:
        L.append(f"| 손으로 만든 R1-iso | {m(hb['val_4']['success_all_connected']):.3f} | {m(hb['val_4']['success_none_connected']):.3f} |")
    for lab in G_ORDER:
        if lab in Gd:
            t = Gd[lab]['tests']['val_4']
            L.append(f"| {lab} | {m(t['success_all_connected']):.3f} | {m(t['success_none_connected']):.3f} |")
    L.append('')
    ex = allres.get('p2_r3_extra', {})
    if ex.get('extra'):
        names = ['val_4_T48', 'big_6_T72', 'big_8_T96', 'big_12_T144']
        L += ['### G-4. 스텝 수를 2배로 늘린 시험 (학습은 4³, 24스텝)', '', '| 모델 | 4³ 48스텝 | 6³ 72스텝 | 8³ 96스텝 | 12³ 144스텝 |', '|---|---|---|---|---|']
        if hb:
            L.append('| 손으로 만든 R1-iso | ' + ' | '.join(f"{m(hb[t]['success']):.3f}" for t in names) + ' |')
        for lab, r in ex.get('extra_from_log', {}).items():
            L.append(f'| {lab} | ' + ' | '.join(f'{r[t][0]:.3f} ({r[t][1]:.2f}–{r[t][2]:.2f})' for t in names) + ' |')
        for lab, r in ex['extra'].items():
            L.append(f'| {lab} | ' + ' | '.join((f"{m(r[t]['success']):.3f} ({np.min(r[t]['success']):.2f}–{np.max(r[t]['success']):.2f})" if t in r else 'NOT RUN') for t in names) + ' |')
        L += ['', '값은 시드 10개 평균 (최소–최대). 위 네 학습 모델의 값은 시간 제한에 걸린 실행의 출력 로그에서 옮긴 것이다.', '']
    # ---------------- statistics
    tests = []

    def fisher(a, b, name):
        if a in Gd and b in Gd:
            sa, sb = solved(Gd[a]['tests']['val_4']['success']), solved(Gd[b]['tests']['val_4']['success'])
            p = stats.fisher_exact([[sa, 10 - sa], [sb, 10 - sb]])[1]
            tests.append((name, f'{a} {sa}/10 vs {b} {sb}/10', 'Fisher 정확 검정', p))

    def mwu(a, b, t, name):
        if a in Gd and b in Gd:
            x, y = Gd[a]['tests'][t]['success'], Gd[b]['tests'][t]['success']
            p = stats.mannwhitneyu(x, y, alternative='two-sided')[1]
            tests.append((name, f'{a} {m(x):.3f} vs {b} {m(y):.3f} ({t})', 'Mann–Whitney U', p))

    fisher('T-signed-R1', 'T-signed-F1', '정류 시점의 효과')
    mwu('T-signed-F2', 'T-signed-F1', 'val_4', '선형 시점에서 쌍 곱의 효과')
    mwu('T-signed-R2', 'T-signed-R1', 'big_8', '정류 시점에서 쌍 곱의 효과 (8³)')
    mwu('T-signed-R2', 'T-signed-R1', 'val_4', '정류 시점에서 쌍 곱의 효과 (4³)')
    mwu('T-signed-R1-iso', 'T-signed-R1', 'big_6', '대칭 공유의 효과 (6³)')
    fisher('T-signed-R1', 'Tstateless-signed-M3', '지속 면 상태의 효과 (4³ 성공 시드)')
    mwu('T-signed-R1', 'Tstateless-signed-M3', 'big_6', '지속 면 상태의 효과 (6³)')
    fisher('T-signed-R1', 'NCA-M4-H8', '일반 NCA 대비')
    fisher('T-signed-R1', 'cNCA-M3-H8', '보존형 NCA 대비')
    mwu('T-signed-R1', 'cNCA-M3-H8', 'big_6', '보존형 NCA 대비 (6³)')
    mwu('T-signed-R1', 'T-dual-R1', 'big_8', '서명 대 이중 게이트 (8³)')
    L += ['### G-5. 통계 검정', '', '| 비교 | 값 | 검정 | p |', '|---|---|---|---|']
    for name, desc, test, p in tests:
        L.append(f'| {name} | {desc} | {test} | {p:.2g} |')
    L += ['', f'검정 {len(tests)}개. 본페로니 기준은 p < {0.05 / max(1, len(tests)):.4f}. 시드가 10개라 검정력이 낮다.', '']
    allres['statistics'] = [{'comparison': a, 'values': b, 'test': c, 'p': float(p)} for a, b, c, p in tests]
    # ---------------- Suite P
    tk_names = {'xor': 'XOR (2비트)', 'parity3': '3비트 패리티', 'multiply': '곱셈 x₁·x₂', 'seqmem': '순차 입력 3개 기억'}
    p_order = ['T-dual-none', 'T-dual-R2', 'Tstatic-dual', 'Tstateless-dual-M6', 'NCA-M7-H8', 'CIN-F2']
    L += ['### P-1. 프로그램 연산 과제 (면별·큐브별 파라미터 허용, 시드 10개)', '']
    for tk in ('xor', 'parity3', 'multiply', 'seqmem'):
        recs = {r['model']: r for r in P if r['task'] == tk}
        if not recs:
            L += [f'**{tk_names[tk]}**: NOT RUN', '']
            continue
        tn = list(next(iter(recs.values()))['tests'].keys())
        L += [f'**{tk_names[tk]}**', '', '| 모델 | 파라미터 | MAC/큐브 | ' + ' | '.join(f'{TEST_NAMES.get(t, t)} (성공 시드)' for t in tn) + ' |', '|---|---|---|' + '---|' * len(tn)]
        for lab in p_order:
            if lab in recs:
                r = recs[lab]
                L.append(f"| {lab} | {r['n_params']} | {r['macs_per_cell']} | " + ' | '.join(f"{m(r['tests'][t]['success']):.3f} ({solved(r['tests'][t]['success'])}/10)" for t in tn) + ' |')
            else:
                L.append(f'| {lab} | – | – | ' + ' | '.join(['NOT RUN'] * len(tn)) + ' |')
        L.append('')
    # ---------------- hand-built
    hbj = allres.get('p2_handbuilt')
    if hbj:
        L += ['### H-1. 구성적 해 (학습 없음)', '', '| n비트 패리티 | 패턴 수 | 성공률 | 큐브 수 | 스텝 |', '|---|---|---|---|---|']
        for n, r in hbj['parity'].items():
            L.append(f"| {n} | {r['patterns']} | {r['success_fraction']:.3f} | {r['cells']} | {r['steps']} |")
        ms = hbj['multiply_splitter']
        L += ['', f"곱셈 분배기: 시행 {ms['trials']}회, x₁ ∈ [−3, 3], x₂ ∈ [0, 1], 최대 절대오차 {ms['max_abs_error']:.2e}.", '',
              '| 격자 | 스텝 | 표본 | 성공률 | 모두 연결된 경우 | 모두 단절된 경우 |', '|---|---|---|---|---|---|']
        for r in hbj['path']:
            L.append(f"| {r['n']}³ | {r['T']} | {r['samples']} | {r['success_fraction']:.3f} | {r['success_all_connected']:.3f} | {r['success_none_connected']:.3f} |")
        L.append('')
    # ---------------- timing
    tm = allres.get('p2_timing')
    if tm:
        sizes = sorted({r['n'] for r in tm})
        L += ['### T-1. 실측 시간 (CPU, JAX jit, 조밀 갱신, 다른 작업 없이 측정)', '',
              '| 모델 | 상태/큐브 | MAC/큐브 | ' + ' | '.join(f'ns/큐브·스텝 ({n}³)' for n in sizes) + ' | ns/MAC (최대 격자) |', '|---|---|---|' + '---|' * (len(sizes) + 1)]
        labs = []
        for r in tm:
            if r['model'] not in labs:
                labs.append(r['model'])
        for lab in labs:
            rr = {r['n']: r for r in tm if r['model'] == lab}
            L.append(f"| {lab} | {rr[sizes[0]]['state_floats_per_cell']} | {rr[sizes[0]]['macs_per_cell']} | " + ' | '.join(f"{rr[n]['ns_per_cell_step']:.1f}" for n in sizes)
                     + f" | {rr[sizes[-1]]['ns_per_mac']:.2f} |")
        L.append('')
    sp = allres.get('p2_sparse')
    if sp:
        L += ['### T-2. 조밀 갱신 대 이벤트 기반 갱신 (numpy, 손으로 만든 경로 규칙, 스텝 12n)', '',
              '| 격자 | 조밀 (초/표본) | 임계 | 이벤트 (초/표본) | 속도비 | 면 갱신 비율 | 수송 큐브 비율 | 게이트 최대 차이 | 성공률 |', '|---|---|---|---|---|---|---|---|---|']
        for r in sp:
            for k, v in r.items():
                if k.startswith('event_thresh_'):
                    L.append(f"| {r['n']}³ | {r['dense_seconds_per_sample']:.3f} | {k[13:]} | {v['seconds_per_sample']:.3f} | {v['speedup_vs_dense']:.2f}× | {v['face_updates_fraction']:.3f} | "
                             f"{v['cell_transport_fraction']:.3f} | {v['max_abs_gate_diff_vs_dense']:.1e} | {v['success_fraction']:.2f} |")
        L.append('')
    wh = allres.get('p2_winn_hard')
    if wh:
        L += ['### W-2. WINN-Dynamic, 더 어려운 설정 (정확도, 괄호는 0.95 이상인 시드 수)', '',
              '| 모델 | 파라미터 | MAC/스텝 | ' + ' | '.join(TEST_NAMES.get(t, t) for t in wh['results'][0]['tests'].keys()) + ' |', '|---|---|---|' + '---|' * len(wh['results'][0]['tests'])]
        for r in wh['results']:
            L.append(f"| {r['model']} | {r['n_params']} | {r['macs_per_step']:.0f} | " + ' | '.join('적용 불가' if v is None else f"{m(v):.3f} ({solved(v, 0.95)}/10)" for v in r['tests'].values()) + ' |')
        L.append('')
    json.dump(allres, open('p2_results_all.json', 'w'))
    open('p2_summary.md', 'w').write('\n'.join(L))
    return '\n'.join(L)


if __name__ == '__main__':
    print(main())
