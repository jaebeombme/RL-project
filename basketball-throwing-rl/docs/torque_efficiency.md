# 토크 제어 PPO: 동작 효율 실험

이 실험의 질문은 **성공률을 유지하면서 더 짧은 시간과 더 적은 제어 노력으로 던질 수 있는가?** 입니다. 일정 성공률까지 필요한 학습 스텝(학습 효율)을 주된 성과로 주장하지 않습니다. 현재 코드는 실험 도구이며, 효율 개선 결과를 미리 보장하지 않습니다.

## 환경

기존 `train.py`, `BasketballThrowEnv`, `BasketballHoopEnv`와 위치 제어 XML은 그대로 유지합니다. 새 `BasketballTorqueEnv`는 `assets/planar_torque.xml`의 두 motor actuator를 사용합니다.

- 물리 주기: 0.002 s, 기본 제어 주기: 0.02 s. 최대 2 s / 100 제어 스텝.
- 부착: 공 중심을 팔꿈치 링크의 로컬 x=0.43 m에 배치합니다. 팔 끝과 공 표면 사이에 5 mm 간격을 두고 weld의 위치·자세를 일치시켜, 초기 겹침이 방출 때 인위적인 반발력을 만들지 않게 합니다.
- 방출: 마지막 출력이 `> 0`이면 해당 제어 스텝 **시작 시점**에 weld를 해제합니다. 방출 후에도 팔과 공이 충돌할 수 있으며, 이후 공이 림 안쪽 판정면을 위에서 아래로 통과하면 득점합니다.
- 기본 관측 16개에는 관절 각도(2), 각속도(2), 공 위치(3), 공 선속도(3), 골대 위치(3), 방출 여부(1), 림 진입 여부(1), 남은 초(1)가 포함됩니다. DMP는 기준 관절 각도·각속도 4개와 고정된 가중치 6개를 추가합니다.
- 학습 CLI 기본 골대: 매 에피소드 `x ~ U(1.0,1.5)`, `z ~ U(0.75,1.1)`, `y=0`. 범위와 고정 골대는 CLI로 선택합니다. 목표 body를 이동하므로 표시와 림 충돌 형상이 함께 이동합니다.
- 설정 허용 범위 `x∈[0.9,3], z∈[0.3,2]`는 공간 검증 범위이며 모든 점의 도달 가능성을 보장하지 않습니다. 더 넓은 범위는 별도 도달성 확인 후 사용하세요.

### 제어 모드

| `--control-mode` | 정규화 action | 관절 제어 |
|---|---|---|
| `torque` (기본) | 어깨 토크, 팔꿈치 토크, 방출 | 입력에 관절별 토크 한계를 곱합니다. |
| `position` | 어깨 목표, 팔꿈치 목표, 방출 | 기존 초기 자세 기준 ±1.4 rad 목표와 35/30 비례 게인을 사용합니다. |
| `dmp` | 어깨 목표, 팔꿈치 목표, 어깨 RBF 가중치 3개, 팔꿈치 RBF 가중치 3개, 방출 | 이산 DMP가 생성한 기준 각도·각속도를 PD 제어기로 추종합니다. |

DMP는 첫 스텝의 RBF 가중치로 궤적 형상을 정하고 에피소드 동안 고정합니다. 정규화된 가중치에 36을 곱하고, 기저함수의 가중 평균에 감쇠 위상과 목표 변위 `g - y0`를 곱해 형상 항을 계산합니다. 시간 척도는 0.6초이며 목표 각도와 방출 신호는 매 제어 스텝에 적용됩니다. [Ijspeert et al. (2013), 식 (2.1)–(2.4)](https://pubmed.ncbi.nlm.nih.gov/23148415/)

기본 `--release-mode step`은 매 스텝 마지막 action이 양수일 때 방출합니다. `--release-mode scheduled`는 첫 action의 마지막 값을 첫~마지막 제어 스텝에 대응시켜 방출 시점을 한 번 예약합니다. 기본 2초 환경에서는 0~1.98초입니다. 예약 모드는 방출까지 남은 초를 관측에 추가하며 첫 관측에는 `-1`을 채웁니다.

`--release-rule`은 방출 후 득점 규칙을 설정합니다. `direct`에서는 팔 재접촉이 실패이며, `free`에서는 직접 투구와 재타격으로 득점할 수 있습니다. `instant_hit`에서는 환경이 첫 스텝에 방출하므로 정책의 방출 action을 제거하고, 팔 재접촉을 거친 림 통과만 득점으로 집계합니다. 학습·평가 CSV에 첫 방출 후 팔 접촉 시점을 기록합니다.

모든 모드는 관절별 토크 상한(기본 8/5 N·m)과 같은 motor 및 비용 계산을 사용합니다. `--work-weight`는 실제 누적 절대 기계적 일에 대한 보상 페널티 계수입니다.

### 득점 판정

공을 놓은 뒤 물리 스텝마다 공 중심의 이동 구간을 검사합니다. 공 중심이 림 높이에서 림 안쪽 개구부를 위에서 아래로 통과하면 즉시 득점합니다. 이전 위치와 현재 위치를 선형 보간해 평면과의 교차점을 구합니다.

림은 반지름 0.16 m의 12각형 capsule입니다. 판정면은 림 튜브 안쪽의 12각형 전체입니다. 중심에서 변까지의 거리는 `0.16*cos(pi/12) - 0.012 ≈ 0.14255 m`입니다. 네트와 백보드는 없습니다.

바닥에 먼저 닿거나 영역을 벗어나면 실패 종료(`terminated`). 시간 제한은 `truncated`; 그때까지 방출하지 않았으면 `no_release` 실패입니다. 실패에도 명시적 패널티가 있어 공을 놓지 않거나 빨리 실패해 비용만 줄이는 전략을 억제합니다. 성공 이후 팔의 정지·회복 동작은 현재 과제에 포함되지 않습니다.

## 보상과 독립 평가 지표

제어 스텝 보상:

```
r = 10 * success - 5 * terminal_failure
    + terminal * released * 5.0 * max(0, 1 - d_min / 1.0 m)
    - time_weight * elapsed_seconds_this_step
    - effort_weight * integral(sum((actual_tau / torque_limit)^2), dt)
    - work_weight * integral(sum(abs(actual_tau * joint_velocity)), dt)
```

거리 항은 가설 2-A를 기본으로 사용합니다. 공을 놓는 순간부터 물리 스텝마다 공 중심과 림 중심 사이의 3차원 거리를 재고, 최솟값 `d_min`으로 에피소드 종료 시 최대 5점을 더합니다. 방출하지 않거나 최소거리가 1 m 이상이면 거리 보상은 0입니다. 기존 거리 차분 방식은 `--distance-mode progress --distance-weight 0.4`로 재현할 수 있습니다. PPO의 `gamma=0.99`도 조기 성공을 선호할 수 있으므로 baseline은 '시간 선호가 전혀 없는 모델'이 아니라 **명시적 시간·노력 비용이 없는 모델**입니다.

| preset | 시간 비용 가중치 | 제어 노력 비용 가중치 |
|---|---:|---:|
| baseline | 0 | 0 |
| time | 0 | 0 |
| efficient | 0 | 0.05 |

세 조건은 같은 토크 환경, 성공 판정, PPO 설정을 사용합니다. 성공률과 효율의 trade-off를 보여주려면 후속 실험에서 비용 계수도 변화시키세요.

보상 가중치가 0이어도 다음 지표는 항상 기록합니다.

| 필드 | 의미 / 단위 |
|---|---|
| is_success | 득점 판정 여부 |
| elapsed_steps | 실행한 제어 호출 횟수, 마지막 호출은 조기 종료 가능 |
| elapsed_time_s | 실제 시뮬레이션 시간, s |
| success_time_s | 성공 시점, 실패는 null |
| release_time_s | 방출 시점, 미방출은 null; 즉시 방출은 0 |
| torque_squared_integral | `∫sum(tau_i²)dt`, (N m)² s |
| normalized_effort | `∫sum((tau_i/limit_i)²)dt`, s |
| absolute_work_j | `∫sum(abs(tau_i*dq_i))dt`, J |

제어 노력과 일량은 **실제 actuator 토크**를 물리 스텝 시작 상태에서 읽어 좌측 직사각형 적분합니다. 토크 제곱은 에너지가 아닙니다. absolute_work_j도 회생·전기 손실을 모델링한 배터리 소모가 아니라 절대 기계적 일량의 근사입니다. 시간은 정확한 누적 물리 스텝이며 비용 적분은 수치 근사입니다. 방출 이후에도 종료까지 팔 제어 비용을 포함합니다.

## 실행

Python 3.10 이상 권장. 저장소의 `basketball-throwing-rl` 디렉터리에서 실행합니다.

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest tests -q

# 빠른 설치/학습 경로 점검: 성능 실험이 아닙니다.
python scripts/torque_experiment.py train --out runs/torque_smoke \
  --timesteps 2048 --n-steps 128 --batch-size 64 --seed 42

# 고정 골대부터 학습하는 경우
python scripts/torque_experiment.py train --out runs/fixed_efficient_seed42 \
  --preset efficient --fixed-target --target 1.25 0 0.9 \
  --timesteps 1000000 --seed 42

# 시드 3개 × 제어 모드 3개 × 보상 설정 4개
python scripts/torque_study.py --out runs/control-reward-study --seeds 0 1 2 \
  --control-modes torque position dmp --timesteps 1000000 --workers 6

# 별도 미학습 위치에서 평가 + 첫 에피소드 GIF
python scripts/torque_experiment.py evaluate \
  --run runs/fixed_efficient_seed42 --out runs/eval_heldout_seed42 \
  --targets 1.1,0.82 1.35,1.02 1.45,0.95 --gif
```

출력 디렉터리는 덮어쓰지 않습니다. 학습 중 관측만 VecNormalize로 정규화하고 보상은 정규화하지 않습니다. `final_model.zip`과 `vecnormalize.pkl`은 반드시 한 쌍으로 보관합니다. `config.json`에 환경·PPO 설정, seed, 버전, 실제 학습 스텝을 저장합니다. PPO rollout 크기로 인해 실제 학습 스텝은 요청 예산보다 약간 커질 수 있습니다. 중간 checkpoint에는 같은 스텝 번호의 VecNormalize 파일이 함께 저장됩니다. 기본 평가 CLI는 최종 모델 쌍을 사용합니다.

평가 결과는 `episodes.csv`, `evaluation.json`입니다. 기본 3×3 골대 격자에서 deterministic policy로 평가하며, 각 위치별 결과와 전체 결과를 모두 저장합니다. 실패를 포함한 성공률·비용과 **성공한 에피소드에 한정한** 시간·비용 평균을 함께 제공합니다. 성공이 없으면 성공 조건부 평균은 0이 아니라 null입니다. JSON의 std는 에피소드 값의 모집단 표준편차이며 신뢰구간이 아닙니다.

현재 초기 자세와 동역학은 고정이므로 같은 모델·같은 골대의 deterministic 반복은 사실상 중복입니다. `--episodes`를 늘려 이것을 독립 표본으로 해석하면 안 됩니다. 여러 독립 **학습 seed**와 다양한 평가 골대가 중요합니다. 세 모델 모두 성공한 공통 목표 집합에서도 시간·비용을 비교하고, 각 모델이 실패한 목표를 반드시 따로 보고하세요. 저장된 per-episode 행으로 공통 성공 집합을 구성할 수 있습니다. 평균 return은 preset마다 보상 함수가 달라 직접적인 효율 비교 지표가 아닙니다.

## 참고 자료와 차이

- 강의 자료 `RL_8강_실습_Simulation.pdf`: MJCF로 형상을 만들고 MuJoCo 물리를 Gymnasium reset/step으로 감싸는 구성 참고. 강의의 CartPole Q-network를 이 실험의 알고리즘으로 사용하지 않습니다.
- Pahič et al., *Robot skill learning in latent space of a deep autoencoder neural network*, Robotics and Autonomous Systems 135 (2021), 103690. DOI: https://doi.org/10.1016/j.robot.2020.103690. 논문은 MuJoCo의 평면 투척, 거리·높이 목표, DMP/AE 잠재공간과 PoWER 계열 학습을 다룹니다. 3개 관절을 사용하며 공은 홀더에서 수동적으로 이탈합니다. 본 구현의 **2관절 직접 토크 PPO, 명시적 방출 행동, 동작 효율 비용은 별도 설계**입니다. 논문의 표본 효율 결과를 본 코드의 동작 효율 근거로 가져오지 않습니다.
- PPO / 지원 행동 공간: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
- MuJoCo actuator/제약: https://mujoco.readthedocs.io/en/stable/XMLreference.html

본 PR 검증은 환경 동작과 학습 파이프라인의 실행 가능성까지입니다. 수렴, 높은 성공률, 동작 효율 개선은 충분한 학습과 위 비교 실험 후 판단해야 합니다.

## 제어 모드와 보상 설정 비교

기본 실험은 시드 0, 1, 2와 제어 모드 `torque`, `position`, `dmp`, 아래 보상 설정 4개를 교차해 **36개 PPO 정책**을 처음부터 학습합니다.

| 보상 설정 | 정규화 토크 비용 가중치 | 절대 기계적 일 가중치 (J⁻¹) |
|---|---:|---:|
| none | 0 | 0 |
| torque | 0.5 | 0 |
| work | 0 | 0.02 |
| both | 0.5 | 0.02 |

시간 비용 가중치는 기본값 0이며 관절 토크 상한은 모든 설정에서 동일합니다. 각 PPO 정책은 기본 1,000,000 제어 스텝을 요청합니다. 최종 그래프에는 rollout 단위로 올림된 실제 스텝 수가 표시됩니다. 기본 평가 시점은 100k, 250k, 500k, 750k 및 최종 모델이며, 같은 300개 목표와 체크포인트별 관측 정규화 파일을 사용합니다.

각 실행은 `<제어 모드>-<보상 설정>-seed<번호>`로 저장됩니다. `initialization-audit.json`은 같은 제어 모드와 시드 안에서 초기 정책이 일치하는지, 그리고 초기 관측 정규화 통계가 학습 전에 새로 생성됐는지 확인합니다.

36개 실행과 평가가 끝나면 아래 파일을 자동 생성합니다.

- `learning-curve.png`는 제어 모드별 패널에 보상 설정별 성공률 평균과 시드 간 표본 표준편차를 표시합니다.
- `metrics-curves.png`는 에피소드 시간, 정규화 토크 비용, 누적 토크 제곱, 절대 기계적 일의 평균과 시드 간 표본 표준편차를 표시합니다. 실패한 에피소드도 포함합니다.
- `summary.csv`와 `summary.json`에는 시드별 결과, 성공 에피소드 지표, 같은 시드에서 모든 설정이 성공한 공통 목표 지표가 들어 있습니다. 공통 성공 결과가 없는 경우 비용 평균을 비워둡니다.
- 각 최종 정책은 첫 번째 고정 평가 목표에서의 투구를 `<제어 모드>-<보상 설정>-seed<번호>-eval-final/first_episode.gif`에 저장합니다. `report.md`에서 36개 GIF에 접근할 수 있습니다. 기본 렌더링은 OSMesa를 사용하며, 환경 변수 `MUJOCO_GL`로 변경할 수 있습니다. `--no-gifs`를 지정하면 평가와 지표 그래프만 생성합니다.

기존 평가 결과로 그래프를 다시 생성하려면 `python scripts/summarize_torque_study.py runs/control-reward-study`를 실행합니다.

### 방출 규칙을 포함한 토크·위치 제어 비교

아래 명령은 파일럿과 같은 고정 골대에서 두 제어 모드와 세 방출 규칙, 네 보상 설정, 다섯 시드를 교차합니다. 총 120개 정책을 각각 정확히 1,000,000 제어 스텝 학습합니다.

```bash
python scripts/torque_study.py --out runs/torque-position-release-study \
  --control-modes torque position --release-rules direct instant_hit free \
  --seeds 42 43 44 45 46 --fixed-target 1.25 0.90 \
  --timesteps 1000000 --n-steps 1000 --batch-size 250 --workers 6
```

고정 골대에서 체크포인트별 결정론적 투구를 평가합니다. 성공률 그래프는 이 골대에서의 시드별 성공 여부를 집계합니다. `report.md`에 방출 규칙별 효율 그래프와 최종 정책 GIF를 연결합니다. 여러 골대를 무작위로 학습하고 공통 300개 목표에서 평가하려면 명령에서 `--fixed-target 1.25 0.90`을 뺍니다.
