# Oracle label pilot — 참조 마스크 자동 보정 A/B

[노트북](../notebooks/Kvasir_Oracle_Label_Pilot.ipynb) | [Colab에서 열기](https://colab.research.google.com/github/hiasince04/kvasir-polyp-segmentation/blob/main/notebooks/Kvasir_Oracle_Label_Pilot.ipynb)

## 목적과 실행

실제 검수자를 대체하는 것이 아니라 라벨 변경 효과를 탐색하는 별도의 oracle 실험입니다. Colab GPU 런타임에서 `PROFILE="research"`로 모두 실행합니다. 동일 설정의 기준 모델 체크포인트가 작업 폴더에 있으면 재사용하고 없으면 새로 학습합니다. `LOCAL_ARCHIVE`로 공개 데이터 ZIP을 지정할 수 있습니다. 마지막 결과 ZIP의 `RESULTS.md`, `test_comparison.csv`, `test_paired.csv`, `protocol.json`, `matched_schedule.json`을 확인합니다.

## 비교 조건

- val_audit 영상의 TTA 불확실성 순위에서 상위 20%를 참조 라벨 열람 전에 결정합니다.
- A: 동일 영상의 기존 예측 마스크. B: 동일 영상의 공개 참조 마스크.
- 동일 시작 모델, 이미지, 학습 조건 및 평가 분할. 기존 테스트 분할을 재사용하는 탐색적 비교입니다.
- Dice, Boundary F1 및 짝지은 bootstrap 95% 구간으로 B−A를 해석합니다. 시작 모델은 기술적 비교 기준이며 A/B와 동일한 추가 학습 조건은 아닙니다.

## 검증 상태

합성 데이터 CPU 스모크 실행(2026-11-29): 선택 1건, 변경 1건, A/B 학습 및 결과 파일 생성 확인. 이 실행에서 Dice와 Boundary F1의 B−A는 모두 0이며 구현 점검일 뿐 의료영상 성능의 근거가 아닙니다. 이후 사용자가 Colab research/CUDA 실험 결과 요약을 전달했습니다. 아래에 보고값을 기록합니다. 원본 ZIP은 미첨부이며 독립 검증은 하지 않았습니다.

공개 참조 마스크는 절대적인 임상 정답이 아니며 B의 참조 일치도는 정의상 자명합니다. 이 실험은 사람 검수 효과, 시간 절감 또는 임상 효능을 입증하지 않습니다. 실제 사람 검수는 Review → Fine-tune 경로를 별도로 사용합니다. 미실행 수치를 실제 결과로 기록하지 않습니다.

## 후속 GPU 실행 요약 (2026-11-30 정리)

Profile: research, Device: cuda, Selected: 20, Changed: 20. 테스트 이미지 100장, 이미지 그룹 100개.

| 지표 | 시작 모델 | A: 예측 라벨 | B: 공개 참조 라벨 | B−A | Paired 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| Dice | 0.840598 | 0.844761 | 0.838884 | -0.005876 | [-0.020954, 0.007480] |
| Boundary F1 | 0.488392 | 0.479584 | 0.477517 | -0.002068 | [-0.026979, 0.022374] |

두 지표 모두 inconclusive. 참조 라벨을 사용한 조건에서 뚜렷한 개선을 관찰하지 못했습니다. 소량의 어려운 사례에 집중한 추가 학습이 기존 학습 능력에 영향을 주었을 가능성을 가설로 두고 [Replay A/B](replay.md)를 수행했습니다. 가설 자체가 원인으로 검증된 것은 아닙니다.

출처: 사용자 제공 Colab 결과 요약. 시작 모델은 추가 학습량이 일치하는 비교군이 아닙니다.
