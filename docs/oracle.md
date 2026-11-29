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

합성 데이터 CPU 스모크 실행(2026-11-29): 선택 1건, 변경 1건, A/B 학습 및 결과 파일 생성 확인. 이 실행에서 Dice와 Boundary F1의 B−A는 모두 0이며 구현 점검일 뿐 의료영상 성능의 근거가 아닙니다. 실제 Kvasir-SEG GPU 실험은 아직 실행하지 않았습니다.

공개 참조 마스크는 절대적인 임상 정답이 아니며 B의 참조 일치도는 정의상 자명합니다. 이 실험은 사람 검수 효과, 시간 절감 또는 임상 효능을 입증하지 않습니다. 실제 사람 검수는 Review → Fine-tune 경로를 별도로 사용합니다. 미실행 수치를 실제 결과로 기록하지 않습니다.
