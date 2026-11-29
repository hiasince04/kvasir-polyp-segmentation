# Kvasir-SEG polyp segmentation research

공개 내시경 용종 영상으로 기준 분할 모델, 오류 분석, 검수 우선순위, 사람 검수 및 라벨 변경 효과의 통제 비교를 연구하는 프로젝트입니다.

| Notebook | 역할 |
| --- | --- |
| [Research](notebooks/Kvasir_SEG_Research.ipynb) | 기준 모델, 실패 분석, 손실 변경, 불확실성 및 합성 오류 평가 |
| [Review](notebooks/Kvasir_SEG_Review_Colab.ipynb) | 기준 모델 재사용, 예측 검수 또는 독립 후보 라벨 검수, 사람 판단 기록 |
| [Fine-tune](notebooks/Kvasir_SEG_Reviewed_Label_Finetune.ipynb) | 동일 영상과 시작 조건에서 검수 전후 라벨의 A/B 비교 |
| [Oracle pilot](notebooks/Kvasir_Oracle_Label_Pilot.ipynb) | 엔트로피 상위 20%의 예측 라벨과 공개 참조 라벨을 이용한 독립 A/B 비교 |

기준 모델에서 모델 개선 실험과 데이터 검수 실험이 분기됩니다. 손실 변경 모델은 검수 앱의 입력이 아닙니다. Review의 `prediction`은 TTA 평균 확률의 엔트로피 순위, `annotation`은 독립 후보 PNG와 모델 예측의 경계/불일치 점수 순위입니다. 각 모드는 별도 검수 세션을 사용합니다. 검수 결과 ZIP 한 개를 Fine-tune에 전달하여 동일 모드 내에서 비교합니다. 서로 다른 모드의 결과를 합치거나 어느 모드가 우월하다고 주장하지 않습니다.

## 검증 범위

이 업데이트는 두 검수 모드의 통합 구현입니다. 합성 오류 실험은 탐색적 평가이며 경계 점수가 실제 라벨 오류를 보장하지 않습니다. 공개 참조 마스크는 절대적인 임상 정답이 아닙니다. 실제 GPU 전체 실행, 의료 전문가 검수, 성능 향상 및 임상 효과는 결과 로그로 별도로 확인해야 합니다. 기존 테스트셋 재사용은 탐색적 비교입니다. 미실행 수치를 실험 결과로 제시하지 않습니다.

자세한 실행법: [Research](docs/research.md), [Review](docs/review.md), [Fine-tune](docs/finetune.md).

## 추가 실험: Oracle label pilot (2026-11-29)

사람 검수와 별개의 통제된 라벨 보정 파일럿입니다. 기준 모델의 TTA 엔트로피로 검수 대상을 먼저 정한 뒤, A는 예측 마스크, B는 해당 공개 참조 마스크로 학습합니다. 동일한 영상·시작 가중치·학습 조건으로 비교하며 기존 테스트셋 재사용은 탐색적 평가입니다. 참조 마스크와 B 라벨의 일치도는 정의상 자명하며 실제 사용자 검수 효과가 아닙니다.

- 합성 데이터 CPU 스모크 테스트: 실행 및 결과 ZIP 생성 확인.
- 실제 Kvasir-SEG GPU oracle 비교: 미실행.
- 실제 사람 검수 및 검수 라벨 GPU 재학습 효과: 미검증.

[실행 방법 및 해석 범위](docs/oracle.md). 실제 결과를 얻기 전에는 성능 향상 수치를 주장하지 않습니다.
