# Kvasir-SEG polyp segmentation research

공개 내시경 용종 영상으로 기준 분할 모델, 오류 분석, 검수 우선순위, 사람 검수 및 라벨 변경 효과의 통제 비교를 연구하는 프로젝트입니다.

| Notebook | 역할 |
| --- | --- |
| [Research](notebooks/Kvasir_SEG_Research.ipynb) | 기준 모델, 실패 분석, 손실 변경, 불확실성 및 합성 오류 평가 |
| [Review](notebooks/Kvasir_SEG_Review_Colab.ipynb) | 기준 모델 재사용, 예측 검수 또는 독립 후보 라벨 검수, 사람 판단 기록 |
| [Fine-tune](notebooks/Kvasir_SEG_Reviewed_Label_Finetune.ipynb) | 동일 영상과 시작 조건에서 검수 전후 라벨의 A/B 비교 |
| [Oracle pilot](notebooks/Kvasir_Oracle_Label_Pilot.ipynb) | 엔트로피 상위 20%의 예측 라벨과 공개 참조 라벨을 이용한 독립 A/B 비교 |
| [Oracle replay A/B](notebooks/Kvasir_Oracle_Replay_AB.ipynb) | 기존 학습 데이터 80장과 선택된 분석 영상 20장을 함께 활용하는 후속 재학습 |

기준 모델에서 모델 개선 실험과 데이터 검수 실험이 분기됩니다. 손실 변경 모델은 검수 앱의 입력이 아닙니다. Review의 `prediction`은 TTA 평균 확률의 엔트로피 순위, `annotation`은 독립 후보 PNG와 모델 예측의 경계/불일치 점수 순위입니다. 각 모드는 별도 검수 세션을 사용합니다. 검수 결과 ZIP 한 개를 Fine-tune에 전달하여 동일 모드 내에서 비교합니다. 서로 다른 모드의 결과를 합치거나 어느 모드가 우월하다고 주장하지 않습니다.

## 검증 범위

이 업데이트는 두 검수 모드의 통합 구현입니다. 합성 오류 실험은 탐색적 평가이며 경계 점수가 실제 라벨 오류를 보장하지 않습니다. 공개 참조 마스크는 절대적인 임상 정답이 아닙니다. Oracle 및 Replay의 GPU 실행 요약은 아래에 별도 기록했습니다. 실제 사람 검수 기반 재학습 및 임상 효과는 미검증입니다. 기존 테스트셋 재사용은 탐색적 비교입니다. 미실행 수치를 실험 결과로 제시하지 않습니다.

자세한 실행법: [Research](docs/research.md), [Review](docs/review.md), [Fine-tune](docs/finetune.md).

## 추가 실험: Oracle 및 Replay A/B (2026-11-30 결과 정리)

Oracle은 실제 사람 검수가 아닌 공개 참조 마스크 기반 모의 라벨 보정입니다. 기준 모델의 TTA 엔트로피로 val_audit 상위 20장을 먼저 선정하고, A는 예측 마스크, B는 공개 참조 마스크를 사용합니다. 초기 실험에서 뚜렷한 개선을 확인하지 못해 기존 train 80장을 양쪽 조건에 동일하게 추가하는 Replay 후속 실험을 수행했습니다.

| 지표 | 기준 모델 | Oracle A | Oracle B | Replay A | Replay B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dice | 0.840598 | 0.844761 | 0.838884 | 0.845280 | 0.848752 |
| Boundary F1 | 0.488392 | 0.479584 | 0.477517 | 0.485167 | 0.485272 |

Replay B의 Dice는 기존 Oracle B 대비 약 +0.99%p, 시작 모델 대비 약 +0.82%p였습니다. Replay 내 B−A는 +0.003473 (짝지은 95% CI −0.005512~+0.012595)로 불확실합니다. Boundary F1은 시작 모델보다 낮았습니다. 기존 Oracle과 Replay의 업데이트 횟수(25회/125회)가 달라 Replay의 독립적 인과 효과는 입증되지 않았습니다.

- [Oracle 설계 및 실행 결과](docs/oracle.md)
- [Replay 설계 및 실행 결과](docs/replay.md)
- [Replay Colab 실행](https://colab.research.google.com/github/hiasince04/kvasir-polyp-segmentation/blob/main/notebooks/Kvasir_Oracle_Replay_AB.ipynb)
- [보고된 집계 수치 CSV](results/oracle_replay_summary.csv)

수치 출처: 사용자가 전달한 Colab research/CUDA 결과 요약. 원본 결과 ZIP, 이미지별 평가 파일 및 체크포인트는 이 저장소에 포함되지 않았으며 독립적으로 재실행·검증하지 않았습니다. 단일 시드 및 기존 테스트셋 재사용에 따른 탐색적 결과로 해석합니다. 사람 검수 효과와 임상 성능은 입증하지 않습니다.
