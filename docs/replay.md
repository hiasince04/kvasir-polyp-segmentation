# Oracle Replay A/B — 기존 학습 데이터를 활용한 후속 재학습

[노트북](../notebooks/Kvasir_Oracle_Replay_AB.ipynb) · [Colab에서 실행](https://colab.research.google.com/github/hiasince04/kvasir-polyp-segmentation/blob/main/notebooks/Kvasir_Oracle_Replay_AB.ipynb) · [초기 Oracle 실험](oracle.md)

## 연구 질문

선택된 어려운 사례 20장만으로 추가 학습한 초기 Oracle에서는 참조 라벨 조건의 뚜렷한 개선이 관찰되지 않았습니다. 기존 학습 데이터에 대한 성능 유지 가능성을 고려하여 train 데이터 80장을 추가하는 Replay 방식을 탐색합니다. 파국적 망각이 원인이었다는 사실을 입증한 것은 아닙니다.

## 설계 및 재현

| 설정 | A | B |
| --- | --- | --- |
| 시작 가중치 | 동일 baseline_best.pt | 동일 baseline_best.pt |
| 기존 train 80장 | 공개 참조 마스크 | 공개 참조 마스크 |
| val_audit 상위 20장 | TTA 예측 마스크 | 공개 참조 마스크 |
| 학습 이미지 | 100장 | 동일 100장 |
| Epoch / Batch | 5 / 4 | 5 / 4 |
| 예정 업데이트 | 125 | 125 |

- TTA 엔트로피 순위에서 참조 열람 전에 val_audit 상위 20%를 결정합니다. 기존 train 80장은 고정 seed 2340 (2026+314)로 비복원 추출합니다.
- AdamW, backbone LR 5e-5, classifier LR 1e-4, weight decay 1e-4, BCE와 soft Dice 각 0.5, FP32를 사용합니다. BatchNorm 이동 통계를 고정하며 affine 가중치까지 동결하는 것은 아닙니다.
- 시드 2026, 동일 증강과 순서, 동일 시작 상태를 사용합니다. 두 조건의 실제 배치 ID·입력 이미지·valid tensor 해시 및 epoch별 데이터 커버리지를 검사합니다.
- 학습 ID 및 유사 이미지 그룹이 val_select 및 test와 겹치지 않는지 검사합니다. 기존 test 100장을 동일하게 평가합니다. 그룹 단위 paired bootstrap 2,000회로 95% 구간을 계산합니다.

## 보고된 GPU 결과

Profile: research | Device: cuda | Replay: 80 | Selected: 20 | Changed: 20. Test n=100, groups=100.

| 지표 | 시작 모델 | Replay A | Replay B | B−A | Paired 95% CI | 해석 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Dice | 0.840598 | 0.845280 | 0.848752 | +0.003473 | [-0.005512, 0.012595] | inconclusive |
| Boundary F1 | 0.488392 | 0.485167 | 0.485272 | +0.000105 | [-0.020259, 0.020863] | inconclusive |

| 지표 | 기준 모델 | Oracle A | Oracle B | Replay A | Replay B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dice | 0.840598 | 0.844761 | 0.838884 | 0.845280 | 0.848752 |
| Boundary F1 | 0.488392 | 0.479584 | 0.477517 | 0.485167 | 0.485272 |

Replay B Dice는 초기 Oracle B보다 약 +0.99%p, 시작 모델보다 약 +0.82%p 높았습니다. 다만 두 비교는 기술적 비교이며, 시작 모델은 학습량이 일치하는 A/B 조건이 아닙니다. Replay B의 Boundary F1은 초기 Oracle B보다 높지만 시작 모델보다 낮습니다. Replay 내 B−A의 두 신뢰구간은 0을 포함하며, 차이의 절댓값도 파일럿 기준 0.01 미만입니다.

## 해석의 한계

- 초기 Oracle 25회와 Replay 125회의 학습 업데이트가 달라 Replay만의 인과적 효과를 분리할 수 없습니다. 업데이트 횟수를 맞춘 별도 비교와 여러 시드, 독립 테스트셋에서의 검증이 필요합니다.
- 단일 시드 탐색적 비교이며 이미 사용한 테스트 분할을 재사용했습니다. Bootstrap은 학습된 모델에 조건부인 표본 불확실성만 반영합니다.
- 공개 참조 마스크는 임상적 절대 정답이 아닙니다. 선택 사례에서 B의 참조 마스크와의 일치는 정의상 자명합니다. 실제 사람 검수 효과나 임상 성능은 입증하지 않습니다.

## 결과 출처 및 재실행

2026-11-30 사용자 제공 Colab 출력 요약을 옮겨 기록했습니다. 보고된 결과 ZIP 경로는 `/content/polyp_audit/runs/research_2a636a7b4cdb/oracle_replay_2a636a7b4cdb_5249ea105193.zip` 입니다. 이 경로는 사용자의 Colab 런타임 경로이며 저장소의 다운로드 링크가 아닙니다. 원본 ZIP 및 가중치, 개별 이미지 결과는 제공되지 않아 별도 검증하지 않았습니다.

GPU 런타임에서 노트북 전체 실행 후 생성되는 결과 ZIP의 `RESULTS.md`, `protocol.json`, `training_manifest.csv`, `matched_schedule.json`, `training_history.csv`, `test_comparison.csv` 등을 확인하십시오. 저장소의 [요약 CSV](../results/oracle_replay_summary.csv)는 사용자 보고값을 전사한 자료이며 원본 실행 CSV가 아닙니다.
