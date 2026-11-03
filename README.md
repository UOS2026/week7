# AI Lab Week 7 — DCGAN (CelebA 64×64, FID)

## 제출본

**[`submission/AILAB_w7_2021440014_김명준.ipynb`](submission/AILAB_w7_2021440014_김명준.ipynb)**: 실행 결과와 Results Report가 모두 들어 있는 최종 제출 노트북이다. 과제 원본 형식을 그대로 따르며, FINAL FID EVALUATION 셀은 수정하지 않았고 모든 학습이 끝난 뒤 한 번만 실행했다.

| | |
|---|---|
| 모델 | 과제 고정 DCGAN: Generator 3,576,704개, Discriminator 2,765,696개 파라미터 (구조 변경 없음, pretrained 가중치 없음) |
| 설정 (Validation으로 선택) | Adam lr 2e-4, β=(0.5, 0.999), batch 128, 200 epoch, BCE loss + N(0, 0.02) 초기화, iteration마다 G 2회 업데이트, 좌우 반전, R1 penalty γ 0.03, G 가중치 EMA 0.9999, BN 통계 재추정, Validation FID 최저 epoch 선택 |
| 선택된 Generator | epoch 195 / 200의 EMA G, **Validation FID 11.75** (마지막 epoch 11.92) |
| **Final FID** | **11.82** (11.8177, FINAL FID EVALUATION 셀, 1회 실행) |
| 평가 표본에 따른 흔들림 | 같은 G를 FINAL 참조 밖의 실제 얼굴 5,000장 5세트로 재면 11.55–12.49 (평균 12.02). 실제 vs 실제 바닥값 5.59 |
| 노트북 기본 설정 | Validation FID 49.27 (5 epoch) |
| 학습 | UBAI RTX 3090 1장, 노트북 전체 3시간 53분 |

설정은 Validation 전용 sweep 8단계, 52회 실행(A10 32회 + RTX 3090 20회)으로 골랐다. Validation FID는 FINAL 셀의 실제 이미지 5,000장과 겹치지 않는 다른 실제 얼굴 5,000장과 별도 noise로 잰다. sweep은 노트북을 FINAL FID 셀 직전까지만 실행했다. 단계별 결과와 요인별 비교는 보고서 §3에 있다.

| 요인 | 결과 (EMA G의 Validation FID) |
|---|---|
| G 업데이트 횟수 (25 epoch) | 1회 22.83 → **2회 18.73** → 3회 18.52 |
| G 가중치 EMA (G 2회, 25 epoch) | 없음 28.95 → 0.999 18.73 → **0.9999 17.17** |
| R1 γ (100 epoch, 최저) | 0 15.55, **0.03 12.98**, 0.1 13.09, 0.3 13.67 |
| 학습 길이 (R1 0.03) | 100 epoch 12.98 → **200 epoch 11.65** |
| 좌우 반전 (100 epoch, 최저 / 마지막) | 없음 16.92 / 17.26 → **있음 15.55 / 16.08** |
| 나빠진 것 | LSGAN (붕괴), lr 감소, TTUR, lr 1e-4, DiffAugment 3종, R1과 함께 G lr 4e-4 |

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `AILAB_w7_v2.ipynb` | 교수님 원본 과제 노트북 (수정 없음, `main`과 같음) |
| `submission/` | **최종 제출본** 노트북 (`final/AILAB_w7_executed.ipynb`에 Results Report만 채운 것)과 `DCGAN_final.pth` |
| `final/` | UBAI 최종 실행 결과: 실행된 노트북, `DCGAN_final.pth` (성적 확정까지 보관), epoch·iteration별 기록 `w7_history.json`, Slurm 로그 (`logs/`: 최종 실행, FID 잡음 분석) |
| `AILAB_w7_template.ipynb`, `scripts/cells/` | 구현 코드 (Generator, Discriminator, 목적 함수, 학습 루프, 하이퍼파라미터, GPU 데이터 캐시, 계층별 shape 확인, Validation FID, 분석 셀)와 보고서 원본(`report.md`), 팀원 셀(`team.md`) |
| `scripts/build_template.js` | 원본 노트북에 구현 셀을 넣어 template을 만든다. 교수님 코드 셀이 바뀌지 않았는지 검사한다 |
| `scripts/finalize.js` | 실행된 노트북에 팀원 셀과 보고서만 넣는다 |
| `scripts/sweep.py`, `sweep.sbatch`, `configs_*.json` | Validation 전용 sweep (FINAL FID 셀 직전에서 멈춤) |
| `scripts/final.sbatch` | 최종 실행 (노트북 전체를 한 번 실행) |
| `scripts/fid_noise.py`, `fidnoise.sbatch` | 최종 실행 뒤의 사후 분석: FINAL 참조 밖 실제 이미지 부분집합으로 잰 FID의 흔들림 (선택에는 쓰지 않음) |
| `scripts/fid_dtype_check.py`, `fidcheck.sbatch` | Inception float32와 float64 계산의 FID 차이 확인 |
| `sweep_ubai/results/` | sweep 52회의 epoch별 loss, D 출력, Validation FID 기록 |
| `sweep_ubai/runs/` | sweep 52회와 smoke 실행에서 실행된 노트북 (FINAL FID 셀 전까지) |

CelebA 이미지(`dataset/`)는 올리지 않았다.
