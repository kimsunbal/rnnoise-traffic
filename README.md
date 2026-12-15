# rnnoise-traffic

xiph [RNNoise](https://github.com/xiph/rnnoise) 의 공개 사전학습 모델을 한국어 음성과 국내 교통 소음(주행음·경적·사이렌)으로 파인튜닝해, 교통 소음 속에서도 발화 구간을 잘 잡는 음성 검출(VAD)·노이즈 제거 모델을 만드는 저장소다.
학부 「인공지능 종합 설계」 과제를 원본 AI Hub 데이터로 다시 재현했다.

## 결과

KsponSpeech 평가 발화 299개(29.85분)에 AI Hub 도시 소리 교통소음 검증 분할을 SNR 0·5·10·20 dB 로 섞어 프레임 단위(10 ms)로 평가했다. 학습 1회, 단일 평가 결과다.

| 모델 | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---:|---:|---:|---:|
| **RNNoise 파인튜닝 (이 저장소)** | **0.918** | **0.933** | **0.947** | **0.969** |
| RNNoise 사전학습 (`rnnoise10Ga_12`) | 0.895 | 0.907 | 0.917 | 0.929 |
| Silero VAD 6.3 | 0.887 | 0.913 | 0.924 | 0.936 |
| FireRedVAD Stream-VAD | 0.864 | 0.896 | 0.912 | 0.929 |
| WebRTC VAD | 0.623 | 0.698 | 0.762 | 0.864 |

프레임 ROC-AUC. 오검출률 5% 에서의 검출률과 경적·사이렌이 섞인 발화만 본 결과는 `results/vad_compare.md`.

## 학습 설정

| 항목 | 값 |
|---|---|
| rnnoise | xiph/rnnoise main `70f1d25` (배경·전경 소음을 나눠 받는 `dump_features` 는 2024-08 이후 main 에만 있다) |
| 음성 | AI Hub 「한국어 음성」 KsponSpeech_01 (16 kHz pcm → 48 kHz) |
| 배경 소음 | AI Hub 「도시 소리 데이터」 교통소음: 차량주행음 500, 이륜차주행음 500, 비행기 200, 기차 200 |
| 전경 소음 | 같은 데이터: 차량경적 500, 이륜차경적 500, 차량사이렌 500 |
| 시퀀스 | 200,000 (`dump_features ... <count>`) |
| 학습 | `--initial-checkpoint rnnoise10Ga_12.pth --epochs 10 --batch-size 256 --lr 0.001 --lr-decay 0.0002` |
| 덤프 | `dump_rnnoise_weights.py --quantize rnnoise_10.pth rnnoise_c` |

원래 과제는 배치 64, 학습률 5e-4 였다. 배치 64 는 GRU 순차 계산에 묶여 GPU 를 거의 쓰지 못해(10 에폭 65분), 배치를 256 으로 키우고(29분) 업데이트 수가 1/4 로 줄어든 만큼 학습률은 √4 배, 스텝당 감쇠는 4배로 맞췄다.
원래 설정으로 돌리려면 `BATCH=64 LR=0.0005 LR_DECAY=0.00005 ./run-train.sh`.

도시 소리 데이터의 wav 는 샘플레이트(44.1/48/32/22.05 kHz)·채널·비트 수가 섞여 있어 ffmpeg concat 으로 이으면 길이부터 틀어진다. 그래서 파일마다 디코딩해서 이었다(`tools/prep_data.py`).

## 구성

| 경로 | 내용 |
|---|---|
| `run-aihub-download.sh` | AI Hub 원본 다운로드·압축 해제 → `$AIHUB_DATA_ROOT/{123-kspon,585-noise}` |
| `run-train.sh` | 데이터 준비 → 특징 추출 → 학습 → 양자화·빌드 → 평가. 단계별로 이어서 돈다 |
| `tools/prep_data.py` | 음성·소음을 48 kHz raw PCM 으로 |
| `tools/build.sh` | autotools 없이 gcc 로 `librnnoise.so.0.4.1`·`dump_features` 빌드 |
| `tools/eval_vad.py` | 교통 소음 혼합 신호에서 모델별 VAD·노이즈 제거 비교 |
| `tools/plot_figures.py` | 평가 결과 그림(SNR 별 성능, 발화 예시) |
| `tools/aihub/download-keys.sh` | AI Hub 파일 키 단위 다운로드 |
| `third_party/rnnoise` | xiph/rnnoise submodule |
| `third_party/FireRedVAD` | 비교용 FireRedVAD submodule |
| `results/` | 평가 결과 |

데이터(`data/`), 특징 파일·체크포인트(`work/`, 약 157 GB), 빌드 결과(`build/`)는 저장소에 넣지 않는다.

## 실행

```bash
git clone --recurse-submodules https://github.com/kimsunbal/rnnoise-traffic.git
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python torch numpy tqdm scipy soundfile matplotlib silero-vad webrtcvad-wheels
TMP="$(git rev-parse --show-toplevel)/tmp" && mkdir -p "$TMP"
nohup setsid ./run-aihub-download.sh >> "$TMP/run-aihub-download.out" 2>&1 < /dev/null &
nohup setsid ./run-train.sh >> "$TMP/run-train.out" 2>&1 < /dev/null &
tail -f tmp/run-train.out
```

- AI Hub 에서 「한국어 음성」과 「도시 소리 데이터」 이용 승인을 받고, `.env` 에 `AIHUB_API_KEY` 를 둔다.
- AI Hub 다운로드 도구 `aihubshell` 은 재배포하지 않는다. AI Hub 「API 다운로드」 안내에서 받아 `tools/aihub/aihubshell` 에 둔다.
- 데이터 위치는 `AIHUB_DATA_ROOT`(기본 `/mnt/data/aihub`)로 바꾼다.
- FireRedVAD 비교에는 Stream-VAD 가중치가 필요하다. 받은 위치를 `FIRERED_MODEL` 로 준다.
- `run-train.sh` 는 다운로드가 끝나길 기다렸다가 시작하고, 끝나면 `tmp/train.done`(실패 시 `tmp/train.failed`)을 남긴다.

## 라이선스와 데이터

- 외부 코드는 submodule 이나 패키지로만 가져오고 저장소에 복사하지 않는다: xiph/rnnoise (BSD-3-Clause), FireRedVAD (Apache-2.0), silero-vad (MIT), webrtcvad-wheels (MIT).
- 학습·평가 데이터는 AI Hub 의 「한국어 음성」과 「도시 소리 데이터」다. AI Hub 이용 약관상 데이터와 그 가공물(48 kHz PCM, 특징 파일, 학습한 가중치)은 재배포하지 않으며, 이 저장소에는 코드와 평가 수치만 있다.
- 이 연구는 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 「한국어 음성」, 「도시 소리 데이터」를 활용했다. 데이터는 AI Hub(aihub.or.kr)에서 받을 수 있다.
