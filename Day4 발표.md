# Day 4 발표: 한 token은 다른 token을 얼마나 참고할까

## `scaled_dot_product_attention` 구현에서 판단한 두 가지

---

# 1. 계산 흐름과 shape

![계산 4단계: 1 점수 queries @ keys^T (B, T, T), 2 가리기 mask를 -inf로 (B, T, T), 3 비율 softmax(÷√D) 각 행의 합 1 (B, T, T), 4 가중합 weights @ values (B, T, D)](docs/day4_flow.png)

## 마지막 두 축(T, D)만 쓰므로 (B, H, T, D)도 그대로 통과 → Day 5에서 재사용

---

# 2. 손으로 따라간 예제

## token 3개, 차원 2개

![① 입력 x, ② 점수 ÷ √2, ③ softmax 비율 표. t2 행: 점수 0.71, 0.71, 1.41이 비율 0.25, 0.25, 0.50이 된다](docs/day4_example.png)

## t2: 자기 점수(1.41)가 가장 커도 비율은 0.50, 나머지 둘이 0.25씩 가져감

## 모든 행의 합 = 1.00 → softmax 축이 맞다는 확인

---

# 3. 판단 1: 가릴 칸의 값은 0이 아닌 -∞

![앞 token 점수가 -2일 때 가릴 칸에 0을 넣으면 미래를 88% 참고해서 틀리고, -∞를 넣으면 미래를 0% 참고해서 맞다](docs/day4_mask.png)

## 구현한 함수로 직접 확인

![구현한 함수의 attention weight 4×4 행렬. mask가 없으면 모든 칸에 값이 있고, causal mask를 적용하면 오른쪽 위 삼각형이 0이며 첫 행은 1, 0, 0, 0이다](docs/day4_weights.png)

## 대각선(자기 자신)은 가리지 않아서 한 행이 전부 -∞가 되지 않고, `nan`도 없음

## 첫 행은 `[1, 0, 0, 0]`: 첫 token은 자기 자신에게 100%

---

# 4. 판단 2: 점수를 √D로 나누는 이유

![점수 [1, 2]는 27%와 73%로 나뉘지만, 점수 [10, 20]은 0.005%와 99.995%로 한쪽이 거의 100%가 된다](docs/day4_scale.png)

## 한쪽이 거의 100%면 점수를 조금 바꿔도 비율이 그대로라서 학습이 멈춤

## 코드에서는

![head_dim = keys.shape[-1] 로 마지막 차원을 읽고, torch.softmax(attn_scores / head_dim ** 0.5, dim=-1) 로 나눈 뒤 softmax를 한다](docs/day4_code.png)

## multi-head에서는 `D = head_dim`이 자동으로 들어감

---

# 5. 검증과 Day 5 재사용

![검증 결과: 테스트 10/10 통과, PyTorch 공식 attention과의 최대 차이 4e-07 이하(0.0000004, 천만 분의 4), Day 5에서 같은 함수를 그대로 호출](docs/day4_verify.png)

## 가장 강한 검증: 뒤쪽 token을 바꿔도 앞쪽 출력은 그대로
