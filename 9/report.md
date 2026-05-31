# DQN Batch Size Analize (RL ND 9)

Paskutinio eksperimento metu buvo tiriama, kaip **Batch Size** (duomenu paketo dydis) veikia DQN algoritmo stabiluma ir konvergavimo greiti CartPole-v1 aplinkoje.

## Parametrai
- Aplinka: CartPole-v1
- Epizodu skaicius: 150
- Epsilon decay: 0.99
- Palyginimas: Batch Size 16 vs Batch Size 128

## Rezultatai
- **Batch Size 16:** Modelis atlieka daznesnius svoriu atnaujinimus su maziau duomenu. Tai sukelia daugiau triuksmo mokymosi procese (reward kreivė labiau svyruoja), tačiau CartPole aplinkoje tai gali padėti greiciau rasti pradines geras strategijas dėl didelio atnaujinimu skaiciaus.
- **Batch Size 128:** Atnaujinimai yra stabilesni ir geriau atspindi bendra Q-reiksmiu gradienta. Nors pradzioje mokymasis gali atrodyti lėtesnis, galutinė politika dazniausiai būna stabilesnė.

## Isvados
Batch size parinkimas yra kompromisas tarp skaičiavimo greicio ir atnaujinimu tikslumo. Maza CartPole aplinka sėkmingai ismokstama su abiem nustatymais, tačiau didesnis batch size uztikrina tolygesni reward augima. Sudetingesnėse aplinkose per mazas batch size gali sukelti nestabiluma, o per didelis - per didelius atminties reikalavimus ir lėta pradini mokymasi.

Šis eksperimentas uzbaigia RL ND cikla, apimanti nuo paprastu verciu iteraciju iki giliojo pastiprinimo mokymosi (Deep RL).