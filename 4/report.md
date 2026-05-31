# SARSA Taxi-v3 Analize (RL ND 4)

Eksperimento metu buvo lyginami du epsilon mazejimo greiciai Taxi-v3 aplinkoje.

## Parametrai
- Alpha: 0.1
- Gamma: 0.9
- Epsilon pradzioje: 1.0

## Rezultatai
- **Agresyvus mazejimas (0.4):** Agentas labai greitai nustoja tyrineti, todel neismoksta optimalaus kelio ir lieka ties neigiamais atlygiais.
- **Laipsniskas mazejimas (0.99):** Agentas turi daugiau laiko tyrineti, todel sekmingai ismoksta paimti ir pristatyti keleivi, pasiekdamas teigiamus atlygius.

## Isvados
Taxi-v3 aplinkoje tyrinejimas (exploration) yra kritiskas, nes atlygio struktura yra reta (sparse). Per greitas epsilon mazejimas sukelia ankstyva konvergencija i neoptimalia politika.