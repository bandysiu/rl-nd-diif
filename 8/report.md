# Multi-Armed Bandit Analize (RL ND 8)

Eksperimento metu buvo lyginamos dvi populiarios tyrinejimo strategijos Multi-Armed Bandit problemoje: **Epsilon-Greedy** ir **UCB (Upper Confidence Bound)**.

## Parametrai
- Svirtys (Arms): 10
- Žingsniai (Steps): 1000
- Atlygio pasiskirstymas: Normalusis (vidurkiai parinkti atsitiktinai is N(0,1))
- Epsilon: 0.1
- UCB konstanta (c): 2.0

## Rezultatai
- **Epsilon-Greedy (0.1):** Agentas 10%% laiko skiria tyrinejimui. Tai leidzia rasti geriausia svirti, tačiau net ir ja radus, agentas vis tiek 10%% laiko bando atsitiktines svirtis, todėl vidutinis atlygis niekada nepasiekia teorinio maksimumo.
- **UCB (c=2.0):** UCB strategija yra protingesnė, nes tyrinejima grindzia neapibrežtumu. Pradzioje UCB tiria visas svirtis, tačiau laikui bėgant vis dazniau renkasi geriausia, o tyrinejima mazina. Tai leidzia pasiekti aukstesni vidutini atlygi nei Epsilon-Greedy.

## Isvados
Multi-Armed Bandit kontekste UCB dazniausiai pasižymi geresniais rezultatais nei paprastas Epsilon-Greedy, nes UCB tyrineja efektyviau - tikrina tas svirtis, apie kurias turi maziausiai informacijos arba kurios potencialiai gali būti geriausios. Epsilon-Greedy tyrineja aklai, kas ilgainiui tampa neefektyvu.