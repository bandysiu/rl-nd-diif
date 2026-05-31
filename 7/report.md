# PPO CartPole-v1 Analize (RL ND 7)

Eksperimento metu buvo tiriama, kaip PPO (Proximal Policy Optimization) algoritmo mokymosi greitis (learning rate) veikia mokymosi stabiluma ir rezultatus.

## Parametrai
- Aplinka: CartPole-v1
- Algoritmas: PPO (Stable Baselines3)
- Is viso laiko žingsniu (timesteps): 10,000
- Palyginimas: LR=0.0003 (standard) vs LR=0.01 (high)

## Rezultatai
- **LR = 0.0003:** Agentas mokosi nuosekliai ir stabiliai. Reward kreivė rodo pastovu kilimą, kol pasiekiamas maksimalus stabilumas. PPO klipavimo mechanizmas (clip range) uztikrina, kad atnaujinimai nebūtu per dideli.
- **LR = 0.01:** Mokymasis yra zymiai agresyvesnis. Nors agentas gali greitai pasiekti aukstus rezultatus, kreivė yra triuksmingesnė ir yra rizika, kad politika taps nestabili dėl per dideliu gradientu zingsniu, nepaisant PPO apsaugos mechanizmu.

## Isvados
PPO yra vienas is stabiliausiu RL algoritmu dėl savo prigimties (Objective Function su clipping). Tačiau net ir PPO reikalauja tinkamo mokymosi greicio parinkimo. Standartinis 0.0003 dazniausiai yra saugiausias pasirinkimas, uztikrinantis tolygu konvergavima be dideliu svyravimu.