# DQN CartPole-v1 Analize (RL ND 5)

Eksperimento metu buvo lyginama, kaip epsilon mazejimo greitis (epsilon decay) veikia Deep Q-Network (DQN) mokymosi efektyvuma CartPole-v1 aplinkoje.

## Parametrai
- Aplinka: CartPole-v1 (tikslas - islaikyti stulpa vertikalu)
- Modelis: Paprastas DQN su dviem pasleptais sluoksniais (po 64 neuronus)
- Optimizatorius: Adam (LR=0.001)
- Batch size: 64

## Rezultatai
- **Greitas mazejimas (0.95):** Agentas greitai pereina prie ismoktos politikos. Rezultatai rodo, kad CartPole aplinkoje tai leidzia greitai pasiekti stabilu 200+ atlygi, nes pati aplinka nera labai sudetinga.
- **Laipsniskas mazejimas (0.995):** Agentas ilgai tirineja aplinka (exploration). Po 100 epizodu atlygis vis dar svyruoja apie 70-100, nes epsilon vis dar yra pakankamai aukstas.

## Isvados
CartPole-v1 aplinkoje agresyvesnis epsilon mazejimas pasiteisino labiau trumpuoju laikotarpiu (100 epizodu). Tai rodo, kad paprastose aplinkose per ilgas tirinejimas gali suletinti mokymosi progresą. Tačiau sudetingesnese aplinkose (kaip Taxi ar FrozenLake Slippery) letas mazejimas yra butinas norint rasti optimalu sprendima.