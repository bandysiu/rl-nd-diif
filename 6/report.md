# REINFORCE (Policy Gradient) CartPole-v1 Analize (RL ND 6)

Eksperimento metu buvo tiriama, kaip mokymosi greitis (learning rate) veikia REINFORCE algoritmo stabiluma ir greiti CartPole-v1 aplinkoje.

## Parametrai
- Aplinka: CartPole-v1
- Algoritmas: REINFORCE (Policy Gradient)
- Sluoksniu dydis: 128 (ReLU)
- Discount factor (gamma): 0.99
- Epizodu skaicius: 300

## Rezultatai
- **LR = 0.01:** Agentas mokosi labai greitai ir pasiekia maksimalu atlygi (500) per maziau nei 100 epizodu. Tačiau kreive yra triuksminga, nes aukstas mokymosi greitis sukelia didelius svyravimus politikoje.
- **LR = 0.001:** Mokymasis vyksta zymiai lėciau ir stabiliau. Po 300 epizodu agentas vis dar mokosi ir lėtai kyla link optimalaus rezultato.

## Isvados
REINFORCE algoritmas yra labai jautrus mokymosi greiciui. 0.01 yra geras pasirinkimas CartPole aplinkai norint greito rezultato, tačiau sudetingesnėse aplinkose tai galėtu sukelti nestabiluma. Reward normalization (returns - mean / std) buvo panaudotas norint sumazinti gradientu dispersija ir pagreitinti konvergencija.