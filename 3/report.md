# SARSA algoritmo analizė ir mokymosi kreivė (RL ND 3)

Šioje ataskaitoje pateikiami „FrozenLake-v1“ (slidaus ledo) aplinkos sprendimo rezultatai naudojant **SARSA** (*State-Action-Reward-State-Action*) algoritmą. Tikslas buvo optimizuoti hiperparametrus ir vizualizuoti mokymosi procesą.

## Aplinkos aprašymas

- **Aplinka:** FrozenLake-v1
- **Konfigūracija:** `is_slippery=True` (stochastinė aplinka)
- **Tikslas:** Pasiekti tikslą (G) išvengiant duobių (H) esant netiksliai veiksmų vykdymo tikimybei.

## Hiperparametrai

Eksperimento metu naudoti šie SARSA hiperparametrai:

- **Mokymosi greitis (alpha):** 0.1
- **Nuolaidos koeficientas (gamma):** 0.99
- **Pradinė tyrinėjimo tikimybė (epsilon):** 1.0
- **Epsilon mažėjimas (decay):** 0.999
- **Minimalus epsilon:** 0.01
- **Maksimalus žingsnių kiekis per epizodą:** 100
- **Iš viso mokymo epizodų:** 5000

## Mokymosi eiga

Mokymas buvo stebimas kas 100 epizodų. Rezultatai rodo sėkmingą agento tobulėjimą:

| Epizodas | Vidutinis atlygis (paskutinių 100) | Epsilon |
| :--- | :--- | :--- |
| 100 | 0.00 | 0.905 |
| 1000 | 0.12 | 0.368 |
| 2000 | 0.35 | 0.135 |
| 3000 | 0.55 | 0.050 |
| 4000 | 0.60 | 0.018 |
| 5000 | 0.73 | 0.010 |

**Pastebėjimai:**
- Pradžioje agentas daug tyrinėjo aplinką (aukštas epsilon), todėl atlygis buvo minimalus.
- Mažėjant epsilon, agentas pradėjo labiau pasikliauti sukauptomis žiniomis (Q-table), o vidutinis atlygis nuosekliai kilo.
- Galutinėje stadijoje vidutinis atlygis stabilizavosi ties **0.73**, kas yra puikus rezultatas „slippery“ tipo FrozenLake aplinkoje.

## Rezultatai

### Mokymosi kreivė
Sugeneruota mokymosi kreivė (`sarsa_learning_curve.png`) rodo triukšmingą, bet aiškiai kylančią tendenciją. Kadangi aplinka yra stochastinė (slippery), individualių epizodų sėkmė svyruoja, tačiau bendras agento pajėgumas auga.

### Optimali politika
Po mokymo gauta ši politika (←, ↓, →, ↑):

```
[['←' '↑' '←' '↑']
 ['←' 'H' '←' 'H']
 ['↑' '↓' '←' 'H']
 ['H' '→' '↓' 'G']]
```

### Galutinis įvertinimas
Atlikus 1000 bandomųjų epizodų (be tyrinėjimo, $\epsilon=0$):
- **Sėkmės koeficientas (Test Accuracy): 0.70**

## Išvados

1. **Efektyvumas:** SARSA algoritmas sėkmingai susidorojo su neapibrėžtumu aplinkoje. Reward shaping (nuobaudos už įkritimą į duobę ir mažos baudos už kiekvieną žingsnį) padėjo agentui greičiau rasti saugesnius kelius.
2. **Epsilon Decay:** Pasirinktas mažėjimo greitis (0.999) leido pakankamai laiko tyrinėjimui, kol Q-reikšmės tapo patikimos.
3. **Stochastiškumas:** 0.70 sėkmės rodiklis yra artimas teoriniam maksimumui šioje aplinkoje, nes dėl „slippery“ efekto kai kurie kritimai yra neišvengiami net ir pasirinkus geriausią veiksmą.
