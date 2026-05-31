# Kursinio projekto ataskaita: Sustiprintas mokymasis (RL)
# Course Project Report: Reinforcement Learning

**Studentas:** [Jūsų Inicialai]
**Data:** 2026-05-16

---

## 1. Pirmoji užduotis: Vertės iteracija (Value Iteration)

### 1.1. Užduoties aprašymas
Šioje užduotyje tikslas buvo pritaikyti dinaminio programavimo metodą – **Vertės iteraciją (Value Iteration)** – siekiant rasti optimalią elgseną (politiką) „FrozenLake“ aplinkoje.

### 1.2. Aplinkos paruošimas
Naudojama `gymnasium` (OpenAI Gym įpėdinė) biblioteka ir „FrozenLake-v1“ aplinka:
- **Tinklelis:** 4x4.
- **Tikslas:** Agentas turi nueiti nuo pradžios taško (S) iki tikslo (G), vengdamas duobių (H) ant užšalusio ežero (F).
- **Konfigūracija:** `is_slippery=False` (deterministinė aplinka). Tai užtikrina, kad agento veiksmas visada duoda numatytą rezultatą, kas yra svarbu pradiniam algoritmo testavimui.

### 1.3. Algoritmo realizacija
Vertės iteracija skaičiuoja kiekvienos būsenos vertę remdamasis Bellman lygtimis:
1. **Inicijavimas:** Visos būsenos pradedamos nuo 0.
2. **Iteracinis atnaujinimas:** Kiekvienai būsenai apskaičiuojamos visų galimų veiksmų Q reikšmės:
   $$Q(s, a) = \sum_{s', r} p(s', r | s, a) [r + \gamma V(s')]$$
3. **Konvergencija:** Procesas kartojamas, kol maksimalus vertės pokytis ($\Delta$) tampa mažesnis už nustatytą slenkstį ($\theta = 10^{-8}$).
4. **Optimali politika:** Galiausiai iš gautų verčių sudaroma politika pasirenkant veiksmą, suteikiantį didžiausią vertę.

### 1.4. Rezultatai (gamma = 0.99)

#### Vertės funkcija (Value Function):
Po konvergencijos gauta vertės funkcija parodo, kiek naudinga yra kiekviena būsena:
```
[[0.95099005 0.96059601 0.970299   0.96059601]
 [0.96059601 0.         0.9801     0.        ]
 [0.970299   0.9801     0.99       0.        ]
 [0.         0.99       1.         0.        ]]
```

#### Optimali politika (Optimal Policy):
Veiksmų indeksai (0: ←, 1: ↓, 2: →, 3: ↑):
```
[[1 2 1 0]
 [1 0 1 0]
 [2 1 1 0]
 [0 2 2 0]]
```

#### Politika simboliais:
Vizualus agento judėjimo planas:
```
↓ → ↓ ←
↓ ← ↓ ←
→ ↓ ↓ ←
← → → ←
```

### 1.5. Eksperimentavimas su diskonto koeficientu (gamma)
Eksperimento metu vertinta, kaip keičiasi būsenų vertės priklausomai nuo `gamma` (ateities apdovanojimų vertinimo):

| Gamma | Vidutinė būsenos vertė | Įžvalga |
|-------|-----------------------|---------|
| 0.5   | 0.1855                | Agentas vertina tik labai artimus apdovanojimus. |
| 0.9   | 0.5273                | Vidutinis balansas tarp greito tikslo pasiekimo ir ilgalaikės naudos. |
| 0.99  | 0.6696                | Agentas maksimaliai orientuotas į galutinį tikslą (rekomenduojama). |

### 1.6. Išvados
Vertės iteracijos algoritmas sėkmingai rado trumpiausią ir saugiausią kelią iki tikslo. Deterministinėje aplinkoje agentas išmoko tiksliai naviguoti aplink duobes, o `gamma` parametras parodė tiesioginę įtaką bendram būsenų „patrauklumui“.
