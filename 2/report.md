# Verčių iteracijos ataskaita (RL ND 2)

Šioje ataskaitoje pateikiami „FrozenLake-v1“ aplinkos sprendimo rezultatai naudojant verčių iteracijos (angl. *Value Iteration*) algoritmą.

## Aplinkos aprašymas

Naudojama **FrozenLake-v1** aplinka su šiais parametrais:
- **Dydis:** 4x4 (16 būsenų)
- **Tipas:** Deterministinė (`is_slippery=False`)
- **Tikslas:** Pasiekti būseną 15 (G), vengiant duobių (H).

Žemėlapis:
```
S F F F
F H F H
F F F H
H F F G
```
Kur:
- **S** (Start): Pradinė būsena (0)
- **F** (Frozen): Saugi ledo būsena
- **H** (Hole): Duobė (baigiamoji būsena su 0 atlygiu)
- **G** (Goal): Tikslas (baigiamoji būsena su 1 atlygiu)

## Algoritmo parametrai

- **Nuolaidos koeficientas ($\gamma$):** 0.99
- **Konvergencijos tikslas ($\theta$):** 1e-8
- **Pradinės vertės:** Visi nuliai

## Verčių iteracijos eiga

Algoritmas konvergavo per 7 iteracijas. Didžiausias pokytis (delta) kiekviename žingsnyje:

| Iteracija | Delta | Pastabos |
| :--- | :--- | :--- |
| 1 | 1.000000 | Pirmas žingsnis, vertė pasiekia būseną šalia tikslo. |
| 2 | 0.990000 | Atlygis propaguojasi vienu žingsniu toliau. |
| 3 | 0.980100 | $0.99^2$ |
| 4 | 0.970299 | $0.99^3$ |
| 5 | 0.960596 | $0.99^4$ |
| 6 | 0.950990 | $0.99^5$ (pasiekiama pradinė būsena) |
| 7 | 0.000000 | Vertės stabilizavosi, konvergencija pasiekta. |

## Optimali politika

Gauta optimali politika (veiksmai: 0 = kairėn, 1 = žemyn, 2 = dešinėn, 3 = aukštyn):

```
[[1 2 1 0]
 [1 0 1 0]
 [2 1 1 0]
 [0 2 2 0]]
```

### Politikos analizė:
- Iš būsenos 0 (viršuje kairėje) rekomenduojama eiti **žemyn** (1).
- Einant pagal šią politiką, agentas sėkmingai aplenkia duobes ir pasiekia tikslą trumpiausiu keliu:
  `0 -> 4 -> 8 -> 9 -> 13 -> 14 -> 15 (Tikslas)`.

## Išvados

1. **Konvergencija:** Deterministinėje aplinkoje verčių iteracija veikia labai greitai. Delta mažėja pagal nuolaidos koeficientą $\gamma$, kol pasiekiama visos būsenos.
2. **Tikslas:** Agentas išmoko optimalią strategiją, kuri garantuoja tikslo pasiekimą su maksimaliu galimu atlygiu (nuolaidotu pagal atstumą).
3. **Stabilumas:** Kadangi aplinka nėra slidi, politika yra aiški ir nesikeičia pasiekus stabilumą.
