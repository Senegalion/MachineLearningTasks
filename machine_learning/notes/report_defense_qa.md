# Notatka do obrony raportu — pytania od prowadzącego

Szybka ściągawka do nauki na podstawie raportu ([report.tex](file:///home/bartek/studia/MachineLearningTasks/report/report.tex)) i kodu z repozytorium. Przy każdym pytaniu jest **krótka odpowiedź (do powiedzenia od razu)**, **konkrety/liczby** oraz **możliwe dopytania**.

---

## 1. Omówić *"centered ratings of the movie given by other user"* (Task 1 — kNN)

**Krótka odpowiedź:**
To dodatkowa cecha podobieństwa filmów (*rating-pattern similarity*, [collaborative.py](file:///home/bartek/studia/MachineLearningTasks/task_1/src/movie_knn/collaborative.py)). Każdy film reprezentujemy wektorem ocen wystawionych mu przez **innych** użytkowników, ale **wycentrowanych** względem średniej ocen danego użytkownika ($\tilde{r}_{m,v} = r_{m,v} - \bar{r}_v$). Podobieństwo dwóch filmów liczymy jako kosinus między takimi wektorami (**adjusted cosine**).

**Dlaczego każdy element tej nazwy ma znaczenie:**
- **Centered** ($r_{m,v} - \bar{r}_v$): usuwa *user bias* — jeden użytkownik daje średnio 4.5, a inny 2.5. Po wycentrowaniu wartość dodatnia oznacza „ocenił ten film powyżej swojej normy", a ujemna „poniżej swojej normy". Brakujące oceny dostają `0.0` (czyli neutralną średnią użytkownika).
- **Adjusted cosine:**
  $$\operatorname{sim}(i, j) = \frac{\sum_{v \neq u} (r_{i,v} - \bar{r}_v)(r_{j,v} - \bar{r}_v)}{\sqrt{\sum_{v \neq u} (r_{i,v} - \bar{r}_v)^2}\sqrt{\sum_{v \neq u} (r_{j,v} - \bar{r}_v)^2}}$$
  Następnie macierz jest standaryzowana (z-score po elementach poza przekątną), żeby była w tej samej skali co pozostałe cechy.
- **Given by *other* users** ($v \neq u$): przy predykcji dla użytkownika $u$ **wykluczamy jego własne oceny** z iloczynu skalarnego i norm (`dot - outer(own, own)`, `squared_norm - own**2`), aby uniknąć wycieku danych (*data leakage*).

**Ważny kontekst z raportu (możliwe dopytanie):**
- Jest to sygnał **kolaboracyjny** (korzysta z ocen innych ludzi, nie tylko metadanych TMDB), więc naruszał zasady Task 1 (gdzie kNN miał być czysto *content-based*). Zauważyliśmy to po wysłaniu i w Tabeli 1 dodaliśmy zgodny z zasadami wariant `knn-tmdb-only` (accuracy **0.4059** vs **0.4296** z tą cechą).

---

## 2. Omówić wybór wag w mierze podobieństwa filmów (Task 1 — kNN)

**Krótka odpowiedź:**
Końcowe podobieństwo filmów to średnia ważona ze standaryzowanych (z-score) macierzy podobieństwa poszczególnych cech:
$$\operatorname{sim}(i, j) = \frac{\sum_f w_f \, \tilde{S}_f(i, j)}{\sum_f w_f}$$
Wagi $w_f$ (wspólne dla wszystkich użytkowników) były uczone algorytmem **coordinate ascent** (wspinaczka po współrzędnych) po dyskretnej siatce $\{0, 0.5, 1, 2, 4\}$ ([model.py](file:///home/bartek/studia/MachineLearningTasks/task_1/src/movie_knn/model.py)).

**Jak dokładnie działał dobór:**
- **Standaryzacja przed ważeniem:** każda z 17 macierzy podobieństwa (16 cech TMDB + `rating_pattern`) jest najpierw standaryzowana z-score'em po elementach poza przekątną, żeby cechy o różnych rozkładach (Jaccard, równość 0/1, TF-IDF cosine, cechy numeryczne) były porównywalne.
- **Coordinate ascent:** startujemy od samych jedynek (`w = [1, 1, ..., 1]`), a następnie wykonujemy do **3 przejść** po wszystkich cechach. Dla każdej cechy testujemy po kolei wartości $\{0, 0.5, 1, 2, 4\}$ i przyjmujemy zmianę, jeśli poprawia średni wynik walidacji **leave-one-out (LOO)** po wszystkich użytkownikach (z wczesnym zatrzymaniem, gdy pełne przejście nic nie poprawi).
- **Funkcja celu:** $\text{accuracy} - 0.01 \cdot \text{MAE}$ (MAE rozstrzyga remisy), dodatkowo wygładzona średnią kroczącą po 3 sąsiednich wartościach $k$, żeby nie wybierać przypadkowego „szczęśliwego" $k$.

**Co wyszło i dlaczego wagi globalne, a nie per-user:**
- Z 17 cech niezerową wagę utrzymały tylko **3**:
  - `rating_pattern`: **$w = 4$** (najsilniejszy sygnał),
  - `log vote_count`: **$w = 0.5$**,
  - `overview` (TF-IDF): **$w = 0.5$**,
  - pozostałe 14 cech TMDB dostało **$w = 0$**.
- Porównanie wariantów (Tabela 1):
  - `knn-equal-weights`: **0.4096** — szum ze słabych cech zagłusza dobre cechy.
  - `knn-global-weights`: **0.4296** — najlepszy wynik.
  - `knn-per-user-weights`: **0.4224** — gorzej niż globalne, bo uczenie 17 wag osobno na ~90 ocenach jednego użytkownika powoduje **overfitting**.

---

## 3. Jakie były *"missing values"* w drzewie decyzyjnym? (Task 2 — Decision Tree)

**Krótka odpowiedź:**
W raporcie napisaliśmy, że brakujące wartości numeryczne uzupełniano medianą danej cechy ([features.py](file:///home/bartek/studia/MachineLearningTasks/task_2/src/movie_dt/features.py)). W praktyce w naszych 200 filmach z TMDB braki dotyczyły **wyłącznie 3 cech finansowych**, gdzie TMDB wpisywało **`0`** dla nieznanych danych (głównie starsze lub europejskie filmy).

**Dokładne liczby w zbiorze (200 filmów):**
- `budget`: **6 filmów** miało `0` (*The Third Man*, *Three Colors: Red*, *Harvey*, *Rebecca*, *Persona*, *M*) → zastąpione medianą **9 500 000**.
- `revenue`: **5 filmów** miało `0` (*Harvey*, *Arsenic and Old Lace*, *Rebecca*, *The Killing*, *The Celebration*) → zastąpione medianą **50 312 025**.
- `revenue_budget_ratio`: **9 filmów** (wymaga `budget > 0` i `revenue > 0`; $6 + 5 - 2 = 9$, bo *Harvey* i *Rebecca* nie miały obu) → zastąpione medianą **5.21**.
- Pozostałe 4 cechy numeryczne (`year`, `runtime`, `vote_average`, `vote_count`): **0 braków**.
- Cechy zbiorowe (`genres`, `directors`, `cast`): **0 braków** (a przy kodowaniu one-hot pusty zbiór dawałby po prostu same zera).

**Dlaczego mediana, a nie średnia?**
Rozkłady budżetu, przychodu i ich ilorazu są silnie prawoskośne (kilka blockbusterów zawyża średnią), a mediana jest odporna na wartości odstające (*outliers*).

---

## 4. Omówić warunki w węzłach z Figure 1 (Task 2 — Decision Tree)

**Krótka odpowiedź:**
Figure 1 ([tree.png](file:///home/bartek/studia/MachineLearningTasks/report/figures/tree.png)) przedstawia binarne drzewo CART dla **użytkownika 19** (`max_depth = 2`, `min_samples_split = 32`, `min_samples_leaf = 16`, `min_impurity_decrease = 1e-4`), uczone na jego $n = 90$ filmach. Każdy węzeł testuje warunek osiowy $x_j \le t$ (gdzie $t$ to środek między sąsiednimi posortowanymi wartościami cechy), wybrany tak, by maksymalizować spadek nieczystości Giniego $\Delta G$.

**Analiza krok po kroku:**
1. **Korzeń:** `runtime <= 134` ($n = 90$, rozkład ocen `0:1, 1:4, 2:10, 3:19, 4:10, 5:46`, $G = 0.6674$, $\Delta G = 0.0379$).
   - Dzieli filmy na krótsze/standardowe ($\le 134$ min → lewa gałąź `yes`, $n = 64$) i długie ($> 134$ min → prawa gałąź `no`, $n = 26$).
   - Intuicja: użytkownik 19 wyraźnie bardziej lubi krótsze filmy (61% piątek po lewej vs tylko 27% piątek po prawej).
2. **Prawy liść (`no`, `runtime > 134`):** predykcja **`rating = 3`** ($n = 26$, rozkład `0:1, 1:2, 2:4, 3:10, 4:2, 5:7`).
   - **Dlaczego dalej się nie podzielił?** Bo $n = 26 < \texttt{min\_samples\_split} = 32$ (ponadto przy `min_samples_leaf = 16` nie da się podzielić 26 próbek na dwa liście po min. 16).
3. **Lewy węzeł (`yes`, `runtime <= 134`):** `vote_average <= 7.97` ($n = 64$, rozkład `1:2, 2:6, 3:9, 4:8, 5:39`, $G = 0.5835$, $\Delta G = 0.0351$).
   - **Lewy liść (`yes`):** `rating = 5` ($n = 42$, piątek: 21/42 = **50%**, $G = 0.6689$).
   - **Prawy liść (`no`):** `rating = 5` ($n = 22$, piątek: 18/22 = **82%**, $G = 0.3182$).

**Kluczowe spostrzeżenie (bardzo prawdopodobne dopytanie!):**
- **Oba liście pod `vote_average <= 7.97` przewidują tę samą ocenę (`rating = 5`)!**
- **Dlaczego drzewo w ogóle zrobiło ten podział?** Bo CART optymalizuje **spadek indeksu Giniego ($\Delta G$)** (czystość rozkładu klas), a nie bezpośrednio accuracy. Wydzielenie bardzo czystej podgrupy wysoko ocenianych filmów (82% piątek, $G = 0.3182$) obniżyło ważonego Giniego o $\Delta G = 0.0351 > 10^{-4}$, mimo że klasa większościowa w obu liściach pozostała taka sama. To dobrze tłumaczy, dlaczego w Tabeli 2 płytszy *decision stump* (`max_depth = 1`) uzyskał wyższe accuracy niż `max_depth = 2`.

---

## 5. Omówić metody z Table 2 (Task 2 — Decision Tree)

**Krótka odpowiedź:**
Table 2 porównuje **7 reprezentatywnych konfiguracji tego samego algorytmu CART** (z po-submissionowego grid searchu 150 konfiguracji w 5-fold CV, przy `min_impurity_decrease = 1e-4`), różniących się siłą **regularyzacji struktury drzewa** (`max_depth`, `min_samples_split`, `min_samples_leaf`).

**Omówienie kolejnych wierszy (od najsilniejszej regularyzacji do najsilniejszego overfittingu):**
1. **Best post-submission (stump)** (`Depth=1, Split=4–48, Leaf=2`) — **Acc 0.3986**, MAE 1.0639: „pniak decyzyjny" (tylko 1 podział w korzeniu). Najlepszy wynik, bo przy ~72 filmach treningowych na użytkownika (w 5-fold CV) i 626 cechach (w tym rzadkie one-hot reżyserów/aktorów) głębsze podziały uczą się szumu.
2. **Heavy leaf regularization** (`Depth=2, Split=48, Leaf=24`) — **Acc 0.3955**, MAE 1.0750: pozwala na głębokość 2, ale wymaga aż 48 próbek do podziału i 24 w liściu — niemal równie dobre jak stump, bo w praktyce blokuje większość podziałów na 2. poziomie.
3. **Larger split threshold** (`Depth=2, Split=48, Leaf=16`) — **Acc 0.3858**, MAE 1.0886: poluzowanie `min_leaf` z 24 do 16 obniża accuracy o ~1 pp.
4. **Submitted model** (`Depth=2, Split=32, Leaf=16`) — **Acc 0.3790**, MAE 1.0944: wysłany model — niższy próg podziału (32) dopuszcza więcej podziałów na poziomie 2 (jak w Figure 1), co lekko zwiększa wariancję.
5. **Deeper, same leaf constraint** (`Depth=3, Split=32, Leaf=16`) — **Acc 0.3771**, MAE 1.0989: zwiększenie `max_depth` do 3 przy `min_leaf = 16` zmienia niewiele, bo ograniczenie liścia i tak hamuje wzrost drzewa przy 72 próbkach.
6. **Forest-like single tree** (`Depth=4, Split=8, Leaf=4`) — **Acc 0.3547**, MAE 1.1605: hiperparametry pojedynczego drzewa z naszego Random Forest. Solo ma dużą wariancję i wyraźnie przeucza (−4.4 pp względem stumpa), natomiast w lesie (40 drzew) uśrednianie zbija wariancję i podnosi wynik aż do **0.4145**.
7. **Deepest (strong overfitting)** (`Depth=6, Split=8, Leaf=4`) — **Acc 0.3397**, MAE 1.1989: najgłębsze drzewo, silne przeuczenie (spadek prawie o 6 pp względem najlepszego).

**Główny wniosek:** Przy małej liczbie próbek na użytkownika (72 w foldzie) i dużej liczbie cech (626) pojedyncze drzewo ma wysoką wariancję — im silniejsza regularyzacja (płytsze drzewo, większe liście), tym lepsza generalizacja.

---

## 6. Co daje jednoczesny dobór $n$ i $\lambda$ w collaborative filtering? (Task 4 — Matrix Factorization)

**Krótka odpowiedź:**
Parametry $n$ (wymiar cech ukrytych) i $\lambda$ (siła regularyzacji $L_2$) **silnie ze sobą oddziałują** i wspólnie kontrolują kompromis **bias–variance**. Dobierając je **jednocześnie** (na siatce 2D, Tabela 5), szukamy właściwej równowagi między pojemnością modelu a karą za złożoność — czego nie da się zrobić niezależnie, bo optymalne $\lambda$ zależy od $n$ (i odwrotnie).

**Co robi każdy z parametrów (i jak się uzupełniają):**
- **$n$ (liczba cech ukrytych)** = **pojemność strukturalna** modelu ($f(x^m, p^r) = p_0^r + \sum_{i=1}^n p_i^r x_i^m$). Za małe $n$ daje *underfitting* (model nie opisze różnorodnych gustów), za duże $n$ daje *overfitting* (model zapamiętuje szum).
- **$\lambda$ (regularyzacja $L_2$)** = **ciągłe ograniczanie efektywnej pojemności** przez karę $\frac{\lambda}{2}(\sum (p_i^r)^2 + \sum (x_i^m)^2)$. Ściąga parametry ku zeru, redukując wariancję kosztem większego obciążenia (biasu).

**Co konkretnie pokazuje nasza siatka 2D (Tabela 5):**
- **Dla małych/średnich $n$ ($n \le 8$):** pojemność jest niewielka, więc regularyzacja nie jest potrzebna — najlepsze jest $\lambda = 0$ (globalne maksimum: **$n = 8, \lambda = 0 \to 0.396$**), a większe $\lambda$ tylko pogarsza wynik (underfitting).
- **Dla dużych $n$ ($n = 15, 20, 50$):** przy $\lambda = 0$ następuje ostry overfitting (dla $n = 50$ accuracy spada aż do **0.281**). Podniesienie $\lambda$ ratuje model: przy $n = 50$ i $\lambda = 5$ wynik wraca z **0.281** do **0.373**, a przy $n = 15$ optimum przesuwa się na $\lambda = 3$ (**0.392**).
- **Zbyt duże $\lambda$ ($\lambda = 30$):** „zeruje" cechy ukryte niezależnie od $n$ — wszystkie wiersze zbiegają do ~**0.328** (model redukuje się prawie do samego nieuregularyzowanego biasu użytkownika $p_0^r$).
- **Wniosek praktyczny:** Gdybyśmy stroili $n$ osobno przy złym $\lambda$ (albo $\lambda$ przy ustalonym $n = 50$), moglibyśmy ominąć globalne optimum ($n = 8, \lambda = 0$, wynik 0.396) i całą stabilną „półkę" najlepszych ustawień ($n \in \{8, 10, 12\}, \lambda \in [0, 3]$ z wynikami 0.386–0.396).
