# Rozpoznawanie cech i detekcja twarzy
W całym zadaniu, w celu trenowania i testowania modeli, należy korzystać ze środowiska PyTorch wraz z całym jego ekosystemem narzędzi wspomagających, do których należą na przykład torchvision, PyTorch Lightning, TorchMetrics, itp.

Na ocenę maksymalnie 4 należy wytrenować i przetestować dwa modele oparte o splotowe sieci neuronowe, które będą w stanie  sprawdzać obecność wybranych dwóch atrybutów (jeden model dla jednego atrybutu) osób  widocznych na zdjęciach. Trening modelu powinien odbywać się z wykorzystaniem zbioru CelebA dostępnego w bibliotece torchvision.

## Wymagania:

- Zbiór CelebA zawiera zdjęcia twarzy wraz z dodatkowymi informacjami, wśród których jest 40 atrybutów opisujących cechy widocznej na zdjęciu osoby (na przykład jest to informacja o płci, o tym czy ktoś nosi okulary, jest łysy, itp.). Jednym z atrybutów, które należy uwzględnić jest płeć (atrybut Male), a drugi może być wybrany przez osoby realizujące zadanie.
- Zbiór CelebA ma zdefiniowany podział na zbiory treningowy, walidacyjny oraz testowy i należy z tego podziału korzystać.
- Trenując modele należy w przypadku jednego z nich samodzielnie zaprojektować architekturę sieci, a w przypadku drugiego należy zastosować transfer learning oraz fine tuning (należy więc wybrać istniejący, najlepiej pretrenowany, model i zaadaptować go do swoich potrzeb).
- Podczas treningu należy zadbać o to, aby model się nie przeuczył wykorzystując procedurę early stopping opartą o zbiór walidacyjny.
- Testowanie modeli powinno odbyć się na trzy sposoby:
    - Wykorzystując zbiór testowy zbioru CelebA.
    - Wykorzystując zbiór WIDERFace dostępny w torchvision. W tym celu należy wybrać 100 obrazów z części treningowej tego zbioru, na których jest od 3 do 5 twarzy odpowiedniej jakości (zbiór WIDERFace zawiera bardzo zróżnicowany zestaw twarzy). Na szczęście zbiór ten oprócz informacji gdzie znajduje się twarz (bounding box) zawiera również dodatkowe informacje pozwalające zautomatyzować taką filtrację. Ponieważ jednak zbiór ten jednak nie posiada informacji o atrybutach zbioru CelebA konieczne będzie samodzielne tej informacji do tych 100 wybranych obrazów (dobrze jest więc, wybierając drugi atrybut, wybrać taki który będzie łatwy do weryfikacji).
    - Wykorzystując udostępniony z zadaniem program, który dokonuje detekcji twarzy na obrazie z kamery wideo. Tu weryfikacja będzie jedynie wizualna, należy na obrazie nałożyć informację o obecności lub nie rozważanych atrybutów przy każdej wykrytej twarzy. Korzystanie z programu wymaga zainstalowania bibliotek OpenCV, scikit-learn i scikit-image. Do wykrywania twarzy wykorzystuje on, wcześniej wytrenowany i zapisany w pliku XML, detektor kaskadowy (nie jest to splotowa sieć neuronowa).

## Wskazówki:

- Jeśli zbiór jest za duży i trenowanie modelu trwa za długo (szczególnie przy braku dostępu do kart GPU) można rozsądnie ograniczyć liczbę przypadków treningowych lub walidacyjnych. Rozwiązaniem mogą być też dostępne, darmowe rozwiązania chmurowe.
- W przypadku niektórych atrybutów uzyskany zbiór treningowy może być niezbalansowany (jedna klasa będzie przeważała liczebnie nad drugą). W tym przypadku należy walczyć z niezbalansowaniem bądź to przez powielanie przypadków klasy mniej licznej lub stosowanie odpowiednich wag w funkcji celu nauki.
- W przypadku wykorzystania istniejącego modelu (transfer learning), w szczególności gdy nie trenujemy go w całości,  należy pamiętać, że pretrenowany model był stworzony przy pewnych założeniach dotyczących jego wejścia (rozmiar obrazu, normalizacja, itp.). Należy wówczas zadbać, aby podawane dane spełniały te założenia.
- Ponieważ wytrenowane modele będą testowane w różnych warunkach (nie tylko na zbiorze testowym pochodzącym z tego samego rozkładu co dane treningowe), gdzie obrazy mogą mieć trochę inną charakterystykę, warto rozważyć racjonalną augmentację obrazów podczas treningu.
- Przydatne linki:
    - [Transfer learning for computer vision](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

## Na ocenę 5 

należy, wykorzystując zbiór WIDERFace, dodatkowo wytrenować własny detektor twarzy. Następnie należy zastąpić detektor kaskadowy, w programie analizującym obraz z kamery wideo, tym detektorem opartym o splotową sieć neuronową (będzie to oczywiście wymagało wczytania w tym programie wcześniej wytrenowanego i zapisanego modelu).

Wymagania:

- Nie ma obowiązku tworzenia własnej architektury modelu detekcji twarzy, można zaadaptować architekturę wybranego modelu detekcji obiektów dostępnego w torchvision (są one dostępne bez pretrenowanych wag) lub w literaturze.
- Zbiór WIDERFace ma zdefiniowany podział na zbiory treningowy, walidacyjny oraz testowy. Niestety zbiór testowy nie zawiera oznaczeń. Można wykorzystać wzór walidacyjny jako testowy, a zbiór treningowy podzielić na treningowy i walidacyjny.
- Ze względu na zróżnicowaną jakość twarzy dostępnych w zbiorze WIDERFace można rozważyć rozsądne ich odfiltrowanie.
- Podczas treningu należy zadbać o to, aby model się nie przeuczył wykorzystując procedurę early stopping opartą o zbiór walidacyjny.
- Testowanie wytrenowanego modelu odbywać się będzie wizualnie z wykorzystaniem programu analizującego obraz z kamery.

## Wskazówki:

- Jeśli zbiór jest za duży i trenowanie modelu trwa za długo (szczególnie przy braku dostępu do kart GPU) można rozsądnie ograniczyć liczbę przypadków treningowych lub walidacyjnych. Rozwiązaniem mogą być też dostępne, darmowe rozwiązania chmurowe.
- Przydatne linki:
    - [Torchvision object detection finetuning](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html)


## Raport

Raport powinien składać się z 5 stron (dla części na ocenę 4) lub 7 stron (2 dodatkowe strony dla części na na ocenę 5). Powinien on zawierać na kolejnych stronach:

- Opis architektury i sposobu trenowania modelu samodzielnie zaprojektowanego modelu (czytelna lecz zwarta prezentacja architektury modelu wraz z uzasadnieniem wyboru takiego, a nie innego modelu, opis przebiegu uczenia zawierający informacje o metodzie uczenia, funkcji celu, zapobieganiu przeuczenia oraz  wykres ze zmianami wartości funkcji celu na zbiorach treningowym i walidacyjnym, jeśli była wykorzystana opis użytej augmentacji, informacje o ewentualnym niezbalansowaniu danych sposobach radzenia sobie z tym problemem).
- Opis istniejącego modelu wykorzystanego wraz z mechanizmami transfer learning oraz fine tuning (jak w poprzednim punkcie, przy czym w tym wypadku należy opisać również jak zaadaptowano model do rozważanego zadania i jakich dodatkowych zabiegów w przypadku przetwarzanych danych to wymagało)
- Wyniki testów obu modeli dla danych testowych dostępnych w zbiorze CelebA (podsumowanie wyników w postaci macierzy pomyłek oraz przykładów dobrze i źle sklasyfikowanych obiektów, omówienie wyników).
- Wyniki testów obu model dla danych testowych  przygotowanych z wykorzystaniem zbioru WIDERFace (opis przygotowania zbioru testowego oraz podsumowanie wyników jak w poprzednim punkcie, omówienie wyników).
- Wyniki testów obu model w udostępnionym programie testowym (przykładowe wyniki dla różnych warunków akwizycji, omówienie wyników).
- Opis modelu i sposobu jego trenowania dla zadania detekcji twarzy (czytelna lecz zwarta prezentacja architektury modelu wraz z opisem jak zaadaptowano model do rozważanego zadania i jakich dodatkowych zabiegów w przypadku przetwarzanych danych to wymagało, opis wyboru danych treningowych i walidacyjnych, opis przebiegu uczenia zawierający informacje o metodzie uczenia, funkcji celu, zapobieganiu przeuczenia oraz  wykres ze zmianami wartości funkcji celu na zbiorach treningowym i walidacyjnym, jeśli była wykorzystana opis użytej augmentacj).
- Wyniki działania modelu detekcji twarzy w udostępnionym programie testowym (przykładowe wyniki umożliwiające ocenę działania detektora dla różnych warunków akwizycji i porównanie go z detektorem kaskadowym, omówienie wyników).

Jako wynik prac należy przesłać dwa pliki:

report.pdf - raport opisujący wyniki eksperymentów zgodnie z opisanymi powyżej wytycznymi (5 lub 7 stron)
source.zip - program użyty do przeprowadzenia eksperymentów (tylko kod źródłowy)
