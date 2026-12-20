# Изменения в коде OCC за 6–20 декабря 2026 года

[Обзор](../README.md) · [Протоколы экспериментов](experiment-index.md)

В этой истории сохранены исходные публикации и авторство. Часть кода попала в Git
крупными наборами. Чтобы проследить развитие решений, 20 декабря добавили отдельную
линию истории с восстановленными группами файлов. При объединении сохранили
как старые коммиты, так и изменения из рабочей копии стенда памяти.

У групп с пометкой `Reconstructed source` дата автора взята из последнего сохранения
файла в соответствующей группе. Время регистрации этих коммитов в Git отражает
фактический импорт 20 декабря. По этой хронологии можно прослеживать изменения
в исходниках. Для дат выполнения и оценки моделей нужны журналы экспериментов.
Промежуточные группы файлов могут зависеть от кода, который появился в следующих группах.

| Декабрь | Что менялось | Файлов |
|---:|---|---:|
| [6](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/9392f9bcd9b93fff4bb5152f61be04a57023ef4f) | Вариант памяти с тремя слоями при половинном бюджете | 4 |
| [9](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/20d027183d2958e7b7486d6916845405513d10dd) | Дистилляция на полном корпусе и прямое сравнение | 6 |
| [10](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/3ae2f57cbb6f283ea008676fb62a8eb6cbf46653) | Гибридные варианты WRR и слоёв с задержкой | 5 |
| [11](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/fcf22e0fc08f254b6dc1a261f1e45cb218e04af6) | Рекуррентные ячейки и арифметические проверки | 27 |
| [12](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/1c1e990462fc82f94aa31d2c06dbb4b3c0bcd61c) | Совместное обучение Loop, упаковка весов и кэш | 388 |
| [13](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/9fcf8489f8e24a5f0a9cd78bde8747383b9a78fb) | Сравнение моделей и выбор глубины для запроса | 36 |
| [14](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/142550557d01ebb99e7ed1f537c6caeef29d212c) | Низкий ранг, общие состояния и глубина | 114 |
| [15](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/79c80bcd1599e25a135e8e00ea563c95c0e9866d) | Обучение с переменной глубиной | 3 |
| [16](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/7f58068003796bdfdc2a72ef1251d4784b53d896) | Candidate B и обучение при полной глубине | 43 |
| [17](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/aac0602dcaede7ad8c912f36a4842bc6c47f06b3) | Перенос ранга в пределах одного бюджета | 16 |
| [20](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/commit/1e8e9f3af9f5c4b041c9d1fab01d33a7aa5596f2) | Проверки чувствительности к точности GGUF | 25 |

Содержимое 663 файлов в десяти группах совпадает с соответствующими объектами в
[снимке кода](https://github.com/Master-Star-Field/Qwen3DeltaNetDistill/tree/496f5813cf900279db543ddabb6958c484bc9420).
Вариант `stack3_half` поступил отдельно из исходной рабочей копии.
Размер модели и форму состояния проверяют [автотесты](../tests/test_memory_budget.py).
