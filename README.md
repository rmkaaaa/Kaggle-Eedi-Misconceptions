# Eedi · Mining Misconceptions in Mathematics

[Data / Данные](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/data)

Can similar wrong answers retrieve the underlying mathematical misconception?

Можно ли по похожим неверным ответам определить причину ошибки?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · MAP@25 0.361343

Each question belongs to one split. We compare word and character TF-IDF against the catalog and labeled examples. Each known distractor has one relevant ID, so MAP@25 equals mean reciprocal rank truncated at 25. The public test contains only three questions.

Все ответы на один вопрос остаются в одной части выборки. Сравниваются поиск по описаниям и поиск по размеченным примерам с помощью слов и фрагментов слов. На каждый размеченный ответ приходится один верный ID, поэтому MAP@25 равна среднему обратному рангу с отсечением после 25-й позиции. В открытом тесте всего три вопроса.

| Validation / Валидация | MAP@25 |
| --- | ---: |
| frequency | 0.030514 |
| subject_word_catalog | 0.081632 |
| subject_word_neighbors | 0.208658 |
| subject_word_sharp | 0.209312 |
| subject_char_catalog | 0.091610 |
| subject_char_neighbors | 0.206895 |
| subject_char_sharp | 0.212233 |
| topic_word_catalog | 0.107944 |
| topic_word_neighbors | 0.297732 |
| topic_word_sharp | 0.304717 |
| topic_char_catalog | 0.150731 |
| topic_char_neighbors | 0.277483 |
| topic_char_sharp | 0.306376 |
| question_word_catalog | 0.090725 |
| question_word_neighbors | 0.264980 |
| question_word_sharp | 0.262099 |
| question_char_catalog | 0.120784 |
| question_char_neighbors | 0.265211 |
| question_char_sharp | 0.287315 |
| wrong_word_catalog | 0.041334 |
| wrong_word_neighbors | 0.084806 |
| wrong_word_sharp | 0.079328 |
| wrong_char_catalog | 0.045419 |
| wrong_char_neighbors | 0.126872 |
| wrong_char_sharp | 0.128433 |
| answers_word_catalog | 0.046112 |
| answers_word_neighbors | 0.106372 |
| answers_word_sharp | 0.100294 |
| answers_char_catalog | 0.044818 |
| answers_char_neighbors | 0.137498 |
| answers_char_sharp | 0.136746 |
| context_word_catalog | 0.127305 |
| context_word_neighbors | 0.318648 |
| context_word_sharp | 0.324901 |
| context_char_catalog | 0.160281 |
| context_char_neighbors | 0.297200 |
| context_char_sharp | 0.323339 |
| pair_word_catalog | 0.109885 |
| pair_word_neighbors | 0.277657 |
| pair_word_sharp | 0.270862 |
| pair_char_catalog | 0.145344 |
| pair_char_neighbors | 0.276596 |
| pair_char_sharp | 0.292144 |
| full_word_catalog | 0.164925 |
| full_word_neighbors | 0.323321 |
| full_word_sharp | 0.331095 |
| full_char_catalog | 0.188255 |
| full_char_neighbors | 0.288332 |
| full_char_sharp | 0.333762 |
| mix_1_1_1 | 0.354341 |
| mix_1_1_0 | 0.337850 |
| mix_1_0_1 | 0.357423 |
| mix_0_1_1 | 0.337864 |
| mix_2_1_1 | 0.353770 |
| mix_1_2_1 | 0.348814 |
| mix_1_1_2 | 0.356452 |
| mix_3_1_1 | 0.320046 |
| mix_1_3_1 | 0.343056 |
| mix_1_1_3 | 0.354009 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
