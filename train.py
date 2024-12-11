from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix
# %% Load questions | Загрузка вопросов
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
print(train.shape, test.shape)
# %% Read misconception catalog | Справочник ошибок
catalog = pd.read_csv('data/misconception_mapping.csv').set_index('MisconceptionId')
assert catalog.index.is_unique
print(len(catalog))
# %% Check question boundaries | Границы вопросов
assert train.QuestionId.is_unique and test.QuestionId.is_unique
assert not set(train.QuestionId)&set(test.QuestionId)
# %% Count missing annotations | Пропуски разметки
print(train.filter(regex='Misconception').isna().sum())
# %% Expand distractors | Разбор неверных ответов
def expand(data):
    rows = []
    for row in data.to_dict('records'):
        right = row['CorrectAnswer']
        for letter in 'ABCD':
            if letter != right:
                rows.append(dict(key=f"{row['QuestionId']}_{letter}", q=row['QuestionId'],
                    subject=row['SubjectName'], topic=row['ConstructName'], question=row['QuestionText'],
                    correct=row[f'Answer{right}Text'], wrong=row[f'Answer{letter}Text'],
                    label=row.get(f'Misconception{letter}Id')))
    return pd.DataFrame(rows)
queries = expand(test)
assert len(queries)==3*len(test)
# %% Keep known labels | Отбор размеченных ответов
data = expand(train).dropna(subset=['label']).copy()
data.label = data.label.astype(int)
assert data.label.isin(catalog.index).all()
print(len(data))
# %% Match template keys | Ключи шаблона
sample = pd.read_csv('data/sample_submission.csv')
assert queries.key.equals(sample.QuestionId_Answer)
# %% Reserve unseen questions | Контрольные вопросы
dev_ids, hold_ids = train_test_split(data.q.unique(), test_size=.2, random_state=19)
dev = data[data.q.isin(dev_ids)]
hold = data[data.q.isin(hold_ids)]
# %% Split model selection questions | Разбиение для выбора модели
fit_ids, val_ids = train_test_split(dev_ids,test_size=.2,random_state=20)
fit = dev[dev.q.isin(fit_ids)]
val = dev[dev.q.isin(val_ids)]
assert not set(fit.q)&set(val.q) and not set(dev.q)&set(hold.q)
print(len(fit),len(val),len(hold))
# %% Measure unseen labels | Новые ошибки
print('Unseen fraction', (~val.label.isin(fit.label)).mean())
# %% Check label frequency | Частоты ошибок
print(fit.label.value_counts().describe())
# %% Order candidates consistently | Сортировка кандидатов
def rank(scores):
    return catalog.index.to_numpy()[np.argsort(-scores,axis=1,kind='stable')[:,:25]]
# %% Compute MAP at 25 | Оценка MAP на 25 позициях
def points(rows, ordered):
    hit = ordered == rows.label.to_numpy()[:,None]
    return (hit/np.arange(1,26)).sum(axis=1)
def assess(name,s):
    log(name,points(val,rank(s)).mean())
# %% Test reciprocal ranks | Тест позиций
assert np.allclose(points(pd.DataFrame({'label':[0,24,25]}),np.tile(np.arange(25),(3,1))),[1,.04,0])
# %% Rank by popularity | Частотная модель
def prior(ref):
    return ref.label.value_counts().reindex(catalog.index,fill_value=0).to_numpy()
assess('frequency',np.tile(prior(fit),(len(val),1)))
# %% Build text views | Сборка текста
def text(rows,fields):
    return rows[fields.split()].fillna('').astype(str).agg(' '.join,axis=1)
# %% Index catalog and examples | Индекс ошибок и примеров
def matrices(ref,rows,fields,kind):
    vec = TfidfVectorizer(analyzer=kind,ngram_range=(1,2) if kind=='word' else (3,4),
                          sublinear_tf=True,dtype=np.float32)
    docs = pd.concat([catalog.MisconceptionName,text(ref,fields)])
    index = vec.fit_transform(docs)
    query = vec.transform(text(rows,fields))
    return query,index
# %% Map examples to labels | Матрица меток
def links(ref):
    ids = catalog.index.get_indexer(ref.label)
    return csr_matrix((np.ones(len(ids),dtype=np.float32),(np.arange(len(ids)),ids)),
                      shape=(len(ids),len(catalog)))
# %% Score descriptions and neighbors | Сходство описаний и примеров
def retrieve(ref,rows,fields,kind):
    q,idx = matrices(ref,rows,fields,kind)
    desc = (q@idx[:len(catalog)].T).toarray()
    sim = q@idx[len(catalog):].T
    assoc = links(ref)
    return desc, (sim.power(2)@assoc).toarray(), (sim.power(5)@assoc).toarray()
# %% Normalize within each query | Нормировка по запросу
def unit(a):
    return a/np.maximum(a.max(axis=1,keepdims=True),1e-8)
cache = {}
recipes = {}
# %% Register retrieval recipes | Настройка поиска
def trial(key,fields,kind):
    for i,m in enumerate(retrieve(fit,val,fields,kind)):
        name = key+['_catalog','_neighbors','_sharp'][i]
        cache[name] = unit(m)
        recipes[name] = fields,kind,i
# %% Index subject_word | Индекс — предмет, слова
trial('subject_word','subject','word')
# %% Compare subject_word retrieval scores | Сравнение методов — subject_word
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index subject_char | Индекс — предмет, символы
trial('subject_char','subject','char_wb')
# %% Compare subject_char retrieval scores | Сравнение методов — subject_char
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index topic_word | Индекс — тема, слова
trial('topic_word','topic','word')
# %% Compare topic_word retrieval scores | Сравнение методов — topic_word
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index topic_char | Индекс — тема, символы
trial('topic_char','topic','char_wb')
# %% Compare topic_char retrieval scores | Сравнение методов — topic_char
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index question_word | Индекс — вопрос, слова
trial('question_word','question','word')
# %% Compare question_word retrieval scores | Сравнение методов — question_word
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index question_char | Индекс — вопрос, символы
trial('question_char','question','char_wb')
# %% Compare question_char retrieval scores | Сравнение методов — question_char
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index wrong_word | Индекс — ошибка, слова
trial('wrong_word','wrong','word')
# %% Compare wrong_word retrieval scores | Сравнение методов — wrong_word
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index wrong_char | Индекс — ошибка, символы
trial('wrong_char','wrong','char_wb')
# %% Compare wrong_char retrieval scores | Сравнение методов — wrong_char
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index answers_word | Индекс — ответы, слова
trial('answers_word','correct wrong','word')
# %% Compare answers_word retrieval scores | Сравнение методов — answers_word
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index answers_char | Индекс — ответы, символы
trial('answers_char','correct wrong','char_wb')
# %% Compare answers_char retrieval scores | Сравнение методов — answers_char
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index context_word | Индекс — контекст, слова
trial('context_word','topic question','word')
# %% Compare context_word retrieval scores | Сравнение методов — context_word
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index context_char | Индекс — контекст, символы
trial('context_char','topic question','char_wb')
# %% Compare context_char retrieval scores | Сравнение методов — context_char
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index pair_word | Индекс — вопрос и ошибка, слова
trial('pair_word','question wrong','word')
# %% Compare pair_word retrieval scores | Сравнение методов — pair_word
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index pair_char | Индекс — вопрос и ошибка, символы
trial('pair_char','question wrong','char_wb')
# %% Compare pair_char retrieval scores | Сравнение методов — pair_char
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index full_word | Индекс — все поля, слова
trial('full_word','subject topic question correct wrong','word')
# %% Compare full_word retrieval scores | Сравнение методов — full_word
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Index full_char | Индекс — все поля, символы
trial('full_char','subject topic question correct wrong','char_wb')
# %% Compare full_char retrieval scores | Сравнение методов — full_char
for name in list(cache)[-3:]:
    assess(name,cache[name])
# %% Select a model per channel | Лидеры по каналам
leaders = [max((k for k in cache if k.endswith(s)),key=scores.get)
           for s in ['catalog','neighbors','sharp']]
print(leaders)
# %% Combine similarity channels | Комбинация каналов
mixes = {}
def blend(w):
    key = 'mix_'+'_'.join(map(str,w))
    mixes[key] = w
    assess(key,sum(v*cache[n] for v,n in zip(w,leaders)))
# %% Test channel weights (1, 1, 1) | Веса каналов (1, 1, 1)
blend((1, 1, 1))
# %% Test channel weights (1, 1, 0) | Веса каналов (1, 1, 0)
blend((1, 1, 0))
# %% Test channel weights (1, 0, 1) | Веса каналов (1, 0, 1)
blend((1, 0, 1))
# %% Test channel weights (0, 1, 1) | Веса каналов (0, 1, 1)
blend((0, 1, 1))
# %% Test channel weights (2, 1, 1) | Веса каналов (2, 1, 1)
blend((2, 1, 1))
# %% Test channel weights (1, 2, 1) | Веса каналов (1, 2, 1)
blend((1, 2, 1))
# %% Test channel weights (1, 1, 2) | Веса каналов (1, 1, 2)
blend((1, 1, 2))
# %% Test channel weights (3, 1, 1) | Веса каналов (3, 1, 1)
blend((3, 1, 1))
# %% Test channel weights (1, 3, 1) | Веса каналов (1, 3, 1)
blend((1, 3, 1))
# %% Test channel weights (1, 1, 3) | Веса каналов (1, 1, 3)
blend((1, 1, 3))
# %% Choose validation winner | Выбор по валидации
best = max(scores,key=scores.get)
print(best)
# %% Refit selected search | Повторное обучение поиска
def infer(ref,rows):
    if best=='frequency':
        return rank(np.tile(prior(ref),(len(rows),1)))
    items = zip(leaders,mixes[best]) if best in mixes else [(best,1)]
    result = 0
    for name,weight in items:
        if weight:
            fields,kind,i = recipes[name]
            result = result+weight*unit(retrieve(ref,rows,fields,kind)[i])
    return rank(result)
# %% Evaluate unseen questions | Контрольные вопросы
ordered = infer(dev,hold)
rr = points(hold,ordered)
log('holdout',rr.mean())
# %% Measure recall at 25 | Полнота на 25 позициях
print((rr>0).mean())
# %% Measure first choice accuracy | Точность первой позиции
print((rr==1).mean())
# %% Separate unseen misconceptions | Разбор новых ошибок
print(pd.Series(rr).groupby(hold.label.isin(dev.label).to_numpy()).mean())
# %% Retrieve test candidates | Поиск для теста
final = infer(data,queries)
# %% Check candidate diversity | Проверка уникальности
assert all(len(set(row))==25 for row in final)
# %% Save ordered candidates | Экспорт прогнозов
sample['MisconceptionId'] = [' '.join(map(str,row)) for row in final]
sample.to_csv(out/'submission.csv',index=False)
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
