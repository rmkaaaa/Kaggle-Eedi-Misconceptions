import pandas as pd


def validate(frame, sample, allowed):
    if not frame.columns.equals(sample.columns) or not frame.iloc[:, 0].equals(sample.iloc[:, 0]):
        raise ValueError('Unexpected keys or columns')
    for entry in frame.MisconceptionId:
        ids = str(entry).split()
        if len(ids) != 25 or len(set(ids)) != 25 or not set(ids) <= allowed:
            raise ValueError('Expected 25 distinct catalog IDs')


if __name__ == '__main__':
    result = pd.read_csv('output/submission.csv')
    catalog = pd.read_csv('data/misconception_mapping.csv')
    validate(result, pd.read_csv('data/sample_submission.csv'), set(catalog.MisconceptionId.astype(str)))
    print(len(result), 'rankings verified')
