"""Load, validate, and summarize mathematics-course data."""

import pandas as pd

NUMERIC_COLUMNS = [
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
    'absences', 'G1', 'G2', 'G3',
]
QUANT = ['G3', 'absences', 'age']
CATEGORIES = {
    'studytime': {1: '<2', 2: '2-5', 3: '5-10', 4: '>10'},
    'Medu': {0: 'None', 1: 'Primary', 2: 'Grades 5-9',
             3: 'Secondary', 4: 'Higher'},
    'Fedu': {0: 'None', 1: 'Primary', 2: 'Grades 5-9',
             3: 'Secondary', 4: 'Higher'},
    'school': {'GP': 'Gabriel Pereira', 'MS': 'Mousinho da Silveira'},
}
MISSING = ['', '?', 'NA', 'N/A', 'NULL', 'None', 'NaN']


def load_data(filename):
    """Read the dataset and treat blank fields and placeholders as missing."""
    with open(filename, encoding='utf-8-sig') as file:
        columns = file.readline().strip().split(';')
        rows = []
        for line in file:
            line = line.strip()
            if not line:
                continue
            fields = line.split(';')
            if len(fields) != len(columns):
                raise ValueError('Unexpected number of fields in a row.')
            row = []
            for column, field in zip(columns, fields):
                value = field.strip().strip('"').strip()
                if value in MISSING:
                    row.append(None)
                elif column in NUMERIC_COLUMNS:
                    number = float(value)
                    if number.is_integer():
                        number = int(number)
                    row.append(number)
                else:
                    row.append(value)
            rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def validate_data(data):
    """Return the first validation error, or None for valid data."""
    limits = {
        'G3': (0, 20), 'absences': (0, 93), 'age': (15, 22),
        'failures': (0, float('inf')),
    }
    for column, labels in CATEGORIES.items():
        if column not in data:
            return f'Missing column: {column}'
        for value in data[column].dropna():
            if value not in labels:
                if column in NUMERIC_COLUMNS:
                    return f'Invalid category in {column}: {value:g}'
                return f'Invalid category in {column}: {value}'
    for column, (low, high) in limits.items():
        if column not in data:
            return f'Missing column: {column}'
        for value in data[column].dropna():
            if not low <= value <= high:
                return f'Invalid range in {column}: {value}'
            if value % 1 != 0:
                return f'Expected an integer in {column}: {value}'
    return None


def summarize(data):
    """Return missing counts, seven statistics, and full category counts."""
    statistics = {}
    for column in QUANT:
        values = data[column]
        statistics[column] = {
            'mean': values.mean(),
            'std': values.std(),
            'min': values.min(),
            '25%': values.quantile(0.25),
            '50%': values.median(),
            '75%': values.quantile(0.75),
            'max': values.max(),
        }
    quantitative = pd.DataFrame(statistics).T
    categories = {}
    for column, labels in CATEGORIES.items():
        counts = {}
        for level in labels:
            counts[level] = len(data.loc[data[column] == level])
        categories[column] = counts
    return data.isna().sum(), quantitative, categories
