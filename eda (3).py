"""Summarize the math-course data and make the EDA plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from data_processing import CATEGORIES, load_data, summarize, validate_data


# Challenge Goals: New Library and Result Validity.


def rank_associations(data):
    """Compute marginal Spearman correlations and within-school directions."""
    rows = []
    for sample, records in [('All', data), ('G3 > 0', data[data.G3 > 0])]:
        for school in ['All', 'GP', 'MS']:
            group = records
            if school != 'All':
                group = records.loc[records['school'] == school]
            for predictor in ['studytime', 'absences']:
                pair = group[[predictor, 'G3']].dropna()
                rho = stats.spearmanr(pair[predictor], pair.G3).statistic
                rows.append((sample, school, predictor, len(pair), rho))
    columns = ['sample', 'school', 'predictor', 'n', 'rho']
    return pd.DataFrame(rows, columns=columns)


def rank_dot(x, y, axis=-1):
    """Find the Pearson correlation of ranks, with ties averaged."""
    x = stats.rankdata(x, axis=axis)
    y = stats.rankdata(y, axis=axis)
    x = x - x.mean(axis=axis, keepdims=True)
    y = y - y.mean(axis=axis, keepdims=True)
    denominator = np.sqrt((x*x).sum(axis=axis) * (y*y).sum(axis=axis))
    return np.divide((x*y).sum(axis=axis), denominator,
                     out=np.full_like(denominator, np.nan),
                     where=denominator > 0)


def correlation_inference(data):
    """Run paired bootstrap intervals and pairing permutation tests."""
    rng = np.random.default_rng(163)
    rows = []
    for sample, records in [('All', data), ('G3 > 0', data[data.G3 > 0])]:
        for predictor in ['studytime', 'absences']:
            paired_data = records[[predictor, 'G3']].dropna()
            x = paired_data[predictor].to_numpy()
            y = paired_data['G3'].to_numpy()
            interval = stats.bootstrap(
                (x, y), rank_dot, paired=True, n_resamples=5000,
                method='percentile', batch=250, rng=rng
            ).confidence_interval
            p_value = np.nan
            if sample == 'All':
                def shuffled_correlation(shuffled, axis):
                    return rank_dot(shuffled, y, axis)

                result = stats.permutation_test(
                    (x,), shuffled_correlation,
                    permutation_type='pairings', n_resamples=9999,
                    batch=250, rng=rng
                )
                p_value = result.pvalue
            rows.append((sample, predictor, interval.low, interval.high,
                         p_value))
    columns = ['sample', 'predictor', 'lower', 'upper', 'p_raw']
    results = pd.DataFrame(rows, columns=columns)
    primary = results['sample'].eq('All')
    results.loc[primary, 'p_holm'] = multipletests(
        results.loc[primary, 'p_raw'], method='holm'
    )[1]
    return results


def model_diagnostics(data, output):
    """Check identification, leverage, residual spread and nonlinearity."""
    formula = (
        'G3 ~ C(Medu, Treatment(1)) + C(Fedu, Treatment(1))'
        ' + C(studytime) + C(school) + absences + age'
    )
    for label, sample in [('all', data), ('positive', data[data.G3 > 0])]:
        model = smf.ols(formula, data=sample).fit(cov_type='HC3', use_t=True)
        intervals = model.conf_int()
        intervals.columns = ['lower', 'upper']
        intervals.insert(0, 'estimate', model.params)
        intervals.to_csv(output / f'coefficients_{label}.csv')
        model.wald_test_terms(scalar=True).table.to_csv(
            output / f'joint_tests_{label}.csv'
        )
        if label == 'all':
            primary = model

    x = primary.model.exog
    rank = np.linalg.matrix_rank(x)
    fitted = primary.fittedvalues
    residual = primary.resid
    influence = primary.get_influence()
    leverage = influence.hat_matrix_diag
    cooks = influence.cooks_distance[0]
    complete = data.loc[fitted.index]
    diagnostics = pd.DataFrame({
        'fitted': fitted, 'residual': residual,
        'leverage': leverage, 'cooks_distance': cooks
    })
    diagnostics.to_csv(output / 'model_diagnostics.csv', index_label='row')
    spread = diagnostics.groupby(pd.qcut(fitted, 4), observed=True)
    spread.residual.std().to_csv(output / 'residual_spread.csv')

    plt.figure()
    plt.subplot(1, 2, 1)
    plt.scatter(fitted, residual, color='teal')
    plt.xlabel('Fitted grade')
    plt.ylabel('Residual')
    plt.title('Residuals vs. fitted grades')

    plt.subplot(1, 2, 2)
    plt.scatter(complete['absences'], residual, color='teal')
    plt.xlabel('Recorded absences')
    plt.title('Residuals vs. absences')
    plt.tight_layout()
    plt.savefig(output / 'diagnostics.png')
    plt.close()
    return rank, x.shape[1], float(leverage.max()), float(cooks.max())


def run_challenges(data, output):
    """Write the rank-based results, regressions, and model diagnostics."""
    output.mkdir(parents=True, exist_ok=True)
    rank_associations(data).to_csv(
        output / 'rank_associations.csv', index=False
    )
    correlation_inference(data).to_csv(
        output / 'rank_inference.csv', index=False
    )
    rank, columns, leverage, cooks = model_diagnostics(data, output)
    print(f'Design rank: {rank} of {columns}')
    print(f'Maximum leverage: {leverage:.3f}')
    print(f'Maximum Cook distance: {cooks:.3f}')


def main():
    """Run the EDA and write figures and tables."""
    filename = 'student-mat.csv'
    output = '.'
    data = load_data(filename)
    error = validate_data(data)
    if error:
        print(error)
        return

    missing, quantitative, categories = summarize(data)
    quantitative.to_csv(output + '/quantitative.csv', index_label='variable')
    missing.to_csv(output + '/missing.csv', header=['missing'])
    category_rows = []
    for column, counts in categories.items():
        for level, count in counts.items():
            category_rows.append({
                'variable': column, 'level': level, 'count': count
            })
    pd.DataFrame(category_rows).to_csv(output + '/categories.csv', index=False)
    study_rows = []
    for band in CATEGORIES['studytime']:
        grades = data.loc[data['studytime'] == band, 'G3']
        study_rows.append({'studytime': band, 'size': len(grades),
                           'mean': grades.mean(), 'median': grades.median()})
    pd.DataFrame(study_rows).to_csv(output + '/study_groups.csv', index=False)
    zero_counts = {'absences': [], 'False': [], 'True': []}
    observed = data.dropna(subset=['absences', 'G3'])
    for no_absences in [False, True]:
        group = observed.loc[(observed['absences'] == 0) == no_absences]
        zero_counts['absences'].append(no_absences)
        zero_counts['False'].append(len(group.loc[group['G3'] != 0]))
        zero_counts['True'].append(len(group.loc[group['G3'] == 0]))
    pd.DataFrame(zero_counts).to_csv(
        output + '/zero_counts.csv', index=False
    )
    education_rows = []
    for column in ['Medu', 'Fedu']:
        for level in CATEGORIES[column]:
            group = data.loc[data[column] == level]
            if len(group) > 0:
                education_rows.append({
                    'variable': column, 'level': level,
                    'size': len(group), 'mean': group['G3'].mean()
                })
    pd.DataFrame(education_rows).to_csv(
        output + '/education_groups.csv', index=False
    )

    study_bands = CATEGORIES['studytime']
    study_hours = []
    grades_by_band = []
    for band in study_bands:
        study_hours.append(study_bands[band])
        grades = data.loc[data['studytime'] == band, 'G3'].dropna()
        grades_by_band.append(grades)

    plt.figure()
    plt.boxplot(grades_by_band)
    plt.xticks([1, 2, 3, 4], study_hours)
    plt.xlabel('Weekly study time (hours)')
    plt.ylabel('Final grade')
    plt.title('Final grades by weekly study time')
    plt.savefig(output + '/studytime.png')
    plt.close()

    plt.figure()
    positive = data.loc[data['G3'] > 0]
    zero = data.loc[data['G3'] == 0]
    plt.scatter(positive['absences'], positive['G3'],
                color='teal', label='Positive grade')
    plt.scatter(zero['absences'], zero['G3'],
                color='orange', label='Zero grade')
    plt.xlabel('Recorded absences')
    plt.ylabel('Final grade')
    plt.title('Final grades and school absences')
    plt.legend()
    plt.savefig(output + '/absences.png')
    plt.close()

    absence_groups = {
        '0': data['absences'] == 0,
        '1-4': (data['absences'] >= 1) & (data['absences'] <= 4),
        '5-8': (data['absences'] >= 5) & (data['absences'] <= 8),
        '9+': data['absences'] >= 9,
    }
    education_groups = {}
    for level in CATEGORIES['Medu']:
        label = CATEGORIES['Medu'][level]
        education_groups[label] = data['Medu'] == level
    failure_groups = {
        'No previous failures': data['failures'] == 0,
        'At least one previous failure': data['failures'] > 0,
    }
    comparisons = [
        ('q1_absences', 'Recorded absences', absence_groups),
        ('q2_mother_education', "Mother's education", education_groups),
        ('q3_previous_failures', 'Previous class failures', failure_groups),
    ]
    for name, title, groups in comparisons:
        rows = []
        plt.figure()
        for label in groups:
            averages = []
            for band in study_bands:
                in_band = data['studytime'] == band
                grades = data.loc[groups[label] & in_band, 'G3'].dropna()
                average = grades.mean()
                averages.append(average)
                rows.append({
                    'group': label, 'studytime': band,
                    'weekly_study_hours': study_bands[band],
                    'n': len(grades), 'mean': average,
                    'median': grades.median()
                })
            plt.plot(study_hours, averages, 'o-', label=label)
        plt.xlabel('Weekly study time (hours)')
        plt.ylabel('Mean final mathematics grade')
        plt.ylim(0, 20)
        plt.title('Study time and final grades by ' + title.lower())
        plt.legend(title=title)
        plt.savefig(output + '/' + name + '.png')
        plt.close()
        pd.DataFrame(rows).to_csv(output + '/' + name + '.csv', index=False)

    print('Shape:', data.shape)
    print('Missing cells:', missing.sum())
    print('Missing rows:', data.isna().any(axis=1).sum())
    print('Exact duplicate rows beyond first:', data.duplicated().sum())
    run_challenges(data, Path('results'))


if __name__ == '__main__':
    main()
