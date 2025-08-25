import numpy as np
import pandas as pd
import re


def get_spans(dataframe, partition, categorical_columns, scale=None):
    spans = {}
    for column in dataframe.columns:
        if column in categorical_columns:
            span = len(dataframe[column][partition].unique())
        else:
            dataframe[column] = pd.to_numeric(dataframe[column], errors='coerce')
            span = dataframe[column][partition].max() - dataframe[column][partition].min()
        if scale is not None:
            span = span/scale[column]
        spans[column] = span
    return spans


def split(dataframe, partition, column, categorical_columns):
    dfp = dataframe[column][partition]
    if column in categorical_columns:
        values = dfp.unique()
        lv = set(values[:len(values)//2])
        rv = set(values[len(values)//2:])
        return dfp.index[dfp.isin(lv)], dfp.index[dfp.isin(rv)]
    else:
        median = dfp.median()
        dfl = dfp.index[dfp < median]
        dfr = dfp.index[dfp >= median]
        return dfl, dfr


def partition_dataset(dataframe, quasi_identifiers, scale, is_valid, k, categorical_columns):
    finished_partitions = []
    partitions = [dataframe.index]
    while partitions:
        partition = partitions.pop(0)
        spans = get_spans(dataframe[quasi_identifiers], partition, scale)
        for column, span in sorted(spans.items(), key=lambda x: -x[1]):
            lp, rp = split(dataframe, partition, column, categorical_columns)
            if not is_valid(lp, k) or not is_valid(rp, k):
                continue
            partitions.extend((lp, rp))
            break
        else:
            finished_partitions.append(partition)
    return finished_partitions


def is_k_anonymous(partition, k):
    if len(partition) < k:
        return False
    return True


def agg_categorical_column(series):
    return [','.join(map(str, set(series.dropna())))]


def agg_numerical_column(series):
    return round(series.mean(), 1)


def agg_numerical_column_as_range(series):
    return [series.min(), series.max()]


def build_anonymized_dataset(dataframe, partitions, quasi_identifiers, sensitive_column_name,
                             categorical_columns, numerical_columns, max_partitions=None):
    aggregations = {}
    for column in quasi_identifiers:
        if column in categorical_columns:
            aggregations[column] = agg_categorical_column
        elif column in numerical_columns:
            aggregations[column] = agg_numerical_column_as_range
        else:
            aggregations[column] = agg_numerical_column

    rows = []
    for i, partition in enumerate(partitions):
        # print("Finished {} partitions...".format(i))
        if max_partitions is not None and i > max_partitions:
            break

        grouped_columns = dataframe.loc[partition].agg(aggregations)

        if isinstance(grouped_columns, pd.Series):
            grouped_columns = grouped_columns.to_frame().T

        sensitive_counts = dataframe.loc[partition].groupby(sensitive_column_name).agg({sensitive_column_name: 'count'})

        values = grouped_columns.iloc[0].to_dict()  # Assuming single-row DataFrame
        for sensitive_value, count in sensitive_counts[sensitive_column_name].items():
            if count == 0:
                continue
            values.update({
                sensitive_column_name: sensitive_value,
                'count': count,
            })
            rows.append(values.copy())

    return pd.DataFrame(rows)


def flatten_cell(cell):
    if isinstance(cell, list):
        return ', '.join(str(x) for x in cell)
    return cell


def num_interval_from_series(s: pd.Series):
    if pd.api.types.is_numeric_dtype(s):
        return float(s.min()), float(s.max())

    mins, maxs = [], []
    rng_pat = re.compile(r'\s*(-?\d+(?:\.\d+)?)\s*[-–]\s*(-?\d+(?:\.\d+)?)\s*$')
    for v in s:
        if pd.isna(v):
            continue
        if isinstance(v, (list, tuple)):
            vals = [float(x) for x in v if x is not None and str(x) != 'nan']
            if vals:
                mins.append(min(vals));
                maxs.append(max(vals))
            continue
        vs = str(v)
        m = rng_pat.match(vs)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            mins.append(min(a, b));
            maxs.append(max(a, b))
            continue
        try:
            val = float(vs)
            mins.append(val);
            maxs.append(val)
        except:
            continue
    if not mins:
        return 0.0, 0.0
    return float(np.min(mins)), float(np.max(maxs))


def cat_size_in_group(s: pd.Series):
    uniq = set()
    for v in s:
        if isinstance(v, (list, tuple, set)):
            for x in v:
                if x is not None and str(x) != 'nan':
                    uniq.add(str(x))
        else:
            if pd.notna(v):
                uniq.add(str(v))
    return len(uniq)


class KAnonimity:
    def __init__(self, dataframe: pd.DataFrame, k: int, quasi_identifiers: list, sensitive_column_name: str,
                 categorical_columns: list, numerical_columns: list):

        columns = quasi_identifiers + [sensitive_column_name]

        self.df_k = None
        self.df = dataframe[columns]
        self.k = k
        self.feature_columns = quasi_identifiers
        self.sensitive_column = sensitive_column_name
        self.categorical = categorical_columns
        self.numerical = numerical_columns

    def anonymize(self):
        self.df = self.df.copy()
        for name in self.categorical:
            self.df.loc[:, name] = self.df[name].astype('category')

        full_spans = get_spans(self.df, self.df.index, self.categorical)
        finished_partitions = partition_dataset(self.df, self.feature_columns, full_spans, is_k_anonymous,
                                                self.k, self.categorical)
        dfn = build_anonymized_dataset(self.df, finished_partitions, self.feature_columns, self.sensitive_column,
                                       self.categorical, self.numerical)
        df_k = dfn.map(flatten_cell)

        self.df_k = df_k

        return df_k

    def show_grouped_count(self):
        for col in self.feature_columns:
            self.df_k[col] = self.df_k[col].apply(lambda x: str(x) if isinstance(x, list) else x)

        grouped_counts = self.df_k.groupby(self.feature_columns).size().reset_index(name='count')

        return grouped_counts

    def odd_rows(self):
        grouped_counts = self.show_grouped_count()
        return grouped_counts[grouped_counts['count'] < self.k]

    def compute_discernibility_metric(self):
        grouped = self.df_k.groupby(self.feature_columns)
        dm = sum([len(group) ** 2 for _, group in grouped])
        return dm

    def compute_aecs(self):
        grouped = self.df_k.groupby(self.feature_columns)
        num_classes = grouped.ngroups
        total_records = len(self.df_k)
        return total_records / num_classes

    def compute_ncp(self):
        n = len(self.df)
        d = len(self.feature_columns)

        domain_sizes = {}
        for qi in self.numerical:
            mn, mx = num_interval_from_series(self.df[qi])
            domain_sizes[qi] = max(mx - mn, 1e-9)  # avoid zero
        for qi in self.categorical:
            domain_sizes[qi] = max(self.df[qi].nunique(), 1)  # avoid zero

        ncp_total = 0.0

        base_df = self.df_k if getattr(self, "df_k", None) is not None else self.df
        grouped = base_df.groupby(self.feature_columns, dropna=False)

        for _, group_view in grouped:
            if base_df is self.df_k:
                group = self.df.loc[group_view.index]
            else:
                group = group_view

            group_size = len(group)
            if group_size == 0:
                continue

            penalty_sum = 0.0
            for qi in self.feature_columns:
                if qi in self.numerical:
                    g_min, g_max = num_interval_from_series(group[qi])
                    interval_range = max(g_max - g_min, 0.0)
                    denom = domain_sizes.get(qi, 1e-9)
                    penalty = interval_range / denom
                elif qi in self.categorical:
                    generalized_size = cat_size_in_group(group[qi])
                    denom = domain_sizes.get(qi, 1)
                    penalty = generalized_size / denom
                else:
                    penalty = 0.0

                if np.isnan(penalty) or np.isinf(penalty):
                    penalty = 0.0

                penalty_sum += penalty

            ncp_total += group_size * (penalty_sum / d)

        return float(ncp_total) / float(n)


if __name__ == '__main__':
    csv_filepath = "../csv/patients.csv"
    df = pd.read_csv(csv_filepath)
    categorical = ['MARITAL', 'RACE', 'ETHNICITY', 'GENDER', 'CITY', 'ADDRESS', 'STATE', 'COUNTY']
    numerical = ['ZIP', 'HEALTHCARE_EXPENSES']
    feature_columns = ['MARITAL', 'RACE', 'ETHNICITY', 'GENDER', 'CITY', 'ADDRESS', 'STATE', 'COUNTY', 'ZIP']
    sensitive_column = 'HEALTHCARE_EXPENSES'

    k3 = KAnonimity(df, 3, feature_columns, sensitive_column, categorical, numerical)
    k3.anonymize()

    print(k3.odd_rows())

    print(f"Discernibility Metric (DM) for k = {k3.k}: {k3.compute_discernibility_metric()}")
    print(f"Average Equivalence Class Size (AECS) for k = {k3.k}: {k3.compute_aecs():.2f}")
    print(f"Normalized Certainty Penalty (NCP) for k = {k3.k}: {k3.compute_ncp():.4f}")




