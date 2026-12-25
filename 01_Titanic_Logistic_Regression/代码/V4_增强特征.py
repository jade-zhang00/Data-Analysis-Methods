# 从上到下执行，与对应 Notebook 相同。

from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, log_loss
from IPython.display import display

# 如果更换电脑，只需修改 DATA_DIR；也可以将 CSV 放在 Notebook 同一目录。
# 从压缩包根目录或代码目录运行均可。
BASE_DIR = Path.cwd()
if not (BASE_DIR / '数据').exists() and (BASE_DIR.parent / '数据').exists():
    BASE_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / '数据'
RESULT_DIR = BASE_DIR / '新运行结果' / 'V4_增强特征'
RESULT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
plt.rcParams['figure.dpi'] = 110

# 下一步骤
train_raw = pd.read_csv(DATA_DIR / 'titanic_student_train_polluted.csv')
test_raw = pd.read_csv(DATA_DIR / 'titanic_student_test_polluted.csv')
assert train_raw.shape == (445, 9)
assert test_raw.shape == (446, 8)
assert train_raw.columns[0] == 'Survived'
assert train_raw['Survived'].isin([0, 1]).all()
assert list(train_raw.columns[1:]) == list(test_raw.columns)
display(train_raw.head())
display(pd.DataFrame({'dtype': train_raw.dtypes.astype(str), 'missing': train_raw.isna().sum()}))
display(train_raw['Survived'].value_counts().rename('label_count'))
for name, frame in [('train', train_raw), ('test', test_raw)]:
    print(name, 'shape:', frame.shape, 'identical rows:', frame.duplicated().sum())
    for col in ['Pclass', 'Sex', 'Embarked']:
        print(col, frame[col].value_counts(dropna=False).to_dict())
    display(frame[['Age', 'Fare', 'SibSp', 'Parch']].describe())

# 下一步骤
def clean_data(frame):
    d = frame.copy()
    audit = {}
    # 字符串使用 pandas StringDtype，避免把真正的空值变成字符串 "nan"。
    sex = d['Sex'].astype('string').str.strip().str.lower()
    d['Sex'] = sex.map({'male': 'male', 'man': 'male', 'm': 'male',
                       'female': 'female', 'woman': 'female', 'f': 'female'})
    pclass = d['Pclass'].astype('string').str.strip().str.lower().replace(
        {'first': '1', 'second': '2', 'third': '3'})
    d['Pclass'] = pd.to_numeric(pclass, errors='coerce')
    d.loc[~d['Pclass'].isin([1, 2, 3]), 'Pclass'] = np.nan
    port = d['Embarked'].astype('string').str.strip().str.lower()
    d['Embarked'] = port.map({'s': 'S', 'southampton': 'S', 'c': 'C',
                              'cherbourg': 'C', 'q': 'Q', 'queenstown': 'Q'})
    for col, upper in [('Age', 100), ('Fare', 1000), ('SibSp', 10), ('Parch', 10)]:
        v = pd.to_numeric(d[col], errors='coerce')
        valid = v.between(0, upper)
        if col in ['SibSp', 'Parch']:
            valid &= v.mod(1).eq(0)
        d[col] = v.where(valid)
    for col in ['Sex', 'Pclass', 'Embarked', 'Age', 'Fare', 'SibSp', 'Parch']:
        audit[col] = {'original_missing': int(frame[col].isna().sum()),
                      'new_invalid': int((frame[col].notna() & d[col].isna()).sum()),
                      'missing_after_rules': int(d[col].isna().sum())}
        d[col + '_missing'] = d[col].isna().astype(int)
    # 客舱缺失很多：保留是否有记录，以及甲板首字母，舍弃具体房号。
    cabin = d['Cabin'].astype('string').str.strip().str.upper().replace('', pd.NA)
    d['HasCabin'] = cabin.notna().astype(int)
    d['Deck'] = cabin.str[0].where(cabin.str[0].isin(list('ABCDEFGT')), 'Unknown').fillna('Unknown')
    return d.drop(columns='Cabin'), pd.DataFrame(audit).T

train_clean, train_audit = clean_data(train_raw)
test_clean, test_audit = clean_data(test_raw)
display(train_audit)
display(test_audit)
train_audit.to_csv(RESULT_DIR / 'train_cleaning_audit.csv')
test_audit.to_csv(RESULT_DIR / 'test_cleaning_audit.csv')

# 下一步骤
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
for ax, col in zip(axes, ['Age', 'Fare']):
    ax.hist(train_clean[col].dropna(), bins=25, edgecolor='white')
    ax.set(title=col + ' after cleaning', xlabel=col, ylabel='Count')
fig.tight_layout()
plt.show()
y = train_clean['Survived'].to_numpy(dtype=float)
features = train_clean.drop(columns='Survived')
fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
print('Fit rows:', len(fit_idx), 'Validation rows:', len(val_idx))

# 下一步骤
class FeatureProcessor:
    numeric = ['Age', 'LogFare', 'SibSp', 'Parch', 'FamilySize']
    categorical = ['Pclass', 'Sex', 'Embarked', 'Deck']
    binary = [c + '_missing' for c in ['Sex', 'Pclass', 'Embarked', 'Age', 'Fare', 'SibSp', 'Parch']] + ['HasCabin', 'IsAlone']

    def __init__(self, feature_set='baseline'):
        self.feature_set = feature_set
        self.numeric = list(type(self).numeric)
        self.categorical = list(type(self).categorical)
        self.binary = list(type(self).binary)
        if feature_set == 'enhanced':
            # 保留亲属类别的区别，去掉与其线性冗余的连续 FamilySize。
            self.numeric = ['Age', 'LogFare', 'SibSp', 'Parch']
            self.categorical += ['AgeBand', 'FamilyBand', 'SexPclass', 'SexChild']
        elif feature_set != 'baseline':
            raise ValueError('Unknown feature set')

    def prepare(self, frame):
        # 复制数据，避免修改原始表格。
        d = frame.copy()

        # 1. 按性别和舱位匹配当前训练数据学到的年龄中位数。
        # 分组字段缺失、分组不存在或组内年龄全缺失时，保留 NaN。
        group_age = pd.Series(
            [self.age_group_medians.get((sex, pclass), np.nan)
             if pd.notna(sex) and pd.notna(pclass) else np.nan
             for sex, pclass in zip(d['Sex'], d['Pclass'])],
            index=d.index, dtype=float)
        d['Age'] = d['Age'].fillna(group_age)

        # 2. 未匹配到分组的年龄，退回总体年龄中位数。
        # 其他数值用中位数，类别用众数；原有合法年龄不会被覆盖。
        for col, value in self.fill_values.items():
            d[col] = d[col].fillna(value)

        # 3. 舱位作为类别编码；先填补亲属人数，再构造家庭人数和独行标记。
        d['Pclass'] = d['Pclass'].astype(int).astype(str)
        d['FamilySize'] = d['SibSp'] + d['Parch'] + 1
        d['IsAlone'] = (d['FamilySize'] == 1).astype(int)
        d['LogFare'] = np.log1p(d['Fare'])
        if self.feature_set == 'enhanced':
            # 固定边界不依赖标签；缺失年龄已按当前训练部分的规则填补。
            d['AgeBand'] = pd.cut(d['Age'], [-np.inf, 12, 18, 40, 60, np.inf],
                                  labels=['child', 'teen', 'adult', 'middle', 'senior']).astype(str)
            d['FamilyBand'] = pd.cut(d['FamilySize'], [-np.inf, 1, 4, np.inf],
                                     labels=['alone', 'small', 'large']).astype(str)
            d['SexPclass'] = d['Sex'].astype(str) + '_' + d['Pclass']
            d['SexChild'] = d['Sex'].astype(str) + '_' + np.where(d['Age'] <= 12, 'child', 'older')
        return d

    def fit(self, frame):
        # 所有统计量仅从传入的训练部分学习，不读取验证集或测试集。
        self.fill_values = {}
        for col in ['Age', 'Fare', 'SibSp', 'Parch']:
            value = frame[col].median()
            if pd.isna(value):
                raise ValueError(f'{col} 全部缺失，无法计算中位数')
            self.fill_values[col] = float(value)
        for col in ['Pclass', 'Sex', 'Embarked']:
            modes = frame[col].mode()
            if modes.empty:
                raise ValueError(f'{col} 全部缺失，无法计算众数')
            self.fill_values[col] = modes.iloc[0]

        # 每次 fit 都重新计算分组中位数，因此五折之间不会共享统计量。
        self.age_group_medians = frame.groupby(['Sex', 'Pclass'])['Age'].median()
        d = self.prepare(frame)
        self.scaler = StandardScaler().fit(d[self.numeric])
        self.encoder = OneHotEncoder(
            handle_unknown='ignore', sparse_output=False).fit(d[self.categorical])
        self.names = (self.numeric + self.binary
                      + list(self.encoder.get_feature_names_out(self.categorical)))
        return self

    def transform_table(self, frame):
        d = self.prepare(frame)
        matrix = np.column_stack([self.scaler.transform(d[self.numeric]),
                                  d[self.binary].to_numpy(dtype=float),
                                  self.encoder.transform(d[self.categorical])])
        assert np.isfinite(matrix).all(), 'Processed features must be finite'
        return pd.DataFrame(matrix, columns=self.names, index=frame.index)

    def transform(self, frame):
        table = self.transform_table(frame)
        return np.column_stack([np.ones(len(table)), table.to_numpy()])

processor = FeatureProcessor().fit(features.iloc[fit_idx])
X_fit = processor.transform(features.iloc[fit_idx])
X_val = processor.transform(features.iloc[val_idx])
y_fit, y_val = y[fit_idx], y[val_idx]
print('Feature matrix:', X_fit.shape, 'including intercept')
display(processor.transform_table(features.iloc[fit_idx]).head())

# 下一步骤
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1 / (1 + np.exp(-z[positive]))
    ez = np.exp(z[~positive])
    out[~positive] = ez / (1 + ez)
    return out

def objective(X, y, w, l2):
    z = X @ w
    return np.mean(np.logaddexp(0, z) - y * z) + l2 / 2 * np.sum(w[1:] ** 2)

def gradient(X, y, w, l2):
    g = X.T @ (sigmoid(X @ w) - y) / len(y)
    g[1:] += l2 * w[1:]
    return g

# 用有限差分检查手写梯度，验证公式与损失一致。
rng = np.random.default_rng(SEED)
w_check = rng.normal(0, 0.1, X_fit.shape[1])
eps = 1e-6
analytic = gradient(X_fit, y_fit, w_check, 0.01)
numeric_grad = np.zeros_like(w_check)
for j in range(len(w_check)):
    delta = np.zeros_like(w_check)
    delta[j] = eps
    numeric_grad[j] = (objective(X_fit, y_fit, w_check + delta, 0.01) - objective(X_fit, y_fit, w_check - delta, 0.01)) / (2 * eps)
assert np.allclose(analytic, numeric_grad, atol=1e-6)
print('Gradient check passed; max error:', np.max(np.abs(analytic - numeric_grad)))

# 下一步骤
def train_logistic(X, y, mode, learning_rate, epochs=300, batch_size=32, l2=0.01,
                   X_validation=None, y_validation=None, seed=SEED):
    if mode not in ['BGD', 'SGD', 'mini-batch']:
        raise ValueError('Unknown training mode')
    w = np.zeros(X.shape[1], dtype=float)
    rng = np.random.default_rng(seed)
    history = []
    start = time.perf_counter()
    for epoch in range(epochs + 1):
        if epoch > 0:
            if mode == 'BGD':
                w -= learning_rate * gradient(X, y, w, l2)
            else:
                order = rng.permutation(len(y))
                size = 1 if mode == 'SGD' else batch_size
                # 最后一批不足 batch_size 时，按实际批次人数计算平均梯度。
                for offset in range(0, len(y), size):
                    idx = order[offset:offset + size]
                    w -= learning_rate * gradient(X[idx], y[idx], w, l2)
        row = {'epoch': epoch, 'seconds': time.perf_counter() - start,
               'train_objective': objective(X, y, w, l2),
               'train_logloss': objective(X, y, w, 0)}
        if X_validation is not None:
            row['val_logloss'] = objective(X_validation, y_validation, w, 0)
        history.append(row)
    assert np.isfinite(w).all()
    return w, pd.DataFrame(history)

# 学习率是示例配置，不保证是最优参数；可用验证集比较后修改。
settings = {'BGD': 0.1, 'SGD': 0.01, 'mini-batch': 0.05}
EPOCHS, L2 = 300, 0.01
models, histories = {}, {}
for mode, lr in settings.items():
    models[mode], histories[mode] = train_logistic(
        X_fit, y_fit, mode, lr, epochs=EPOCHS, l2=L2,
        X_validation=X_val, y_validation=y_val)
    histories[mode].to_csv(RESULT_DIR / (mode + '_history.csv'), index=False)
    assert histories[mode]['train_objective'].iloc[-1] < histories[mode]['train_objective'].iloc[0]
    print(mode, 'finished; seconds:', round(histories[mode]['seconds'].iloc[-1], 3))

# 下一步骤
# 同一组五折同时比较原方案和增强特征，保留原方案作为对照。
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_features = features.iloc[fit_idx]
cv_labels = y[fit_idx]
folds = list(cv.split(cv_features, cv_labels))
cv_rows = []

for feature_set in ['baseline', 'enhanced']:
    # 预处理仅依赖本折训练特征，可复用给不同训练参数；不跨折共享统计量。
    fold_data = []
    for train_idx, check_idx in folds:
        fold_processor = FeatureProcessor(feature_set).fit(cv_features.iloc[train_idx])
        fold_data.append((train_idx, check_idx,
                          fold_processor.transform(cv_features.iloc[train_idx]),
                          fold_processor.transform(cv_features.iloc[check_idx])))
    for mode, lr in settings.items():
        for candidate_l2 in [0.001, 0.01, 0.1]:
            for fold, (train_idx, check_idx, fold_train, fold_check) in enumerate(fold_data, start=1):
                fold_w, _ = train_logistic(
                    fold_train, cv_labels[train_idx], mode, lr,
                    epochs=EPOCHS, batch_size=32, l2=candidate_l2, seed=SEED)
                probability = sigmoid(fold_check @ fold_w)
                cv_rows.append({
                    'feature_set': feature_set, 'mode': mode, 'learning_rate': lr,
                    'l2': candidate_l2, 'fold': fold,
                    'accuracy': accuracy_score(cv_labels[check_idx], probability >= 0.5),
                    'logloss': log_loss(cv_labels[check_idx], probability)})
            print(feature_set, mode, 'L2=', candidate_l2, 'completed', flush=True)

cv_fold_results = pd.DataFrame(cv_rows)
cv_summary = cv_fold_results.groupby(['feature_set', 'mode', 'learning_rate', 'l2'], as_index=False).agg(
    mean_accuracy=('accuracy', 'mean'),
    std_accuracy=('accuracy', lambda x: np.std(x, ddof=0)),
    mean_logloss=('logloss', 'mean'))
cv_summary = cv_summary.sort_values(['mean_accuracy', 'mean_logloss'], ascending=[False, True]).reset_index(drop=True)
display(cv_summary)
cv_fold_results.to_csv(RESULT_DIR / 'cv_fold_results.csv', index=False)
cv_summary.to_csv(RESULT_DIR / 'cv_summary.csv', index=False)

best_config = cv_summary.iloc[0]
best_feature_set = best_config['feature_set']
best_mode = best_config['mode']
best_lr = float(best_config['learning_rate'])
best_l2 = float(best_config['l2'])
print('CV selected:', best_config.to_dict())

# 不根据独立验证成绩重新选方案；先由 CV 选定，再评估。
selected_processor = FeatureProcessor(best_feature_set).fit(features.iloc[fit_idx])
selected_X_fit = selected_processor.transform(features.iloc[fit_idx])
selected_X_val = selected_processor.transform(features.iloc[val_idx])
selected_w, selected_history = train_logistic(
    selected_X_fit, y_fit, best_mode, best_lr, epochs=EPOCHS, l2=best_l2,
    X_validation=selected_X_val, y_validation=y_val)
selected_probability = sigmoid(selected_X_val @ selected_w)
selected_prediction = (selected_probability >= 0.5).astype(int)
holdout_metrics = pd.DataFrame([{
    'feature_set': best_feature_set, 'mode': best_mode, 'learning_rate': best_lr, 'l2': best_l2,
    'accuracy': accuracy_score(y_val, selected_prediction),
    'precision': precision_score(y_val, selected_prediction, zero_division=0),
    'recall': recall_score(y_val, selected_prediction, zero_division=0),
    'f1': f1_score(y_val, selected_prediction, zero_division=0),
    'logloss': log_loss(y_val, selected_probability)}])
display(holdout_metrics)
holdout_metrics.to_csv(RESULT_DIR / 'selected_holdout_metrics.csv', index=False)
selected_history.to_csv(RESULT_DIR / 'selected_training_history.csv', index=False)

# 在同一个选定的特征方案上展示三种优化方式，保持课堂比较的输入一致。
models, histories = {}, {}
for mode, lr in settings.items():
    models[mode], histories[mode] = train_logistic(
        selected_X_fit, y_fit, mode, lr, epochs=EPOCHS, l2=best_l2,
        X_validation=selected_X_val, y_validation=y_val)
    histories[mode].to_csv(RESULT_DIR / (mode + '_history.csv'), index=False)


# 下一步骤
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for mode, h in histories.items():
    axes[0].plot(h['seconds'], h['train_objective'], label=mode)
    axes[1].plot(h['epoch'], h['train_objective'], label=mode)
    axes[2].plot(h['epoch'], h['val_logloss'], label=mode)
for ax, title, xlabel in zip(axes, ['Training loss vs time', 'Training loss vs epoch', 'Validation log loss'], ['Seconds', 'Epoch', 'Epoch']):
    ax.set(title=title, xlabel=xlabel, ylabel='Loss')
    ax.grid(alpha=0.25)
    ax.legend()
fig.tight_layout()
fig.savefig(RESULT_DIR / 'loss_curves.png', dpi=160)
plt.show()

rows = []
for mode, w in models.items():
    probability = sigmoid(selected_X_val @ w)
    prediction = (probability >= 0.5).astype(int)
    rows.append({'mode': mode, 'accuracy': accuracy_score(y_val, prediction),
                 'precision': precision_score(y_val, prediction, zero_division=0),
                 'recall': recall_score(y_val, prediction, zero_division=0),
                 'f1': f1_score(y_val, prediction, zero_division=0),
                 'logloss': log_loss(y_val, probability),
                 'seconds': histories[mode]['seconds'].iloc[-1]})
metrics = pd.DataFrame(rows).sort_values(['accuracy', 'logloss'], ascending=[False, True])
display(metrics)
metrics.to_csv(RESULT_DIR / 'validation_metrics.csv', index=False)
# 最终方式已由五折交叉验证选定，不根据这张验证比较表再次选择。
print('Selected mode:', best_mode)
print('Confusion matrix: rows=true 0/1; columns=predicted 0/1')
print(confusion_matrix(y_val, selected_prediction))
print('Majority-class baseline accuracy:', np.mean(y_val == pd.Series(y_fit).mode().iloc[0]))

# 下一步骤
final_processor = FeatureProcessor(best_feature_set).fit(features)
X_all = final_processor.transform(features)
X_test = final_processor.transform(test_clean)
final_w, final_history = train_logistic(X_all, y, best_mode, best_lr, epochs=EPOCHS, l2=best_l2)
processed_train = final_processor.transform_table(features)
processed_train.insert(0, 'Survived', y.astype(int))
processed_test = final_processor.transform_table(test_clean)
assert len(processed_train) == 445 and len(processed_test) == 446
assert list(processed_train.columns[1:]) == list(processed_test.columns)
processed_train.to_csv(RESULT_DIR / 'titanic_train_processed.csv', index=False)
processed_test.to_csv(RESULT_DIR / 'titanic_test_processed.csv', index=False)
final_history.to_csv(RESULT_DIR / 'final_training_history.csv', index=False)
display(processed_train.head())

# 下一步骤
test_probability = sigmoid(X_test @ final_w)
test_prediction = (test_probability >= 0.5).astype(int)
submission_path = RESULT_DIR / 'submit.txt'
np.savetxt(submission_path, test_prediction, fmt='%d')
lines = submission_path.read_text().splitlines()
assert len(lines) == 446
assert set(lines).issubset({'0', '1'})
sample_path = DATA_DIR / 'submit_sample.txt'
if sample_path.exists():
    assert len(lines) == len(sample_path.read_text().splitlines())
print('Submission format passed:', submission_path.resolve())
print('Predicted counts:', pd.Series(test_prediction).value_counts().to_dict())
# 概率仅供自己检查，单独保存，不能用此 CSV 替代 submit.txt。
pd.DataFrame({'probability': test_probability, 'prediction': test_prediction}).to_csv(
    RESULT_DIR / 'test_predictions_for_inspection.csv', index=False)
config = {'seed': SEED, 'epochs': EPOCHS, 'l2': best_l2, 'learning_rate': best_lr, 'cv_folds': 5, 'learning_rates': settings,
          'selected_mode': best_mode, 'feature_set': best_feature_set, 'threshold': 0.5,
          'fill_values': {k: str(v) for k, v in final_processor.fill_values.items()}}
(RESULT_DIR / 'experiment_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
# 导出实际年龄填补规则，便于检查和复现。
age_groups = final_processor.age_group_medians.rename('age_median').reset_index()
age_groups.to_csv(RESULT_DIR / 'age_group_medians.csv', index=False)
