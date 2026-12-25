#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验三 V5：CLIP 零样本 + 冻结视觉特征线性探测 + 公开类别配额（Mac/MPS）。

数据：train.csv, sample_submission.csv, classes.csv, train.zip, test.zip
运行：
    python -m pip install -U open_clip_torch scikit-learn scipy pillow pandas numpy torch torchvision
    python run_experiment3_v5_clip.py --dry-run
    python run_experiment3_v5_clip.py

模型：OpenAI CLIP ViT-B/16（首次运行需联网下载官方预训练权重）。
仅使用题目所给 378 张有标签图片训练线性分类器；不会额外下载 CIFAR-10 标签数据。
每张图片提取一次冻结 CLIP 特征，保存在 experiment3_v5_clip_results/ 下供复用。

重要：验证均值是训练数据的交叉验证估计，并非隐藏测试集成绩。
      固定配额来自题目公开的“训练/测试类别数量相同”这一信息；不读取测试标签。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'experiment3_v5_clip_results'
CLASS_NAMES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog',
               'frog', 'horse', 'ship', 'truck')
CLASS_PHRASES = ('an airplane', 'a car', 'a bird', 'a cat', 'a deer',
                 'a dog', 'a frog', 'a horse', 'a ship', 'a truck')
PROMPT_TEMPLATES = (
    'a photo of {}.',
    'a blurry photo of {}.',
    'a low resolution photo of {}.',
    'a small photo of {}.',
)
LABELS = np.arange(10)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(requested: str):
    if requested != 'auto':
        d = torch.device(requested)
        if d.type == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('指定了 mps，但 torch.backends.mps.is_available() 为 False')
        return d
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_data():
    for fn in ('train.csv', 'classes.csv', 'sample_submission.csv'):
        if not (ROOT / fn).exists():
            raise FileNotFoundError(f'找不到 {fn}。请把脚本放到之前 student_package 的数据目录。')
    train = pd.read_csv(ROOT / 'train.csv', dtype={'image_id': str})
    sample = pd.read_csv(ROOT / 'sample_submission.csv', dtype={'image_id': str})
    cls = pd.read_csv(ROOT / 'classes.csv')
    if list(train.columns) != ['image_id', 'label']:
        raise ValueError(f'train.csv 列名不是 image_id,label: {list(train.columns)}')
    if not {'image_id', 'label'}.issubset(sample.columns):
        raise ValueError('sample_submission.csv 缺少 image_id 或 label')
    if cls.sort_values('label')['class'].tolist() != list(CLASS_NAMES):
        raise ValueError('classes.csv 类别及其编号与预期不一致')
    if len(train) != 378 or len(sample) != 378:
        raise ValueError(f'期待训练/测试均378张，实际 {len(train)}/{len(sample)}')
    if not train.image_id.is_unique or not sample.image_id.is_unique:
        raise ValueError('图片 ID 有重复')
    y = pd.to_numeric(train['label'], errors='raise').astype(int).to_numpy()
    if not np.isin(y, LABELS).all():
        raise ValueError('训练标签必须在0..9之间')
    counts = np.bincount(y, minlength=10)
    if np.min(counts) < 5:
        raise ValueError('最少类别不足5张，无法进行默认5折分层交叉验证')
    return train, sample, y, counts


def ensure_images(folder: str, frame: pd.DataFrame):
    dest = ROOT / folder
    dest.mkdir(exist_ok=True)
    expected = [str(z) + '.png' for z in frame.image_id]
    missing = [name for name in expected if not (dest / name).is_file()]
    if missing:
        archive = ROOT / (folder + '.zip')
        if not archive.exists():
            raise FileNotFoundError(f'{folder} 缺少 {len(missing)} 张图片，且找不到 {archive}')
        with zipfile.ZipFile(archive) as z:
            # 只提取 CSV 中的指定文件，不从 ZIP 解压可疑路径或 macOS 元数据。
            zipmap = {Path(n).name: n for n in z.namelist()
                      if n.startswith(folder + '/') and n.lower().endswith('.png')
                      and '__MACOSX' not in n and '/._' not in n}
            for fname in missing:
                member = zipmap.get(fname)
                if member is None:
                    raise FileNotFoundError(f'{archive} 中找不到 {fname}')
                with z.open(member) as src, (dest / fname).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
    for fname in expected:
        path = dest / fname
        if not path.exists():
            raise FileNotFoundError(path)
        with Image.open(path) as im:
            if im.size != (32, 32):
                raise ValueError(f'图片不是32x32: {path}, got {im.size}')
    return dest


class ClipImages(Dataset):
    def __init__(self, frame, folder, preprocess):
        self.image_ids = frame.image_id.astype(str).tolist()
        self.folder = ROOT / folder
        self.preprocess = preprocess

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, i):
        with Image.open(self.folder / (self.image_ids[i] + '.png')) as im:
            return self.preprocess(im.convert('RGB'))


def norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def features_from_loader(model, loader, device):
    original, flipped = [], []
    model.eval()
    with torch.inference_mode():
        for bi, x in enumerate(loader, 1):
            x = x.to(device)
            o = model.encode_image(x).float().cpu().numpy()
            f = model.encode_image(torch.flip(x, dims=(-1,))).float().cpu().numpy()
            original.append(norm(o))
            flipped.append(norm(f))
            if bi % 5 == 0:
                print(f'  已处理 {min(bi * loader.batch_size, len(loader.dataset))}/{len(loader.dataset)} 张', flush=True)
    return np.concatenate(original), np.concatenate(flipped)


def extract_all(train, sample, args, device):
    cache = RESULTS / f'features_{args.model.replace("/", "_")}_{args.weights.replace("/", "_")}.npz'
    if cache.is_file() and not args.rebuild_features:
        z = np.load(cache)
        if (np.array_equal(z['train_ids'], train.image_id.to_numpy())
                and np.array_equal(z['test_ids'], sample.image_id.to_numpy())
                and z['orig_train'].shape[0] == 378
                and z['text_features'].shape[0] == 10):
            print('读取已缓存CLIP特征，不再下载权重或重复推理:', cache)
            return {k: z[k] for k in ('orig_train', 'flip_train', 'orig_test',
                                       'flip_test', 'text_features', 'logit_scale')}
        raise ValueError('缓存图片ID与当前CSV不一致，请加 --rebuild-features 重新提取')
    try:
        import open_clip
    except ImportError as e:
        raise ImportError('缺少 open_clip，请在当前虚拟环境运行: python -m pip install open_clip_torch') from e
    print('加载预训练模型:', args.model, args.weights, '(首次需要联网)', flush=True)
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            args.model, pretrained=args.weights
        )
    except Exception as e:
        raise RuntimeError('CLIP权重下载/加载失败。确认网络，或试 --model ViT-B-32 --weights openai。') from e
    model = model.to(device).eval()
    bs = args.batch_size
    train_loader = DataLoader(ClipImages(train, 'train', preprocess),
                              batch_size=bs, num_workers=0, shuffle=False)
    test_loader = DataLoader(ClipImages(sample, 'test', preprocess),
                             batch_size=bs, num_workers=0, shuffle=False)
    print('提取训练集CLIP特征...', flush=True)
    f_train, ff_train = features_from_loader(model, train_loader, device)
    print('提取测试集CLIP特征...', flush=True)
    f_test, ff_test = features_from_loader(model, test_loader, device)
    print('编码类别描述文本...', flush=True)
    tokenizer = open_clip.get_tokenizer(args.model)
    texts = [tmpl.format(phrase) for phrase in CLASS_PHRASES for tmpl in PROMPT_TEMPLATES]
    tokens = tokenizer(texts).to(device)
    with torch.inference_mode():
        embeddings = model.encode_text(tokens).float().cpu().numpy()
    embeddings = norm(embeddings).reshape(10, len(PROMPT_TEMPLATES), -1)
    text_features = norm(embeddings.mean(axis=1))
    learned_scale = float(model.logit_scale.exp().detach().cpu())
    result = {
        'orig_train': f_train, 'flip_train': ff_train,
        'orig_test': f_test, 'flip_test': ff_test,
        'text_features': text_features, 'logit_scale': np.array(learned_scale),
    }
    np.savez_compressed(cache, **result, train_ids=train.image_id.to_numpy(),
                        test_ids=sample.image_id.to_numpy())
    del model
    if device.type == 'mps' and hasattr(torch.mps, 'empty_cache'):
        torch.mps.empty_cache()
    print('CLIP特征已缓存:', cache)
    return result


def f1(y, pred):
    return float(f1_score(y, pred, average='macro', labels=LABELS, zero_division=0))


def quotas_from_prior(counts, n):
    raw = np.asarray(counts, float) / np.sum(counts) * int(n)
    q = np.floor(raw).astype(int)
    rem = int(n) - int(q.sum())
    # 最大余数法；此处只用全局公开类别比例，不查询当前验证折的类别标签。
    order = np.argsort(-(raw - q), kind='stable')
    q[order[:rem]] += 1
    assert q.sum() == n and np.all(q >= 0)
    return q


def quota_assignment(probs, quotas, objective='log'):
    """已知各类最终预测数量的匈牙利分配。

    objective='log': 最大化 sum_i log P(y_i=chosen_i|x_i)
    objective='macro': 最大化 sum_i P(y_i=chosen_i|x_i)/N_{chosen_i}
                      在概率准确时近似最大化期望Macro-F1 (因为预测数=真实数)。
    """
    probs = np.asarray(probs, dtype=float)
    quotas = np.asarray(quotas, dtype=int)
    n, k = probs.shape
    if k != len(quotas) or quotas.sum() != n or np.any(quotas < 0):
        raise ValueError('配额总数/类别数不匹配')
    slots = np.repeat(np.arange(k), quotas)
    p = np.maximum(probs[:, slots], 1e-12)
    if objective == 'log':
        cost = -np.log(p)
    elif objective == 'macro':
        cost = -p / np.maximum(quotas[slots], 1)
    else:
        raise ValueError('未知的配额目标')
    row, col = linear_sum_assignment(cost)
    pred = np.empty(n, dtype=int)
    pred[row] = slots[col]
    assert np.array_equal(np.bincount(pred, minlength=k), quotas)
    return pred


def make_lr(C, balanced):
    # 每折只在训练子集上拟合StandardScaler，防止预处理信息泄漏。
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(C), class_weight='balanced' if balanced else None,
                           solver='lbfgs', max_iter=1500, random_state=42),
    )


def get_base_candidates(f, y, counts, args):
    text = f['text_features']
    scale = min(float(f['logit_scale']), 100.0)  # 使用预训练CLIP学到的logit scale
    xtr = norm(f['orig_train'])
    xtr_tta = norm(f['orig_train'] + f['flip_train'])
    xte = norm(f['orig_test'])
    xte_tta = norm(f['orig_test'] + f['flip_test'])
    zs_train = {
        'zs_original': softmax(scale * xtr @ text.T, axis=1),
        'zs_tta': softmax(scale * xtr_tta @ text.T, axis=1),
    }
    zs_test = {
        'zs_original': softmax(scale * xte @ text.T, axis=1),
        'zs_tta': softmax(scale * xte_tta @ text.T, axis=1),
    }
    split = list(StratifiedKFold(n_splits=args.folds, shuffle=True,
                                random_state=args.seed).split(xtr_tta, y))
    base_candidates = {}
    for name, p in zs_train.items():
        base_candidates[name] = {'oof_probs': p, 'mode': 'zs', 'test_probs': zs_test[name]}
    for C in (1., 10.):
        for balanced in (False, True):
            key = f'probe_C{int(C)}_{"balanced" if balanced else "plain"}'
            oof = np.zeros((len(y), 10), dtype=np.float64)
            for fold, (itr, iva) in enumerate(split, 1):
                clf = make_lr(C, balanced)
                clf.fit(xtr_tta[itr], y[itr])
                p = clf.predict_proba(xtr_tta[iva])
                # Stratified folds均含十类；仍检查classes_，避免概率列顺序错位。
                if not np.array_equal(clf[-1].classes_, LABELS):
                    raise RuntimeError('某折Logistic Regression训练集缺少类别')
                oof[iva] = p
            base_candidates[key] = {'oof_probs': oof, 'mode': 'probe',
                                    'C': C, 'balanced': balanced}
            blend = f'blend50_{key}'
            base_candidates[blend] = {
                'oof_probs': 0.5 * oof + 0.5 * zs_train['zs_tta'],
                'mode': 'blend', 'C': C, 'balanced': balanced,
            }
    return base_candidates, split, xtr_tta, xte_tta


def evaluate_all(candidates, splits, y, counts):
    fold_rows = []
    candidate_oof_rows = []
    for name, item in candidates.items():
        probs = item['oof_probs']
        if probs.shape != (len(y), 10):
            raise ValueError(f'候选{name}的OOF概率shape不正确')
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError(f'候选{name}的OOF概率不归一化')
        for fold, (itr, iva) in enumerate(splits, 1):
            p, truth = probs[iva], y[iva]
            # 仅使用该折训练子集推算验证集配额，避免借助留出折的标签分布。
            train_fold_counts = np.bincount(y[itr], minlength=10)
            quotas = quotas_from_prior(train_fold_counts, len(iva))
            methods = {
                'argmax': p.argmax(axis=1),
                'quota_log': quota_assignment(p, quotas, 'log'),
                'quota_macro': quota_assignment(p, quotas, 'macro'),
            }
            for method, pred in methods.items():
                fold_rows.append({
                    'candidate': name, 'method': method, 'fold': fold,
                    'macro_f1': f1(truth, pred),
                    'accuracy': float(accuracy_score(truth, pred)),
                    'n_validation': len(iva)
                })
                for idx, yp in zip(iva, pred):
                    candidate_oof_rows.append({'index': int(idx), 'candidate': name,
                                               'method': method, 'fold': fold,
                                               'true_label': int(y[idx]), 'pred_label': int(yp)})
    fold_df = pd.DataFrame(fold_rows)
    oof_df = pd.DataFrame(candidate_oof_rows)
    summary = (fold_df.groupby(['candidate','method'], as_index=False)
               .agg(mean_fold_f1=('macro_f1','mean'), std_fold_f1=('macro_f1','std'),
                    mean_accuracy=('accuracy','mean')))
    summary = summary.sort_values(['mean_fold_f1', 'mean_accuracy'], ascending=False)
    return summary, fold_df, oof_df


def choose_candidate(summary, min_gain):
    # 首先筛选所有不强制配额的候选，再比较所有候选中最好的配额方案。
    # 不要仅在“argmax最好”的同一个基础分类器内选择，否则会漏掉
    # 另一个基础模型+配额明显更优的情形。
    raw = summary[summary.method == 'argmax'].sort_values('mean_fold_f1', ascending=False)
    top_raw = raw.iloc[0]
    best_base = str(top_raw['candidate'])
    best_raw = float(top_raw['mean_fold_f1'])
    quota = summary[summary.method != 'argmax'].sort_values('mean_fold_f1', ascending=False)
    top_quota = quota.iloc[0]
    if float(top_quota['mean_fold_f1']) >= best_raw + min_gain:
        return str(top_quota['candidate']), str(top_quota['method']), float(top_quota['mean_fold_f1'])
    # 如果配额只带来微弱优势，则优先更简单、较稳健的argmax。
    return best_base, 'argmax', best_raw


def test_probs_for_selected(selected, candidates, features, xtr, xte, y):
    item = candidates[selected]
    if item['mode'] == 'zs':
        return np.asarray(item['test_probs'], float)
    clf = make_lr(item['C'], item['balanced'])
    clf.fit(xtr, y)
    p_probe = clf.predict_proba(xte)
    if not np.array_equal(clf[-1].classes_, LABELS):
        raise RuntimeError('最终线性分类器类别顺序不正确')
    if item['mode'] == 'probe':
        return p_probe
    if item['mode'] == 'blend':
        text = features['text_features']
        scale = min(float(features['logit_scale']), 100.0)
        zs_test = softmax(scale * norm(xte) @ text.T, axis=1)
        return 0.5 * p_probe + 0.5 * zs_test
    raise ValueError(item['mode'])


def save_submission(sample, preds, filename):
    df = sample[['image_id']].copy()
    df['label'] = np.asarray(preds, int)
    if (len(df) != 378 or not df.image_id.equals(sample.image_id)
            or not df.image_id.is_unique or not df.label.between(0, 9).all()):
        raise ValueError(f'{filename} 格式检查失败')
    dest = ROOT / filename
    df.to_csv(dest, index=False)
    return dest


def check_quota_synthetic():
    counts = np.array([56,100,42,10,24,13,18,8,75,32])
    n = int(counts.sum())
    assert np.array_equal(quotas_from_prior(counts, n), counts)
    z = np.random.default_rng(42).dirichlet(np.ones(10), size=n)
    for method in ('log', 'macro'):
        pred = quota_assignment(z, counts, method)
        assert np.array_equal(np.bincount(pred, minlength=10), counts)
    print('Hungarian分配与类别配额单元测试通过')


def main():
    parser = argparse.ArgumentParser(description='实验三V5 CLIP小样本长尾分类')
    parser.add_argument('--model', default='ViT-B-16', help='默认ViT-B-16；Mac内存较少可用ViT-B-32')
    parser.add_argument('--weights', default='openai', help='OpenCLIP预训练权重名称，默认openai')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--folds', type=int, choices=(3,5), default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('auto','cpu','mps','cuda'), default='auto')
    parser.add_argument('--min-gain', type=float, default=0.01,
                        help='后处理相比argmax至少提升的折均Macro-F1，默认0.01')
    parser.add_argument('--dry-run', action='store_true', help='只检查数据/配额，不加载CLIP')
    parser.add_argument('--rebuild-features', action='store_true', help='重新提取CLIP特征')
    args = parser.parse_args()
    if args.batch_size < 1 or args.min_gain < 0:
        parser.error('batch-size必须>0，min-gain必须>=0')
    set_seed(args.seed)
    RESULTS.mkdir(exist_ok=True)
    train, sample, y, counts = load_data()
    ensure_images('train', train)
    ensure_images('test', sample)
    print('训练/测试:',len(train),len(sample),' 类别数量:',counts.tolist())
    print('评分：10个类别F1的算术平均，不是总体Accuracy')
    check_quota_synthetic()
    if args.dry_run:
        print('数据检查结束，无需下载预训练权重。')
        return
    device = choose_device(args.device)
    print('设备:', device, '模型:', args.model, '权重:', args.weights, flush=True)
    data = extract_all(train, sample, args, device)
    candidates, splits, xtr, xte = get_base_candidates(data, y, counts, args)
    summary, fold_detail, oof_df = evaluate_all(candidates, splits, y, counts)
    summary.to_csv(RESULTS / 'v5_cv_comparison.csv', index=False)
    fold_detail.to_csv(RESULTS / 'v5_fold_results.csv', index=False)
    oof_df.to_csv(RESULTS / 'v5_oof_predictions.csv', index=False)
    print('\n============ V5交叉验证全部方案 ============')
    print(summary.to_string(index=False, float_format=lambda z: f'{z:.4f}'))
    chosen_base, chosen_method, chosen_score = choose_candidate(summary, args.min_gain)
    print('\n选择的基础方案:', chosen_base, '后处理:', chosen_method,
          '折均F1:', round(chosen_score, 5))
    p_test = test_probs_for_selected(chosen_base, candidates, data, xtr, xte, y)
    np.savez_compressed(RESULTS / 'v5_test_probs.npz', probs=p_test,
                        image_ids=sample.image_id.to_numpy())
    raw_pred = p_test.argmax(axis=1)
    quota_log_pred = quota_assignment(p_test, counts, 'log')
    quota_macro_pred = quota_assignment(p_test, counts, 'macro')
    pred_map = {'argmax': raw_pred, 'quota_log': quota_log_pred, 'quota_macro': quota_macro_pred}
    selected_pred = pred_map[chosen_method]
    save_submission(sample, raw_pred, 'submission_v5_raw.csv')
    save_submission(sample, quota_log_pred, 'submission_v5_quota_log.csv')
    save_submission(sample, quota_macro_pred, 'submission_v5_quota_macro.csv')
    chosen_dest = save_submission(sample, selected_pred, 'submission_v5_selected.csv')
    # 也输出纯CLIP零样本版作为独立候选，便于分析。
    zt = softmax(min(float(data['logit_scale']),100.0) *
                 norm(data['orig_test'] + data['flip_test']) @ data['text_features'].T, axis=1)
    save_submission(sample, zt.argmax(axis=1), 'submission_v5_zeroshot.csv')
    test_dist = pd.DataFrame({'label': LABELS, 'class': CLASS_NAMES, 'expected': counts,
                             'argmax': np.bincount(raw_pred,minlength=10),
                             'quota_log': np.bincount(quota_log_pred,minlength=10),
                             'quota_macro': np.bincount(quota_macro_pred,minlength=10)})
    test_dist.to_csv(RESULTS / 'v5_test_distribution.csv', index=False)
    # 选择的OOF方法逐类F1、混淆表：评价报告可直接使用，全部来自有标签数据。
    sub = oof_df[(oof_df.candidate == chosen_base)&(oof_df.method == chosen_method)].sort_values('index')
    assert len(sub)==len(train) and np.array_equal(sub['index'].to_numpy(),np.arange(len(train)))
    (RESULTS / 'v5_selected_oof_classification_report.txt').write_text(
        classification_report(sub.true_label, sub.pred_label, labels=LABELS,
                              target_names=CLASS_NAMES, zero_division=0), encoding='utf-8')
    pd.DataFrame(classification_report(sub.true_label, sub.pred_label, labels=LABELS,
                                      target_names=CLASS_NAMES, output_dict=True, zero_division=0)).T.to_csv(
        RESULTS/'v5_selected_oof_classwise.csv')
    metadata = {'selected_base': chosen_base, 'selected_postprocess': chosen_method,
                'selected_mean_fold_macro_f1': chosen_score,
                'selected_pooled_oof_macro_f1': f1(sub.true_label, sub.pred_label),
                'folds': args.folds, 'seed': args.seed, 'model': args.model,
                'weights': args.weights, 'batch_size': args.batch_size,
                'input_resolution': 'OpenCLIP official preprocess (usually 224x224)',
                'external_supervised_CIFAR10_labels_used': False,
                'uses_public_test_class_quota': chosen_method.startswith('quota'),
                'note':'验证分数不是隐藏测试集得分；不同方案通过同一训练集CV比较。'}
    (RESULTS / 'v5_selection.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n===== 完成 =====')
    print('候选提交文件:', chosen_dest)
    print('CV结果:', RESULTS / 'v5_cv_comparison.csv')
    print('提交分布:', RESULTS / 'v5_test_distribution.csv')
    print('注意：只选择一个CSV正式提交，正式提交前与老师核实允许使用外部预训练权重。')


if __name__ == '__main__':
    main()
