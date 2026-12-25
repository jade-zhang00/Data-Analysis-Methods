"""实验三长尾分类：ResNet18 消融实验 + 分层K折 + 全量训练 (Apple Silicon MPS).

依赖: torch torchvision numpy pandas scikit-learn matplotlib pillow
运行: python run_experiment3_optimized.py
更稳健但更耗时: python run_experiment3_optimized.py --folds 5
仅进行交叉验证: python run_experiment3_optimized.py --no-final

旧版 submission.csv 和 results/ 不会被覆盖。
"""
import argparse
import csv
import json
import random
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
LABELS = list(range(10))
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
# 四组固定学习率和最大Epoch的消融实验；区别仅为增强/均衡采样开关。
CONFIGS = [
    ('baseline', False, False),
    ('augmentation_only', True, False),
    ('sampler_only', False, True),
    ('augmentation_sampler', True, True),
]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def unpack_pngs(folder):
    target = ROOT / folder
    target.mkdir(exist_ok=True)
    existing = list(target.glob('*.png'))
    if len(existing) == 378:
        return
    archive = ROOT / (folder + '.zip')
    if not archive.exists():
        raise FileNotFoundError(f'找不到 {archive}。请把压缩包放到本脚本同目录。')
    with zipfile.ZipFile(archive) as z:
        entries = [n for n in z.namelist()
                   if n.startswith(folder + '/') and n.lower().endswith('.png')
                   and '/._' not in n and '__MACOSX' not in n]
        for entry in entries:
            with z.open(entry) as src, (target / Path(entry).name).open('wb') as dst:
                shutil.copyfileobj(src, dst)
    if len(list(target.glob('*.png'))) != 378:
        raise ValueError(f'{folder} 图片不是378张，请检查压缩包。')


BASE_TRANSFORM = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
AUG_TRANSFORM = transforms.Compose([
    transforms.Resize((104, 104)),
    transforms.RandomCrop((96, 96), padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class ImageData(Dataset):
    def __init__(self, frame, folder, transform):
        self.data = frame.reset_index(drop=True)
        self.folder = folder
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        path = ROOT / self.folder / (str(row['image_id']) + '.png')
        with Image.open(path) as img:
            x = self.transform(img.convert('RGB'))
        y = int(row['label']) if 'label' in self.data.columns else -1
        return x, y


def train_loader(frame, augment, balance, batch_size, seed):
    ds = ImageData(frame, 'train', AUG_TRANSFORM if augment else BASE_TRANSFORM)
    generator = torch.Generator().manual_seed(seed)
    if balance:
        # 重要：仅使用当前折的训练集标签计算频数，绝不使用验证集或测试集。
        counts = np.bincount(frame['label'].to_numpy(), minlength=10)
        weights = 1.0 / np.sqrt(counts[frame['label'].to_numpy()])
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(ds), replacement=True, generator=generator
        )
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      generator=generator, num_workers=0)


def eval_loader(frame, folder, batch_size):
    return DataLoader(ImageData(frame, folder, BASE_TRANSFORM),
                      batch_size=batch_size, shuffle=False, num_workers=0)


def make_model(device):
    # 如首次使用，需要联网下载ImageNet权重。
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        ys.extend(y.numpy().tolist())
    return np.asarray(ys), np.asarray(ps)


def metrics(y_true, y_pred):
    return {
        'macro_f1': float(f1_score(y_true, y_pred, labels=LABELS,
                                   average='macro', zero_division=0)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
    }


def fit_one(frame_train, frame_val, config, device, args, seed, name, out_dir, class_names):
    augment, balance = config
    seed_all(seed)
    model = make_model(device)
    loader = train_loader(frame_train, augment, balance, args.batch_size, seed)
    vloader = eval_loader(frame_val, 'train', args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    best_f1, best_epoch, best_preds = -1.0, 0, None
    best_acc = 0.0
    log_rows = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            seen += len(y)
        scheduler.step()
        true, pred = evaluate(model, vloader, device)
        score = metrics(true, pred)
        log_rows.append({
            'config': name, 'epoch': epoch, 'train_loss': total_loss / seen,
            'val_macro_f1': score['macro_f1'], 'val_accuracy': score['accuracy']
        })
        if score['macro_f1'] > best_f1:  # Tie: use earlier epoch consistently.
            best_f1, best_epoch = score['macro_f1'], epoch
            best_acc = score['accuracy']
            best_preds = pred.copy()
        print(f'  {name} epoch {epoch:02d}/{args.epochs} '
              f'loss={total_loss/seen:.4f} F1={score["macro_f1"]:.4f} '
              f'acc={score["accuracy"]:.4f}', flush=True)
    pd.DataFrame(log_rows).to_csv(out_dir / (name + '_history.csv'), index=False)
    (out_dir / (name + '_classification_report.txt')).write_text(
        classification_report(frame_val['label'].to_numpy(), best_preds,
                              labels=LABELS, target_names=class_names, zero_division=0),
        encoding='utf-8'
    )
    cm = confusion_matrix(frame_val['label'].to_numpy(), best_preds, labels=LABELS)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        out_dir / (name + '_confusion_matrix.csv'), encoding='utf-8-sig')
    return best_epoch, best_f1, best_acc, best_preds


def fit_final(full_train, chosen_name, chosen_config, epochs, device, args, out):
    augment, balance = chosen_config
    seed_all(args.seed + 9999)
    model = make_model(device)
    loader = train_loader(full_train, augment, balance, args.batch_size, args.seed + 9999)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(y)
            seen += len(y)
        schedule.step()
        history.append({'epoch': epoch, 'train_loss': total / seen})
        print(f'  full train epoch {epoch:02d}/{epochs}: loss={total/seen:.4f}', flush=True)
    pd.DataFrame(history).to_csv(out / 'full_training_history.csv', index=False)
    torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                'chosen_config': chosen_name, 'epochs': epochs}, out / 'final_model.pth')
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folds', type=int, choices=[3, 5], default=3,
                   help='分层交叉验证折数，默认3，建议性能允许时5')
    p.add_argument('--epochs', type=int, default=12,
                   help='四组消融实验的统一最大训练轮数')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-final', action='store_true',
                   help='仅完成交叉验证，不训练全量模型或预测测试集')
    args = p.parse_args()
    if args.epochs < 1:
        p.error('--epochs 必须大于等于1')
    out = ROOT / 'experiment4_results'
    out.mkdir(exist_ok=True)
    with (out / 'settings.json').open('w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    seed_all(args.seed)
    device = choose_device()
    print('设备:', device, ' PyTorch:', torch.__version__, flush=True)
    if device.type == 'cpu':
        print('警告：当前未启用Mac MPS加速，可先检查torch.backends.mps.is_available()。')
    unpack_pngs('train')
    unpack_pngs('test')
    train_df = pd.read_csv(ROOT / 'train.csv', dtype={'image_id': str})
    sample = pd.read_csv(ROOT / 'sample_submission.csv', dtype={'image_id': str})
    cls = pd.read_csv(ROOT / 'classes.csv')
    class_names = cls.sort_values('label')['class'].tolist()
    assert len(class_names) == 10 and len(train_df) == 378 and len(sample) == 378
    assert set(train_df['label'].unique()) == set(LABELS)
    assert train_df['image_id'].is_unique and sample['image_id'].is_unique
    for folder, frame in [('train', train_df), ('test', sample)]:
        missing = [x for x in frame['image_id'] if not (ROOT / folder / f'{x}.png').exists()]
        if missing:
            raise ValueError(f'{folder} 缺少图片，例如 {missing[:3]}')
    train_df['label'].value_counts().sort_index().rename('count').to_csv(
        out / 'class_counts.csv', header=True)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_rows, oof_rows, fold_detail = [], [], []
    all_indices = list(splitter.split(train_df, train_df['label']))
    for fold, (tr_idx, va_idx) in enumerate(all_indices, start=1):
        subdir = out / f'fold_{fold}'
        subdir.mkdir(exist_ok=True)
        tr = train_df.iloc[tr_idx].reset_index(drop=True)
        va = train_df.iloc[va_idx].reset_index(drop=True)
        pd.DataFrame({'image_id': va['image_id'], 'label': va['label']}).to_csv(
            subdir / 'validation_ids.csv', index=False)
        print(f'\n===== Fold {fold}/{args.folds}, train {len(tr)}, validation {len(va)} =====')
        for config_name, augment, balance in CONFIGS:
            print(f'\n--- {config_name} (augment={augment}, sampler={balance}) ---')
            # 对同一折的全部配置使用相同初始随机种子和预训练权重。
            # 但训练时的随机抽样轨迹可能不同，仍建议看折间稳定性。
            version_seed = args.seed + fold * 100
            filename = config_name
            epoch, f1, acc, pred = fit_one(
                tr, va, (augment, balance), device, args, version_seed,
                filename, subdir, class_names
            )
            fold_rows.append({'config': config_name, 'fold': fold,
                              'best_epoch': epoch, 'macro_f1': f1,
                              'accuracy': acc, 'augment': augment, 'sampler': balance})
            for image_id, yt, yp in zip(va['image_id'], va['label'], pred):
                oof_rows.append({'config': config_name, 'fold': fold,
                                 'image_id': image_id, 'true_label': int(yt),
                                 'pred_label': int(yp)})
            print(f'BEST fold={fold} {config_name}: epoch={epoch} F1={f1:.4f} acc={acc:.4f}')
    results = pd.DataFrame(fold_rows)
    results.to_csv(out / 'cv_fold_results.csv', index=False)
    oof = pd.DataFrame(oof_rows)
    oof.to_csv(out / 'out_of_fold_predictions.csv', index=False)
    summary = results.groupby('config', sort=False).agg(
        mean_macro_f1=('macro_f1', 'mean'),
        std_macro_f1=('macro_f1', 'std'),
        mean_accuracy=('accuracy', 'mean'),
        median_best_epoch=('best_epoch', 'median'),
    ).reset_index()
    summary['std_macro_f1'] = summary['std_macro_f1'].fillna(0.0)
    summary = summary.sort_values('mean_macro_f1', ascending=False, kind='stable')
    summary.to_csv(out / 'cv_summary.csv', index=False)
    for name, _, _ in CONFIGS:
        x = oof[oof['config'] == name]
        # 每个训练图片在该配置的OOF中必须恰好有一条记录。
        assert len(x) == len(train_df) and x.image_id.is_unique
        report = classification_report(
            x.true_label, x.pred_label, labels=LABELS,
            target_names=class_names, output_dict=True, zero_division=0
        )
        pd.DataFrame(report).transpose().to_csv(out / f'{name}_oof_classification_report.csv')
        cm = confusion_matrix(x.true_label, x.pred_label, labels=LABELS)
        pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
            out / f'{name}_oof_confusion_matrix.csv', encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(10, 5))
    plot = summary.sort_values('mean_macro_f1')
    ax.barh(plot['config'], plot['mean_macro_f1'], xerr=plot['std_macro_f1'], capsize=4)
    ax.set_xlabel('Mean validation Macro-F1 (across folds)')
    ax.set_title('Ablation study: stratified cross-validation')
    fig.tight_layout()
    fig.savefig(out / 'ablation_comparison.png', dpi=180)
    plt.close(fig)
    chosen_name = str(summary.iloc[0]['config'])
    chosen_config = next((aug, bal) for name, aug, bal in CONFIGS if name == chosen_name)
    # 训练轮数由选中配置在各折最佳Epoch的中位数决定；不会查看测试标签。
    n_epochs = max(1, int(np.rint(results.loc[results.config == chosen_name, 'best_epoch'].median())))
    print('\n======== 交叉验证汇总 ========\n', summary.to_string(index=False))
    print('选中配置:', chosen_name, '全量训练轮数:', n_epochs)
    (out / 'selected_config.txt').write_text(
        f'Chosen: {chosen_name}\nMean fold Macro-F1: {summary.iloc[0]["mean_macro_f1"]:.5f}'
        f'\nFold std: {summary.iloc[0]["std_macro_f1"]:.5f}'
        f'\nFull-data epochs: {n_epochs}'
        '\nThese are cross-validation estimates, NOT hidden-test scores.\n',
        encoding='utf-8'
    )
    if args.no_final:
        print('使用 --no-final，已跳过全量训练和测试预测。')
        return
    print(f'\n======== 全部378张训练图片重训 {chosen_name} ========')
    final_model = fit_final(train_df, chosen_name, chosen_config, n_epochs, device, args, out)
    tloader = eval_loader(sample, 'test', args.batch_size)
    _, pred = evaluate(final_model, tloader, device)
    submission = sample[['image_id']].copy()
    submission['label'] = pred.astype(int)
    assert len(submission) == 378 and submission.image_id.equals(sample.image_id)
    assert submission.label.between(0, 9).all() and submission.image_id.is_unique
    submission.to_csv(ROOT / 'submission_optimized.csv', index=False)
    submission.label.value_counts().sort_index().rename('predicted_count').to_csv(
        out / 'test_predicted_class_counts.csv')
    print('\n完成！')
    print('比较结果:', out / 'cv_summary.csv')
    print('各类别分析:', out / f'{chosen_name}_oof_classification_report.csv')
    print('新预测文件:', ROOT / 'submission_optimized.csv')
    print('注意：旧的 submission.csv 不会被覆盖，且隐藏测试集成绩未知。')


if __name__ == '__main__':
    main()
