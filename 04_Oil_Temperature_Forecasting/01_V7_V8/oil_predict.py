"""变压器油温预测 | Python 3.10+、NumPy、g++，已在 Linux 运行。
与 train_x.npy、train_y.npy、test_x.npy、sample_submission.csv 放在同一目录。
python oil_predict.py --evaluate   复现对照实验并保存留出集评估结果 evaluation.npz
python oil_predict.py      全量训练，生成脚本目录下 output/submission.csv
python oil_predict.py --check  无需训练，核对同目录原提交文件，也可在 --check 后指定 CSV 路径。
输出指标顺序为总体 MAE 和连续四个 24 小时时段的 MAE。
训练日志为轮次（从 0 起）、累计秒数、拟合集中前 256 条的 MAE。
不同 CPU 或数学库的浮点差异可能导致结果略有变化。
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, ctypes, subprocess, tempfile, time, csv
from pathlib import Path

# Fused forward and backward sweeps over eight independent thermal states.
src=r'''
extern "C" void scan(int n,float *x,float *h,float *g){
 for(int i=0;i<n;i++){
 float s[8]={};
 for(int t=0;t<168;t++){
 int k=i*168+t;
 for(int j=0;j<8;j++){
 float a=x[16*k+j+8];
 s[j]=s[j]*a+x[16*k+j];
 h[k*8+j]=s[j];
 }}
 if(g){
 float d[8]={};
 for(int t=167;t>=0;t--){
 int k=i*168+t;
 for(int j=0;j<8;j++){
 float a=x[16*k+j+8];
 d[j]+=g[k*8+j];
 x[16*k+j+8]=t?d[j]*h[(k-1)*8+j]:0;
 x[16*k+j]=d[j];
 d[j]*=a;
 }}
 }
 }}
'''
import argparse
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"

def verify(file):
    with open(ROOT / "sample_submission.csv",encoding="utf-8-sig") as f:
        template=list(csv.reader(f))
    with open(file,encoding="utf-8-sig") as f:
        rows=list(csv.reader(f))
    if len(rows)!=3390 or any(len(row)!=97 for row in rows):
        raise ValueError("应有 3389 行数据，97 列")
    if rows[0]!=template[0] or [r[0] for r in rows]!=[r[0] for r in template]:
        raise ValueError("表头或编号与模板不一致")
    if not np.isfinite(np.array([r[1:] for r in rows[1:]],float)).all():
        raise ValueError("存在非有限值")
    print("检查通过，3389 行、97 列、325344 个有效预测值。文件位置",file)
    print("前两条样本的前 5 小时预测")
    for r in rows[:3]:
        print(", ".join(r[:6]))

def compile_scan():
    global scan
    with tempfile.TemporaryDirectory() as tmp:
        so = tmp + '/scan.so'
        subprocess.run(['g++', '-O3', '-ffast-math', '-shared', '-fPIC', '-x', 'c++', '-', '-o', so], input=src.encode(), check=True)
        scan = ctypes.CDLL(so).scan
        scan.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 3
        scan.restype = None
    
# 逐条追踪运行模式，负荷滞后项在序列左端用首值补齐。
def features(x, delay=True):
    a, b, c, d, v, f = x.transpose(2, 0, 1)
    m = np.take_along_axis(v, np.maximum.accumulate((v != 0) * np.arange(168), axis=1), axis=1)
    cols = [a, b, c, d, m, f, v, np.abs(v), a * a - 1, np.abs(a), a * b, a * m, b * m, f * m]
    if delay:
        for lag in (4, 16):
            l = a[:, np.maximum(np.arange(168) - lag, 0)]
            cols.extend([l, l * l - 1])
    return np.stack(cols + [np.ones_like(a)], 2).astype('f')

# 八个独立门控状态，head 控制是否增加非线性修正层。
def model(X, Y, seed=42, epochs=24, width=24, head=False):
    rng = np.random.default_rng(seed)
    p = X.shape[2]

    def normal(n, k, s):
        return (rng.standard_normal((n, k)) * s).astype('f')
    W = normal(p, width, 0.32)
    U = normal(p + width, 16, 0.045)
    U[-1] = 0
    U[-1, 8:] = np.array([1, 1.45, 1.55, 1.6, 2.3, 2.8, 3.4, 4.4])
    U[0, 0] = 0.5
    U[4, 1] = 0.6
    U[3, 2] = 0.25
    U[5, 6] = 0.12
    U[0, 7] = 0.06
    R = normal(9, 16, 0.3)
    S = normal(16, 1, 0.02)
    params = [W, U] + ([R, S] if head else [])
    mom = [np.zeros_like(w) for w in params]
    var = [w.copy() for w in mom]

    # 同一批次内的样本相互独立。C++ 反向扫描原地将 q 改写为梯度。
    def calc(x, y=None):
        n = len(x)
        x = x.reshape(-1, p)
        hidden = np.tanh(x @ W)
        z = np.concatenate([hidden, x], 1)
        q = z @ U
        gate = 1 / (1 + np.exp(-q[:, 8:]))
        q[:, 8:] = gate
        h = np.empty((n, 168, 8), 'f')
        scan(n, q.ctypes.data, h.ctypes.data, None)
        pred = h[:, 72:].sum(2) + 37
        if head:
            states = np.concatenate([h[:, 72:].reshape(-1, 8) * 0.3, np.ones((n * 96, 1), 'f')], 1)
            t = np.tanh(states @ R)
            pred += (t @ S).reshape(n, 96)
        if y is None:
            return pred
        err = pred - y
        grad = np.zeros_like(h)
        grad[:, 72:] = (err / np.sqrt(err * err + smooth) / (96 * n))[:, :, None]
        extra = []
        if head:
            e = grad[:, 72:, 0].reshape(-1, 1).copy()
            dt = e @ S.T * (1 - t * t)
            extra = [states.T @ dt, t.T @ e]
            grad[:, 72:] += (dt @ R[:8].T).reshape(n, 96, 8) * 0.3
        scan(n, q.ctypes.data, h.ctypes.data, grad.ctypes.data)
        q[:, 8:] *= gate * (1 - gate)
        return [x.T @ (q @ U[:width].T * (1 - hidden ** 2)), z.T @ q] + extra

    def predict(x):
        return np.concatenate([calc(x[i:i + 128]) for i in range(0, len(x), 128)])
    start = time.time()
    step = 0
    for ep in range(epochs):
        lr = 0.003 * (0.025 + 0.975 * (0.5 + 0.5 * np.cos(np.pi * ep / epochs)))
        smooth = 1 if ep < epochs // 3 else 0.05
        for ids in np.array_split(rng.permutation(len(X)), len(X) // 64):
            step += 1
            for w, g, m, v in zip(params, calc(X[ids], Y[ids]), mom, var):
                m *= 0.9
                m += 0.1 * g
                v *= 0.99
                v += 0.01 * g * g
                w -= lr * np.sqrt(1 - 0.99 ** step) / (1 - 0.9 ** step) * m / (np.sqrt(v) + 1e-07)
        if ep % 3 == 0 or ep == epochs - 1:
            print(ep, round(time.time() - start, 2), np.mean(abs(predict(X[:256]) - Y[:256])), flush=True)
    return predict

# 固定拟合、验证、留出样本划分。
def data():
    x = np.load(ROOT / 'train_x.npy')
    y = np.load(ROOT / 'train_y.npy')
    assert x.shape == (13673, 168, 6) and y.shape == (13673, 96)
    ids = np.random.default_rng(42).permutation(len(x))
    tr, va, hold = np.split(ids, [10000, 12000])
    return (x, y, tr, va, hold)

def metric(r):
    return np.r_[abs(r).mean(), abs(r).reshape(-1, 4, 24).mean((0, 2))]

# 依次检查原始指令、实际模式、无滞后门控网络。
def baselines():
    x, y, tr, va, _ = data()
    F = features(x, False)
    for name, arr in [('raw', x), ('mode', F[:, :, :6])]:
        A = np.concatenate([arr[:, 72:], F[:, 72:, -1:]], 2).astype(float)
        T = A[tr].reshape(-1, 7)
        coef = np.linalg.lstsq(T, y[tr].ravel(), rcond=None)[0]
        print(name, metric(A[va] @ coef - y[va]), flush=True)
    pred = model(F[tr], y[tr])
    print('memory', metric(pred(F[va]) - y[va]))

# 评估阶段只使用训练数据，最终阶段使用全量标签拟合。
def run(final=True):
    x, y, tr, va, hold = data()
    F = features(x)
    if final:
        tr = np.arange(len(x))
        test = np.load(ROOT / 'test_x.npy')
        assert test.shape == (3389, 168, 6)
        target = features(test)
    else:
        baselines()
        plain = model(F[tr], y[tr])
        print('lags', metric(plain(F[va]) - y[va]))
        target = F[np.r_[va, hold]]
    outputs = []
    for epochs, head in [(85, False), (65, True)]:
        predict = model(F[tr], y[tr], epochs=epochs, head=head)
        out = predict(target)
        if final:
            np.testing.assert_allclose(out[:1], predict(features(test[:1])), atol=0.0001)
        else:
            print('validation', epochs, metric(out[:len(va)] - y[va]))
        outputs.append(out)
    result = (outputs[0] + outputs[1]) / 2
    if not final:
        print('blend val', metric(result[:len(va)] - y[va]))
        print('blend hold', metric(result[len(va):] - y[hold]))
        np.savez(OUT / 'evaluation.npz', y=y[hold], pred=result[len(va):])
        return
    with open(ROOT / 'sample_submission.csv', encoding='utf-8-sig') as fp:
        rows = list(csv.reader(fp))
    assert rows[0] == ['sample_id'] + [f'y_step_{j}' for j in range(1, 97)]
    assert [r[0] for r in rows[1:]] == list(map(str, range(3389)))
    assert result.shape == (3389, 96) and np.isfinite(result).all()
    with open(OUT / 'submission.csv', 'w', newline='', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(rows[0])
        for row, values in zip(rows[1:], result, strict=True):
            writer.writerow([row[0]] + [f'{v:.6f}' for v in values])
    saved = np.loadtxt(OUT / 'submission.csv', delimiter=',', skiprows=1)
    np.testing.assert_array_equal(saved[:, 0], np.arange(3389))
    np.testing.assert_allclose(saved[:, 1:], result, atol=1e-06, rtol=0)
    print('Verified submission.csv', saved.shape)
    verify(OUT / "submission.csv")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--evaluate", action="store_true", help="仅做离线评估")
    group.add_argument("--check",nargs="?",const=ROOT/"submission.csv",type=Path,help="仅检查指定文件，默认检查脚本旁的原提交文件")
    args=parser.parse_args()
    if args.check:
        verify(args.check.resolve())
    else:
        OUT.mkdir(exist_ok=True)
        print("输出位置",OUT/("evaluation.npz" if args.evaluate else "submission.csv"),flush=True)
        compile_scan()
        run(not args.evaluate)
