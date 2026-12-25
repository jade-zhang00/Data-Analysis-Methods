"""Optional candidate only. Does not overwrite the V8 file."""
from combo import refine
from base import *
if __name__=='__main__':
    x,y,*_=data()
    ids=np.arange(len(x))
    w=refine(x,y,ids,fit(x,y,ids,'single'))
    test=np.load(ROOT/'test_x.npy')
    result=predict(test,w)
    np.testing.assert_allclose(result[:1],predict(test[:1],w),atol=1e-9,rtol=0)
    with (ROOT/'sample_submission.csv').open(encoding='utf-8-sig') as f:
        template=list(csv.reader(f))
    assert [r[0] for r in template[1:]]==list(map(str,range(3389)))
    assert result.shape==(3389,96) and np.isfinite(result).all()
    path=ROOT/'submission_v14.csv'
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f);writer.writerow(template[0])
        for r,row in zip(template[1:],result):
            writer.writerow([r[0]]+[f'{v:.6f}' for v in row])
    with path.open(encoding='utf8') as f:
        rows=list(csv.reader(f))
    assert len(rows)==3390 and all(len(r)==97 for r in rows) and rows[0]==template[0]
    assert all(a[0]==b[0] for a,b in zip(rows,template))
    np.testing.assert_allclose(np.array([r[1:] for r in rows[1:]],float),result,atol=5.1e-7,rtol=0)
    print('Verified',path,w)
