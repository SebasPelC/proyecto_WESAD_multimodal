"""WESAD RESP — reconstrucción a partir de la bitácora 02.
No es el notebook original ni se ha validado contra el CSV histórico.
Ejecutar únicamente con archivos pickle WESAD de origen confiable.
"""
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.integrate import cumulative_trapezoid

FS = 700
SUBJECTS = [f'S{i}' for i in range(2, 18) if i != 12]
NAMES = ['inhalacion', 'exhalacion', 'IE', 'duracion_ciclo', 'stretch', 'tasa', 'volumen_rel']
FEATURES = ['RESP_n_ciclos'] + [f'RESP_{n}_{s}' for n in NAMES for s in ('media', 'std')]

def cycles(x, order=4, prominence_factor=0.1):
    y = sosfiltfilt(butter(order, [0.1, 0.35], btype='bandpass', fs=FS, output='sos'), x)
    prominence = max(float(np.std(y))*prominence_factor, np.finfo(float).eps)
    kwargs = dict(distance=int(FS/0.35), prominence=prominence)
    lows = find_peaks(-y, **kwargs)[0]
    highs = find_peaks(y, **kwargs)[0]
    area = cumulative_trapezoid(y, dx=1/FS, initial=0)
    starts, ends, values = [], [], []
    for a,b in zip(lows[:-1], lows[1:]):
        h = highs[np.searchsorted(highs,a,side='right'):np.searchsorted(highs,b)]
        if not len(h): continue
        p = h[np.argmax(y[h])]
        ti, te = (p-a)/FS, (b-p)/FS
        if ti <= 0 or te <= 0: continue
        duration = ti+te
        starts.append(a); ends.append(b)
        values.append([ti, te, ti/te, duration, y[p]-y[a], 60/duration, area[p]-area[a]-y[a]*ti])
    return np.array(starts), np.array(ends), np.asarray(values).reshape(-1,7)

def extract(path, subject, order, prominence_factor):
    with path.open('rb') as f: data = pickle.load(f, encoding='latin1')
    resp = np.asarray(data['signal']['chest']['Resp'],dtype=float).reshape(-1)
    labels = np.asarray(data['label']).reshape(-1)
    if len(resp)!=len(labels) or not np.isfinite(resp).all():
        raise ValueError(f'{subject}: señal no finita o desalineada')
    bounds = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1])+1, len(labels)]
    w, step = 60*FS, FS//4
    for a,b in zip(bounds[:-1],bounds[1:]):
        label = int(labels[a])
        if label not in (1,2,3) or b-a<w: continue
        starts, ends, vals = cycles(resp[a:b], order, prominence_factor)
        # Ventanas sobre el reloj absoluto del sujeto; no unir tramos.
        first = ((a+step-1)//step)*step
        for t in range(first,b-w+1,step):
            lo = np.searchsorted(starts,t-a,side='left')
            hi = np.searchsorted(ends,t-a+w,side='left')
            v=vals[lo:hi] if hi>lo else vals[:0]
            row = dict(sujeto=subject,t_inicio=t/FS,etiqueta=label,pureza=1.0,RESP_n_ciclos=len(v))
            for k,n in enumerate(NAMES):
                row[f'RESP_{n}_media']=float(v[:,k].mean()) if len(v) else np.nan
                row[f'RESP_{n}_std']=float(v[:,k].std(ddof=0)) if len(v) else np.nan
            yield row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datos',type=Path,default=Path('datos/WESAD'))
    p.add_argument('--salida',type=Path,default=Path('WESAD_RESP_FINAL_PARA_MODELOS.csv'))
    p.add_argument('--sujetos',nargs='+',default=SUBJECTS)
    p.add_argument('--orden',type=int,default=4)
    p.add_argument('--prominencia',type=float,default=0.1)
    args=p.parse_args()
    if args.orden<1 or args.prominencia<=0: p.error('orden y prominencia deben ser positivos')
    rows=[]
    for s in args.sujetos:
        path=args.datos/s/f'{s}.pkl'
        if not path.is_file(): raise FileNotFoundError(path)
        rows.extend(extract(path,s,args.orden,args.prominencia))
        print(f'{s}: {len(rows)} ventanas acumuladas')
    df=pd.DataFrame(rows,columns=['sujeto','t_inicio','etiqueta','pureza']+FEATURES)
    if df.empty: raise ValueError('No se generaron ventanas')
    args.salida.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.salida,index=False)
    print(f'{df.shape}; ventanas sin ciclos: {(df.RESP_n_ciclos==0).sum()}; salida: {args.salida}')

if __name__=='__main__': main()
