"""Kauzalne indikatory: kazda hodnota v riadku t pouziva iba data do uzavretia sviecky t."""
import numpy as np, pandas as pd
def ema(s,n): return s.ewm(span=n,adjust=False,min_periods=n).mean()
def wilder(s,n): return s.ewm(alpha=1/n,adjust=False,min_periods=n).mean()
def rsi(c,n):
    d=c.diff(); u=wilder(d.clip(lower=0),n); dn=wilder((-d).clip(lower=0),n)
    return 100-100/(1+u/dn)
def true_range(d):
    pc=d.close.shift()
    return pd.concat([d.high-d.low,(d.high-pc).abs(),(d.low-pc).abs()],axis=1).max(axis=1)
def atr(d,n=14): return wilder(true_range(d),n)
EXTRA_SETS=("dow_onehot","day")
# Asijska seansa v hodinach SERVERA (server = New York + 7 h -> 02:00-09:59 servera = cca Tokio 00:00-08:00 GMT)
ASIA_HOURS=(2,10)


def day_features(d,A):
    """Ramec dna (den = polnoc servera = 17:00 New York, obvykly forex den). Iba data do uzavretia sviecky t."""
    c,h,l,o=d.close,d.high,d.low,d.open; day=d.index.normalize(); f={}
    dh=h.groupby(day).cummax(); dl=l.groupby(day).cummin(); do=o.groupby(day).transform('first')
    f['day_pos']=((c-dl)/(dh-dl)).fillna(0.5)                 # 0 = na dnesnom minime, 1 = na maxime
    f['day_open_dist']=(c-do)/A
    f['day_range_atr']=(dh-dl)/A
    D=pd.DataFrame({'h':h.groupby(day).max(),'l':l.groupby(day).min(),'c':c.groupby(day).last()}).shift(1)
    P=D.reindex(day)                                          # predosly obchodny den (v pondelok piatok)
    f['pdh_dist']=(c-P.h.values)/A; f['pdl_dist']=(c-P.l.values)/A; f['pdc_dist']=(c-P.c.values)/A
    hr=d.index.hour; a0,a1=ASIA_HOURS; asia=(hr>=a0)&(hr<a1)
    ah=h.where(asia).groupby(day).cummax().groupby(day).ffill()
    al=l.where(asia).groupby(day).cummin().groupby(day).ffill()
    started=pd.Series(hr>=a0,index=d.index)
    # pred zaciatkom seansy 0 (nie NaN - inak by sviecka vypadla z predikcie)
    f['asia_pos']=(((c-al)/(ah-al)).clip(-2,3)-0.5).where(started,0.0).fillna(0.0)
    f['asia_range_atr']=((ah-al)/A).where(started,0.0).fillna(0.0)
    f['asia_mid_dist']=((c-(ah+al)/2)/A).where(started,0.0).fillna(0.0)
    return f


def make_features(d,extra=()):
    """extra: volitelne skupiny indikatorov z EXTRA_SETS (iba zakladny TF; ine TF a MTF ich nepouzivaju)."""
    c,h,l,o=d.close,d.high,d.low,d.open; A=atr(d,14); f={}
    for n in [1,2,3,6,12,24,48,120]: f[f'ret{n}']=(c-c.shift(n))/(A*np.sqrt(n))
    for n in [8,21,50,200]:
        e=ema(c,n); f[f'ema{n}_dist']=(c-e)/A; f[f'ema{n}_slope']=e.diff(5)/A
    for n in [10,20,50,100,200]: f[f'sma{n}_dist']=(c-c.rolling(n).mean())/A
    f['ema8_21']=(ema(c,8)-ema(c,21))/A; f['ema50_200']=(ema(c,50)-ema(c,200))/A
    for n in [7,14,28]: f[f'rsi{n}']=rsi(c,n)
    f['atr_ratio']=A/atr(d,100); f['atr_pct']=A/c
    f['atr_long']=atr(d,100)/atr(d,1000)
    macd=ema(c,12)-ema(c,26); sig=ema(macd,9); f['macd']=macd/A; f['macd_hist']=(macd-sig)/A
    for n in [14,55]:
        hh=h.rolling(n).max(); ll=l.rolling(n).min(); k=(c-ll)/(hh-ll)
        f[f'stoch{n}']=k; f[f'stoch{n}_d']=k.rolling(3).mean()
    tp=(h+l+c)/3; m=tp.rolling(20).mean(); mad=(tp-m).abs().rolling(20).mean(); f['cci20']=(tp-m)/(0.015*mad)
    up=h.diff(); dn=-l.diff()
    pdm=pd.Series(np.where((up>dn)&(up>0),up,0),index=d.index); mdm=pd.Series(np.where((dn>up)&(dn>0),dn,0),index=d.index)
    pdi=wilder(pdm,14)/A; mdi=wilder(mdm,14)/A
    f['di_diff']=pdi-mdi; f['adx14']=wilder((pdi-mdi).abs()/(pdi+mdi),14)
    sd=c.rolling(20).std(); f['bb_pos']=(c-c.rolling(20).mean())/(2*sd); f['bb_width']=4*sd/A
    for n in [20,100]: f[f'effratio{n}']=(c-c.shift(n))/c.diff().abs().rolling(n).sum()
    rng=(h-l).replace(0,np.nan)
    f['body']=(c-o)/rng; f['upwick']=(h-np.maximum(c,o))/rng; f['lowick']=(np.minimum(c,o)-l)/rng; f['range_atr']=(h-l)/A
    # objem je z dvoch zdrojov -> iba relativny voci vlastnej nedavnej historii
    f['rel_vol']=np.log(d.volume/d.volume.rolling(500).median())
    hr=d.index.hour+d.index.minute/60
    f['hour_sin']=np.sin(2*np.pi*hr/24); f['hour_cos']=np.cos(2*np.pi*hr/24)
    if 'dow_onehot' in extra:     # pre logit/mlp: kazdy den samostatny stlpec namiesto cisla 0-4
        for k in range(5): f[f'dow_{k}']=(d.index.dayofweek==k).astype(float)
    else:
        f['dow']=d.index.dayofweek
    if 'day' in extra: f.update(day_features(d,A))
    return pd.DataFrame(f,index=d.index).replace([np.inf,-np.inf],np.nan).astype('float32'), A
