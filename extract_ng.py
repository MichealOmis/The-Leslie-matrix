import sys, pyreadr, pandas as pd
d = sys.argv[1]; out = sys.argv[2]
C = 566
def ld(f): return list(pyreadr.read_r(f"{d}/data/{f}.rda").values())[0]
cn = ld("countries"); print(cn[cn.country_code==C])
mx = ld("mx1dt"); mx = mx[mx.country_code==C]; print("mx years", mx.year.min(), mx.year.max())
pa = ld("percentASFR1dt"); pa = pa[pa.country_code==C]; print("pasfr years", pa.year.min(), pa.year.max())
tf = ld("tfr1dt"); tf = tf[tf.country_code==C]; print("tfr years", tf.year.min(), tf.year.max())
tp = ld("tfrproj1dt"); tp = tp[tp.country_code==C]
sr = ld("sexRatio1dt"); sr = sr[sr.country_code==C]; print("srb years", sr.year.min(), sr.year.max())
po = ld("popAge1dt"); po = po[po.country_code==C]; print("pop years", po.year.min(), po.year.max())
e0 = ld("e01dt"); e0 = e0[e0.country_code==C]
mi = ld("misc1dt"); mi = mi[mi.country_code==C]
pa5 = ld("percentASFR5dt"); pa5 = pa5[pa5.country_code==C]
for name, df in [("mx",mx),("pasfr",pa),("tfr",tf),("tfrproj",tp),("srb",sr),("popF",po),("e0",e0),("misc",mi),("pasfr5",pa5)]:
    df.to_csv(f"{out}/ng_{name}.csv", index=False)
print(tf.tail(8)); print(tp.head(4)); print(sr.tail(4)); print(e0.tail(4)); print(mi.tail(4))
