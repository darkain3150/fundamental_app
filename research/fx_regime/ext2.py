"""More official, login-free data for slow (weeks) views. python3 ext2.py fetch [part]"""
import os,sys,subprocess,concurrent.futures as cf
D=os.environ.get('EXT','/tmp/claude-0/s/676557179081/scratchpad/ext');G=lambda s:f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}'
IS={'USD':('US','USA'),'EUR':('EZ','EA19'),'JPY':('JP','JPN'),'GBP':('GB','GBR'),'CHF':('CH','CHE'),'AUD':('AU','AUS'),'CAD':('CA','CAN'),'NZD':('NZ','NZL')}
DAY='T10YIE T5YIFR DFII10 BAA10Y GVZCLS OVXCLS EVZCLS VXEEMCLS DHHNGSP DCOILWTICO DEXCHUS DEXKOUS DEXMXUS DEXBZUS DEXINUS DEXNOUS DEXSDUS DEXSIUS DEXTHUS DEXSFUS DEXTAUS ICSA CCSA WALCL NFCI ECBASSETSW JPNASSETS WEI UNRATE PAYEMS CPIAUCSL CPILFESL INDPRO RSAFS HOUST UMCSENT USEPUINDXD PWHEAMTUSDM PNGASEUUSDM PCOALAUUSDM PALUMUSDM PDAIRYUSDM GEPUCURRENT'.split()
MON=[f'RB{a}BIS' for a in('US','XM','JP','GB','CH','AU','CA','NZ')]+[f'RN{a}BIS' for a in('US','XM','JP','GB','CH','AU','CA','NZ')]+[p.format(b=b,a=a) for a,b in IS.values() for p in('SPASTT01{a}M661N','LRHUTTTT{a}M156S','{b}LOLITOAASTSAM','CSCICP03{a}M665S','BSCICP03{a}M665S','XTEXVA01{a}M667S','XTIMVA01{a}M667S','CPALTT01{a}M659N','CP0000{a}M086NEST','IRSTCB01{a}M156N')]+['CP0000EZ19M086NEST','CPHPTT01EZM659N','LRHUTTTTEZM156S']+[f'CPALTT01{a}Q659N' for a in('AU','NZ')]
def get(a):
    f,u=a;p=f'{D}/{f}'
    if os.path.exists(p) and os.path.getsize(p)>500:return f,'have'
    r=subprocess.run(['curl','-sS','-g','-m','40','-w','%{http_code}','-o',p,u],capture_output=True,text=True).stdout
    if r!='200' and os.path.exists(p):os.remove(p)
    return f,r
SOC=lambda ds,codes,sel,extra='':f"https://publicreporting.cftc.gov/resource/{ds}.json?$limit=50000&$select={sel}&$where=cftc_contract_market_code%20in({codes}){extra}"
FXC="'099741','096742','097741','092741','232741','090741','112741','098662'";CMD="'067651','088691','085692','133741','1170E1','020601','043602','13874A','209742','240741','095741'"
LEG='report_date_as_yyyy_mm_dd,cftc_contract_market_code,open_interest_all,noncomm_positions_long_all,noncomm_positions_short_all,comm_positions_long_all,comm_positions_short_all,nonrept_positions_long_all,nonrept_positions_short_all,conc_gross_le_4_tdr_long,conc_gross_le_4_tdr_short,traders_noncomm_long_all,traders_noncomm_short_all'
if __name__=='__main__':
    J=[(f'F_{s}.csv',G(s)) for s in DAY+MON]+[('leg_fut.json',SOC('6dca-aqww',FXC,LEG)),('leg_com.json',SOC('jun7-fc8e',FXC,LEG)),('leg_cmd.json',SOC('6dca-aqww',CMD,LEG)),('ecb_em.csv','https://data-api.ecb.europa.eu/service/data/EXR/D.NOK+SEK+CNY+KRW+MXN+BRL+ZAR+TRY+PLN+HUF+SGD+INR+THB.EUR.SP00.A?format=csvdata&detail=dataonly&startPeriod=1999-01-04')]
    with cf.ThreadPoolExecutor(4) as x:r=list(x.map(get,J))
    print('ok',sum(v in('200','have') for _,v in r),'of',len(r));print([k for k,v in r if v not in('200','have')])
