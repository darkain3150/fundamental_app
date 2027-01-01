import zipfile,re,sys,pandas as pd,rb_sig as g
import openpyxl
def read():
    wb=openpyxl.load_workbook(g.R+'gld93.xlsx',read_only=True,data_only=True)
    return {s.title:list(s.iter_rows(values_only=True)) for s in wb.worksheets}
if __name__=='__main__':
    for k,v in read().items():
        print(k,len(v));[print(r) for r in v[:4]+v[-3:]]
