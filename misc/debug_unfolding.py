import parse_score_pd as PSP
import os
import numpy as np
split_phrase_markings = lambda y: [x for x in ''.join((lambda x: x.loc[x['phraseend'].isna() == False]['phraseend'])(y).to_numpy())]


dfs = {}
"""
for (k,v) in PSP.metadata.items():
    try:
        cur_df = PSP.load_all(v['df'], os.path.join(PSP.DS_FOLDER, k), want_tsv=['meas','harm'])
    except:
        print(k)
"""
"""
for (k,v) in PSP.metadata.items():
    cur_df = PSP.load_all(v['df'], os.path.join(PSP.DS_FOLDER, k), want_tsv=['meas','harm'])
"""
dfs = {k: PSP.load_all(v['df'], os.path.join(PSP.DS_FOLDER, k), want_tsv=['meas','harm']) for (k,v) in PSP.metadata.items()}

