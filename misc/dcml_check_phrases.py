import parse_score_pd as PSP
import os
import numpy as np
split_phrase_markings = lambda y: [x for x in ''.join((lambda x: x.loc[x['phraseend'].isna() == False]['phraseend'])(y).to_numpy())]

def check_phrase_markings(df):
    cur_markings = split_phrase_markings(df)
    forw_mark = np.array(cur_markings[::2])
    back_mark = np.array(cur_markings[1::2])
    all_forw = np.all(forw_mark == '{')
    all_back = np.all(back_mark == '}')
    len_equal = forw_mark.shape[0] == back_mark.shape[0]
    return (all_forw and all_back and len_equal)

def list_bad_rows(df):
    cur = df.loc[df['phraseend'].isna() == False]['phraseend']
    karr = [(x,y) for (x,y) in zip(cur.to_frame().index, cur.to_frame().phraseend)]
    previdx = -1
    prevmarker = ''
    bad = []
    for kidx, _kmark in karr:
        cur_bad = False
        kmark = _kmark.strip()
        if len(kmark) > 1:
            if kmark != '}{':
                cur_bad = True
            else:
                if prevmarker == '}':
                    cur_bad = True
        elif len(kmark) == 1:
            if len(prevmarker) > 1:
                if kmark == '{':
                    cur_bad = True
            else:
                if kmark == prevmarker:
                    cur_bad = True
        else:
            cur_bad = True
        if cur_bad == True:
            bad.append((previdx, prevmarker))
            bad.append((kidx,kmark))
        previdx = kidx
        prevmarker = kmark
    return bad

def check_bad_rows2(df):
    cur = df.loc[df['phraseend'].isna() == False]['phraseend']
    num_rows = len(df)
    idxs = cur.to_frame().index
    want_last_idx = num_rows - 1
    actual_last_idx = idxs[-1]
    bad = want_last_idx != actual_last_idx
    return bad, want_last_idx, actual_last_idx

dfs = {k: PSP.load_all(v['df'], os.path.join(PSP.DS_FOLDER, k), want_tsv=['meas','harm']) for (k,v) in PSP.metadata.items()}
for dataset, ddict in dfs.items():
    for piece, pdict in ddict.items():
        cur_check = check_phrase_markings(pdict['u_harm'])
        if cur_check == False:
            if dataset != "ABC-main":
                print(dataset, piece)
                bad = list_bad_rows(pdict['u_harm'])
                print("======")
                for tup in bad:
                    print(tup)
                print("======")
            else:
                is_bad, want_last_idx, actual_last_idx = check_bad_rows2(pdict['u_harm'])
                if is_bad == True:
                    print("======")
                    print('want', want_last_idx, 'actual', actual_last_idx)
                    print("======")


#all_df, all_len = PSP.load_all(PSP.metadata, PSP.DS_FOLDER, want_tsv=['harm']) 
