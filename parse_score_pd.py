import os
import ms3_port as ms3p
import numpy as np
import pandas as pd

SEED = 39
TRAIN_PCT = 0.5
TEST_PCT = 0.25

chord_col = ['chord','numeral','figbass','relativeroot','chord_type'] 
DS_FOLDER = os.path.expanduser("~/ds/dcml")
#MOZ_FOLDER = os.path.join(DS_FOLDER, "mozart_piano_sonatas-main")
#BT_FOLDER = os.path.join(DS_FOLDER, "ABC-main")

datasets  = os.listdir(DS_FOLDER)

# mc: next corrections for measures.tsv
# with some help from gemini
corrections = {'chopin_mazurkas':
               {'BI77-3op17-3': {41: (42,43,42), 42: (18, -1)},
                'BI61-5op07-5': {20: (5,-1)}
                }
               }


# https://johentsch.github.io/ms3/build/html/manual/index.html
# essentially rows are in "sheet music format" (first and second endings appear sequentially), need functions from ms3 using measures tsv to properly unroll into "performance format"
# NaNs in quarterbeats is for the "last reading" (first time through skipped)
#mc = measure count = strictly increasing (starting with 1, even if anacrusis)
# measure number = complete bar
# mc_onset/mn_onset = distance from corresponding mc/mn
# note name:Gb = -6, C = 0, F# = 6


#chord = all chord information
# chord_type is the type of chord (Fr,Ger,It, Mm7, MM7, M, m, %7 for halfdim, o7 for fulldim)
# +7 is #5, b7
# Ger and It have numerals vii and Fr has numeral V.
# Fr,Ger,It have relativeroot corresponding to the V they lead to (It6/vi has relativeroot V/vi)
# otherwise relativeroot gives the tonicized key area
#harmonies = ms3p.load_tsv(os.path.join(MOZ_FOLDER, "harmonies/K279-1.harmonies.tsv"))
#notes = ms3p.load_tsv(os.path.join(MOZ_FOLDER, "notes/K279-1.notes.tsv"))
#metadata_moz = pd.read_csv(os.path.join(MOZ_FOLDER, "metadata.tsv"), sep='\t' )
#metadata_bt = pd.read_csv(os.path.join(BT_FOLDER, "metadata.tsv"), sep='\t' )

#print(labels.columns)
#print(harmonies.columns)
#print(notes.columns)
#print(labels.dtypes)

tsv_keys = ['harm', 'uharm', 'notes', 'chords', 'meas']

is_major = lambda x: True if (ord(x[0]) >= ord('A') and ord(x[0]) <= ord('G')) else False

def get_ds_name(root_folder):
    ds_name = root_folder.split(os.sep)[-1].split('-')[0]
    return ds_name



def add_phrase_in_unfolded(ds_name, piece, unfolded_harm):
    if ds_name == 'chopin_mazurkas':
        if piece == 'BI61-5op07-5':
            # mc = 5, mc_playthrough = 21, mn_playthrough = 5b, quarterbeats = 12, mc_onset = 0
            unfolded_harm.loc[(unfolded_harm['mn_playthrough']) & (unfolded_harm['mc_onset'] == 0), 'phraseend'] = '{'
    return unfolded_harm

def get_split_idxs(np_arr, train_pct = 0.5, test_pct = 0.25):
    num = np_arr.shape[0]
    num_train = int(train_pct * num)
    num_test = int(test_pct * num)
    train_idx = num_train
    valid_idx = num - num_test
    return train_idx, valid_idx

def stratify_split_by_mode(df,rng, train_pct = 0.5, test_pct = 0.25):
    truth_arr = df['is_major'].to_numpy()
    maj_idx = np.where(truth_arr)[0]
    min_idx = np.where(truth_arr == False)[0]
    rng.shuffle(maj_idx)
    rng.shuffle(min_idx)
    maj_tr_sp, maj_val_sp = get_split_idxs(maj_idx, train_pct, test_pct)
    min_tr_sp, min_val_sp = get_split_idxs(min_idx, train_pct, test_pct)
    maj_tr_idx, maj_val_idx, maj_te_idx = maj_idx[:maj_tr_sp], maj_idx[maj_tr_sp:maj_val_sp], maj_idx[maj_val_sp:]
    min_tr_idx, min_val_idx, min_te_idx = min_idx[:min_tr_sp], min_idx[min_tr_sp:min_val_sp], min_idx[min_val_sp:]
    # rebalance if have unequal divides between test and valid on maj and min and both are supposedto be equal sized
    # just adjust minor as major > minor usually
    valid_pct = 1. - train_pct - test_pct
    if test_pct == valid_pct and (maj_val_idx.shape[0] > maj_te_idx.shape[0] and min_val_idx.shape[0] > min_te_idx.shape[0]):
        min_tr_idx, min_val_idx, min_te_idx = min_idx[:min_tr_sp], min_idx[min_tr_sp:min_val_sp - 1], min_idx[min_val_sp - 1:]

    # shuffle major and minor indices together
    tr_idx = np.concatenate([maj_tr_idx, min_tr_idx])
    valid_idx = np.concatenate([maj_val_idx, min_val_idx])
    test_idx = np.concatenate([maj_te_idx, min_te_idx])
    rng.shuffle(tr_idx)
    rng.shuffle(valid_idx)
    rng.shuffle(test_idx)
    df_tr = df.iloc[tr_idx]
    df_val = df.iloc[valid_idx]
    df_te = df.iloc[test_idx]
    return {'train': df_tr, 'valid': df_val, 'test': df_te}


def prepare_harmony_data(metadata_df, ds_folder):
    unrolled = {}
    for f in metadata_df.itertuples():
        cur_piece = f.piece
        harm_df = ms3p.load_tsv(os.path.join(ds_folder, 'harmonies', f'{cur_piece}.harmonies.tsv'))
        meas_df = ms3p.load_tsv(os.path.join(ds_folder, 'measures', f'{cur_piece}.measures.tsv'))
        unrolled[f.piece] = ms3p.get_unfolded_version(harm_df, meas_df)
    return unrolled

def prepare_hmm_data(metadata_df,ds_folder, rng, train_pct = 0.5, test_pct = 0.25):
    split_dfs = stratify_split_by_mode(metadata_df,rng, train_pct = train_pct, test_pct = test_pct)
    harmony_dfs = {k:prepare_harmony_data(df, ds_folder) for (k,df) in split_dfs.items()}
    return {'metadata': split_dfs, 'harmony': harmony_dfs}

# see https://dcmlab.github.io/standards/build/html/reference/specs.html#structure-of-the-regex
def assign_phrase_ids_curly(unfolded_harm):
    phrase_beg_truth = (unfolded_harm['phraseend'] == '{') | (unfolded_harm['phraseend'] == '}{')
    # places where beg and end of phrase same row ( }{ )
    phrase_elisions_truth = unfolded_harm['phraseend'] == '}{'
    # get phrase_ids
    phrase_beg = unfolded_harm.loc[phrase_beg_truth]['phraseend'].to_frame()
    num_rows = unfolded_harm.shape[0]
    phrase_beg_idxs = phrase_beg.index.to_numpy()
    num_phrases = phrase_beg_idxs.shape[0]
    phrase_lens = np.diff(np.concat((phrase_beg_idxs, np.array([num_rows]))))
    phrase_id = np.repeat(np.arange(num_phrases), phrase_lens)
    # get phrase elisions
    is_phrase_elision = np.repeat(False, num_rows)
    phrase_elisions = unfolded_harm.loc[phrase_elisions_truth]['phraseend'].to_frame()
    is_phrase_elision[phrase_elisions.index] = True
    # add orphaned phrases (more useful for \\ style)

    is_orphaned = np.repeat(False, num_rows)
    new_rows = {'phrase_id': phrase_id, 'is_phrase_elision': is_phrase_elision, 'is_orphaned': is_orphaned}
    return unfolded_harm.assign(**new_rows)

def assign_phrase_ids_backslash(unfolded_harm):
    # need to escape each \
    phrase_beg_truth = (unfolded_harm['phraseend'] == '\\\\')
    # get phrase_ids
    phrase_beg = unfolded_harm.loc[phrase_beg_truth]['phraseend'].to_frame()
    num_rows = unfolded_harm.shape[0]
    # \\ marks the end of phrases, so need to increment indices by 1
    # since ends of phrases are marked, need to add zero at beginning
    _phrase_beg_idxs = np.concat(([0], phrase_beg.index.to_numpy() + 1))
    # if orphaned last rows without ending \\, add ending phrase
    orphaned_rows = num_rows != _phrase_beg_idxs[-1]
    phrase_beg_idxs = None
    if orphaned_rows == True:
        phrase_beg_idxs = np.concat((_phrase_beg_idxs, [num_rows]))
    else:
        phrase_beg_idxs = _phrase_beg_idxs
    num_phrases = phrase_beg_idxs.shape[0]
    phrase_lens = np.diff(phrase_beg_idxs)
    phrase_id = np.repeat(np.arange(num_phrases), phrase_lens)
    # phrase elisions (more useful for curly style)
    is_phrase_elision = np.repeat(False, num_rows)
    # mark orphaned phrase rows if last row is not \\
    is_orphaned = np.repeat(False, num_rows)
    if orphaned_rows == True:
        last_phrase_idxs = np.where(phrase_id == phrase_idx.max())
        is_orphaned[last_phrase_idxs] = True

    new_rows = {'phrase_id': phrase_id, 'is_phrase_elision': is_phrase_elision, 'is_orphaned': is_orphaned}
    return unfolded_harm.assign(**new_rows)



def load_metadata(cur_folder, alt_name = False):
    cur_path = os.path.join(cur_folder, 'metadata.tsv')
    if alt_name == True:
        cur_str = os.path.basename(cur_folder).split('-')[0]
        cur_path = os.path.join(cur_folder, f'{cur_str}.metadata.tsv')
    
    df = pd.read_csv(cur_path, sep='\t')
    df = df.filter(cond=df['annotated_key'].isna() == False).reset_index(drop=True)
    df['is_major'] = df['annotated_key'].map(is_major)
    stats = {{True: 'major', False: 'minor'}[x]: y for (x,y) in df['is_major'].value_counts().to_dict().items()}
    num_pieces = len(df)
    return {'df': df, 'num_pieces': num_pieces, 'stats': stats}


def get_reldirs(piece):
    return {
            'harm' : f'harmonies/{piece}.harmonies.tsv',
            'uharm': f'unfolded_harmonies/{piece}_unfolded.harmonies.tsv',
            'notes': f'notes/{piece}.notes.tsv',
            'chords': f'chords/{piece}.chords.tsv',
            'meas': f'measures/{piece}.measures.tsv'
            }

def assign_piece_and_idx(df, piece, idx):
    df = df.assign(piece_idx=idx)
    df = df.assign(piece=piece)
    return df

def load_piece(filestr, filedir, piece, piece_idx):
    cur_path = os.path.join(filedir, filestr)
    df = ms3p.load_tsv(cur_path)
    df = assign_piece_and_idx(df, piece, piece_idx)
    return df, len(df)

def piece_make_corrections(cur_df, ds_name, piece):
    if ds_name in corrections.keys():
        if piece in corrections[ds_name].keys():
            for (mc,next_tup) in corrections[ds_name][piece].items():
                cur_df.loc[cur_df['mc'] == mc, 'next'] = [next_tup]
    return cur_df


def load_all(metadata,root_folder, want_tsv = ['harm','uharm', 'notes','chords','meas'], get_unfolded = True):
    dfs = {}
    ds_name = get_ds_name(root_folder)
    for i,piece in enumerate(metadata['piece']):
        pathdict = {k:v for (k,v) in get_reldirs(piece).items()}
        dfs[piece] = {k:ms3p.load_tsv(os.path.join(root_folder, v)) for (k,v) in pathdict.items() if k in want_tsv}
        for tsv in ['meas']:
            if tsv in want_tsv:
                dfs[piece]['meas'] = piece_make_corrections(dfs[piece]['meas'], ds_name, piece)
        if get_unfolded == True:
            if 'meas' not in dfs[piece].keys():
                dfs[piece]['meas'] = ms3p.load_tsv(os.path.join(root_folder, pathdict['meas']))
            for tsv in ['notes', 'chords', 'harm']:
                if tsv in want_tsv:
                    try:
                        dfs[piece][f'u_{tsv}'] = ms3p.get_unfolded_version(dfs[piece][tsv], dfs[piece]['meas']) 
                        if tsv == 'harm':
                            dfs[piece]['u_harm'] = add_phrase_in_unfolded(ds_name, piece, dfs[piece]['u_harm'])
                    except:
                        print(f'cannot unfold {piece}')
    return dfs 


def load_all_concat(metadata,root_folder, want_tsv = ['harm','uharm', 'notes','chords','meas']):
    dfs = {k: None for k in tsv_keys if k in want_tsv}
    lengths = {k: [] for k in tsv_keys if k in want_tsv} 
    for i,piece in enumerate(metadata['piece']):
        pathdict = {k:v for (k,v) in get_reldirs(piece).items() if k in want_tsv}
        _dfs = {k: load_piece(relpath, root_folder, piece, i) for (k,relpath) in pathdict.items()}
        if i == 0:
            for k, _dftup in _dfs.items():
                dfs[k] = _dftup[0]
                lengths[k].append(_dftup[1])
        else:
            for k, _dftup in _dfs.items():
                dfs[k] = pd.concat([dfs[k], _dftup[0]], sort=False)
                lengths[k].append(_dftup[1])
    for k, _df in dfs.items():
        dfs[k] = dfs[k].reset_index(drop=True)
    return {'dfs': dfs, 'lengths': lengths}

#moz, moz_len = load_all(metadata_moz, MOZ_FOLDER)
#bt, bt_len = load_all(metadata_bt, BT_FOLDER)
metadata = {d:load_metadata(os.path.join(DS_FOLDER, d)) for d in datasets}

"""
train = 0
valid = 0
test = 0
for d,l in metadata.items():
    num_pieces = l[1]
    half = int(l[1] * 0.5)
    qtr = int(l[1] * 0.25)
    train += half
    valid += qtr
    test += (num_pieces - half - qtr)
    print(d,l[1], half, qtr, (num_pieces - half - qtr), l[2])
print(train, valid, test)
"""


np_rng = np.random.default_rng(seed=SEED)
"""
want_scores = ["beethoven_piano_sonatas-main", "ABC-main", "mozart_piano_sonatas-main"]

splits = {k:prepare_hmm_data(
    v[0], os.path.join(DS_FOLDER, k), np_rng,
    train_pct = TRAIN_PCT, test_pct = TEST_PCT)
          for (k,v) in metadata.items() if k in want_scores} 

for k,v in splits.items():
    print(k)
    print('train', len(v['metadata']['train']))
    print('valid', len(v['metadata']['valid']))
    print('test', len(v['metadata']['test']))

for k,v in splits.items():
    print(k)
    for s in ['train','valid','test']:
        for piece_name, piece_df in v['harmony'][s].items():
                print(s, piece_name)
                print(piece_df)
"""


