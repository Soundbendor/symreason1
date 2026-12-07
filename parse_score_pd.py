import os
import ms3_port as ms3p
import pandas as pd

chord_col = ['chord','numeral','figbass','relativeroot','chord_type'] 
DS_FOLDER = os.path.expanduser("~/ds")
MOZ_FOLDER = os.path.join(DS_FOLDER, "mozart_piano_sonatas-main")
BT_FOLDER = os.path.join(DS_FOLDER, "ABC-main")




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
metadata_moz = pd.read_csv(os.path.join(MOZ_FOLDER, "metadata.tsv"), sep='\t' )
metadata_bt = pd.read_csv(os.path.join(BT_FOLDER, "metadata.tsv"), sep='\t' )

#print(labels.columns)
#print(harmonies.columns)
#print(notes.columns)
#print(labels.dtypes)

tsv_keys = ['harm', 'uharm', 'notes', 'chords', 'meas']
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

def load_all(metadata,root_folder):
    dfs = {k: None for k in tsv_keys}
    lengths = {k: [] for k in tsv_keys} 
    for i,piece in enumerate(metadata['piece']):
        pathdict = get_reldirs(piece)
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
        dfs[k] = dfs[k].reset_index()
    return dfs, lengths

moz, moz_len = load_all(metadata_moz, MOZ_FOLDER)
bt, bt_len = load_all(metadata_bt, BT_FOLDER)
