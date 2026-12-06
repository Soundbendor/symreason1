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



def load_all(metadata,root_folder):
    harmonies = None
    notes = None
    for i,piece in enumerate(metadata['piece']):
        harmstr = f'harmonies/{piece}.harmonies.tsv'
        notesstr = f'notes/{piece}.notes.tsv'
        harmpath = os.path.join(root_folder, harmstr)
        notespath = os.path.join(root_folder, notesstr)
        _harmonies = ms3p.load_tsv(harmpath)
        _harmonies = _harmonies.assign(piece_idx=i)
        _harmonies = _harmonies.assign(piece=piece)
        _notes = ms3p.load_tsv(notespath)
        _notes = _notes.assign(piece_idx=i)
        _notes = _notes.assign(piece=piece)
        if i == 0:
            harmonies = _harmonies
            notes = _notes
        else:
            harmonies = pd.concat([harmonies,_harmonies], sort=False)
            notes = pd.concat([notes,_notes], sort=False)

    return harmonies.reset_index(), notes.reset_index()

harm_moz, note_moz = load_all(metadata_moz, MOZ_FOLDER)
harm_bt, note_bt = load_all(metadata_bt, BT_FOLDER)
