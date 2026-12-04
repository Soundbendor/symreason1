import os
import ms3_port as ms3p
import pandas as pd
DS_FOLDER = os.path.expanduser("~/ds")
MOZ_FOLDER = os.path.join(DS_FOLDER, "mozart_piano_sonatas-main")

# https://johentsch.github.io/ms3/build/html/manual/index.html
#mc = measure count = strictly increasing (starting with 1, even if anacrusis)
# measure number = complete bar
# mc_onset/mn_onset = distance from corresponding mc/mn
# note name:Gb = -6, C = 0, F# = 6

#chord = numeral + figbass
labels = ms3p.load_tsv(os.path.join(MOZ_FOLDER, "harmonies/K279-1.harmonies.tsv"))
notes = ms3p.load_tsv(os.path.join(MOZ_FOLDER, "notes/K279-1.notes.tsv"))
metadata = pd.read_csv(os.path.join(MOZ_FOLDER, "metadata.tsv"), sep='\t' )

#print(labels.columns)
#print(labels.dtypes)


