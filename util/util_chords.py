
bass_note_arr = ['c3', 'cs3', 'd3', 'ds3', 'e3', 'f3', 'fs3', 'g3', 'gs3', 'a3', 'as3', 'b3']





triads = {
        'major': [0,4,7],
        'minor': [0,3,7],
        'aug': [0,4,8],
        'dim': [0,3,6]
        }

major_triad_diatonic = {
        'I': (0, 0, 'major'),
        'ii': (2, 1, 'minor'),
        'iii': (4, 2, 'minor'),
        'IV': (5, 3, 'major'),
        'V': (7, 4, 'major'),
        'vi': (9, 5, 'minor'),
        'vii^o': (11, 6, 'dim')
        }


minor_triad_harmonic = {
        'i': (0, 0, 'minor'),
        'ii^o': (2, 1, 'dim'),
        'III': (3, 2, 'major'),
        'iv': (5, 3, 'minor'),
        'V': (7, 4, 'major'),
        'VI': (8, 5, 'major'),
        'vii^o': (11, 6, 'dim')
        }


minor_triad_diatonic = {
        'i': (0, 0,'minor'),
        'ii^o': (2, 1, 'dim'),
        'III': (3, 2, 'major'),
        'iv': (5, 3, 'minor'),
        'v': (7, 4, 'minor'),
        'VI': (8, 5, 'major'),
        'VII': (10, 6, 'major')
        }

chord_cat = {
        'tonic': {'major': ["I", "vi"], 'minor': ["i", "VI"]},
        'predom': {'major': ["IV", "ii"], "minor": ["iv", "ii^o"]},
        'dom': {"major": ["V", "vii^o"], "minor": ["V", "vii^o"]}
        }

chord_cat_long = {
        "t": "tonic",
        "p": "predom",
        "d": "dom"
        }

chord_cat_abbrev = {v:k for (k,v) in chord_cat_long.items()}

generic_roman_arr = ['I', 'II', 'III', 'IV', "V", 'VI', "VII"]
idx_to_roman = {i:x for (i,x) in enumerate(generic_roman_arr)}
roman_to_idx = {x:i for (i,x) in idx_to_roman.items()}

chord_cat_arr = ['t', 'p', 'd']
idx_to_chord_cat = {i:x for (i,x) in enumerate(chord_cat_arr)}
chord_cat_to_idx = {x:i for (i,x) in idx_to_chord_cat.items()}


roman_to_chord_cat = {}

for cc, ccdict in chord_cat.items():
    for mode, rarr in ccdict.items():
        for cur_roman in rarr:
            roman_to_chord_cat[cur_roman] = cc



"""
chord_cat_prog = [
        ["t", "p", "d", "t"],
        ["t", "t", "t", "t"],
        ["t", "d", "t", "t"],
        ["t", "t", "d", "t"],
        ["t", "t", "p", "t"],
        ["p", "d", "t", "t"]
        ]
"""


chord_cat_prog = ["tpdt", "tttt", "tdtt", "ttdt", "ttpt", "pdtt"]

chord_cat_to_int = {'t': 0, 'p': 1, 'd': 2, 'o': 3}

def invert_triad(triad, inv):
    if inv == 1:
        return (triad[1:] + [triad[0] + 12])
    elif inv == 2:
        return ([triad[-1]] + [triad[0] + 12, triad[1] + 12])
    else:
        return triad


# fifth = clockwise on circle of fifths but omit iii, I-V, and IV-I
# thirds = clockwise on circle of thirds but omit iii, V-vii, and vi-I (sounds like passing motion)
# step = downward stepwise: only ii-I
# 1-indexed by scale degree
noisy_chord_pairs = {
        "fifths": [[5,2],[ 2,6],[7,4]],
        "thirds": [[2,4], [4,6]],
        "step": [[2,1]]
        }
