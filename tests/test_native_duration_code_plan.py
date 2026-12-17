from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'/'sophon-voice'))
from native_duration_code_plan import plan, nonadjacent_minimum
from prepare_talker_codec_alignment import emitted_codes


def test_code_retiming_preserves_boundaries_and_exact_native_grid():
    frames=12
    count=emitted_codes(frames)
    mel=np.zeros((2*count,80),dtype=float)
    records=[{'index':0,'native_overlap_s':[.1,.7],'consensus_ms':200.},
             {'index':1,'native_overlap_s':[.8,1.4],'consensus_ms':-80.},
             {'index':2,'native_overlap_s':[1.45,1.8],'consensus_ms':None}]
    r=plan(records,frames,mel,mel)
    assert r['target_codes']==emitted_codes(r['target_frames'])
    assert r['edited_cells']>0
    original=np.arange(count)
    assert r['code_map'][0]==0 and r['code_map'][-1]==count-1
    assert np.all(np.diff(r['code_map'])>=0)
    assert r['words'][0]['allocated_codes']>0 and r['words'][1]['allocated_codes']<0
    assert not r['words'][2]['edited_codes']
    edited={i for word in r['words'] for i in word['edited_codes']}
    occurrences=np.bincount(r['code_map'],minlength=count)
    assert set(original[occurrences!=1])==edited
    assert np.all(np.diff(r['frame_map'])>=0)


def test_zero_and_nonadjacent_removal():
    frames=9
    count=emitted_codes(frames)
    mel=np.zeros((2*count,80))
    r=plan([{'index':0,'native_overlap_s':[.1,.9],'consensus_ms':0.}],frames,mel,mel)
    assert r['code_map']==list(range(count))
    assert r['frame_map']==list(range(frames))
    assert nonadjacent_minimum([1,2,3], [0,1,0,1],2)==(1,3)
