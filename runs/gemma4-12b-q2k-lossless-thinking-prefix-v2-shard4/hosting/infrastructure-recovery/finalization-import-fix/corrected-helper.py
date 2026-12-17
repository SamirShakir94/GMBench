"""Recognize terminal64K failures; never fabricate model replies or alter journals."""
import json,sys
from pathlib import Path
import controller as common

def terminal_receipt(run):
    repo=Path('/workspace/benchmark/repo')
    if str(repo) not in sys.path:sys.path.insert(0,str(repo))
    from gmbench.runner import load_run
    from gmbench.scoring import latest_turns
    dataset,_=load_run(run);tracks=[];received=correct=0
    for track in dataset.tracks:
        rows=latest_turns(run/'tracks'/track.track_id)
        done=sum(isinstance(x.get('assistant_message'),str) for x in rows.values())
        received+=done;correct+=sum(x['score'] for x in rows.values())
        if done==len(track.turns):tracks.append({'track':track.track_id,'status':'complete','responses':done,'authored_turns':len(track.turns)});continue
        stop=rows.get(done+1,{})
        if stop.get('status')!='context_limit':return None
        assert stop.get('assistant_message') is None and stop['score']==0
        tracks.append({'track':track.track_id,'status':'terminal_context_limit','responses':done,'authored_turns':len(track.turns),'failed_request_turn':done+1,'remaining_turns_counted_as_failures':len(track.turns)-done,'request_id':stop['request_id']})
    if not any(t['status']=='terminal_context_limit' for t in tracks):return None
    result={'status':'complete_with_context_failures','timestamp':common.now(),'policy':'Fixed65536-token context. User instructed context exhaustion counts as failure. Stop that track; all remaining authored turns count0, without invented replies, history truncation or repeated context requests. Raw core summary remains incomplete to disclose missing replies.','authored_turns':sum(len(t.turns) for t in dataset.tracks),'responses_received':received,'correct_turns':correct,'tracks':tracks}
    common.save(run/'collection_status.json',result)
    return result
