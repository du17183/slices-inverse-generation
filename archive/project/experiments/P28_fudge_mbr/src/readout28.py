"""Interpret raw autoregressive completions under the frozen token schema."""
from io28 import VOCAB,WINDOW,BOS,EOS


def decode_completion(ids):
    """Saved IDs omit the single supplied BOS and contain a fixed generation horizon."""
    if len(ids)!=WINDOW:
        return None,None,"TOKEN_HORIZON_MISMATCH"
    if any(type(i) is not int or not 0<=i<len(VOCAB) for i in ids):
        return None,None,"INVALID_TOKEN_ID"
    end=ids.index(EOS) if EOS in ids else None
    if end is None:
        return None,None,"EOS_MISSING"
    if end==0:
        return None,0,"EMPTY_COMPLETION"
    if BOS in ids[:end]:
        return None,end,"UNEXPECTED_BOS_IN_COMPLETION"
    return " ".join(VOCAB[i] for i in ids[:end]),end,"OK"
