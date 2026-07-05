import torch
import os
from collections import OrderedDict

def merge_ck_and_weights(ck_path, weights_path, out_path=None):
    ck = torch.load(ck_path, map_location='cpu')

    # load weights (could be OrderedDict saved via torch.save(weights) or dict)
    w = torch.load(weights_path, map_location='cpu')

    # if weights were saved as a small wrapper, try to detect
    if isinstance(w, dict) and 'state_dict' in w and isinstance(w['state_dict'], dict):
        weights = w['state_dict']
    else:
        weights = w

    # normalize keys: if keys previously had 'module.' removed in save_weights, fine.
    # If they have 'module.' keep as-is, we'll strip during loading if needed.
    if not isinstance(weights, (dict, OrderedDict)):
        raise ValueError("Loaded weights are not a dict/OrderedDict. Path: " + str(weights_path))

    # prepare new checkpoint dict based on existing ck
    if isinstance(ck, dict):
        new_ck = dict(ck)  # shallow copy
    else:
        # ck is not a dict (rare) — wrap it
        new_ck = {'checkpoint': ck}

    # attach model_state_dict (use conventional key)
    new_ck['model_state_dict'] = weights

    # choose out path
    if out_path is None:
        out_path = ck_path  # overwrite original ck
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    torch.save(new_ck, out_path)
    print(f"Saved merged checkpoint to: {out_path}")
    return out_path

if __name__ == '__main__':
    merge_ck_and_weights('checkpoint-50-fwbz16-292250.pt', 'weights-50-292250.pt', 'ckpt-50.pt')
