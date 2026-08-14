import torch
import os

APP_DIR = os.path.dirname(os.path.abspath(__file__))
files = [
    os.path.join(APP_DIR, f) for f in os.listdir(APP_DIR) if f.endswith('.pth') and (f.startswith('photo2sketch') or f.startswith('sketch2photo'))
]

if not files:
    print('No matching .pth files found in app dir')

for path in files:
    print('\n---')
    print('File:', path)
    try:
        ckpt = torch.load(path, map_location='cpu')
    except Exception as e:
        print('Failed to torch.load:', e)
        continue
    ttype = type(ckpt)
    print('Top-level type:', ttype)
    # If wrapped in dict, try to find the state dict
    state = None
    if isinstance(ckpt, dict):
        # common keys: 'state_dict', 'model', 'model_state_dict', etc
        for k in ['state_dict', 'model', 'model_state_dict', 'netG', 'generator']:
            if k in ckpt:
                state = ckpt[k]
                print(f"Found subkey '{k}' -> type {type(state)}")
                break
        if state is None:
            # maybe ckpt itself is the state_dict (OrderedDict)
            possible = all(isinstance(v, torch.Tensor) for v in ckpt.values())
            if possible:
                state = ckpt
                print('Treated top-level dict as state_dict')
            else:
                print('Top-level dict keys:', list(ckpt.keys())[:10])
    else:
        print('Loaded object is not a dict; type:', ttype)

    if state is None:
        print('No state_dict found or loadable for inference.')
        continue

    # state should be a mapping of param names to tensors
    keys = list(state.keys())
    print('Number of params:', len(keys))
    print('First 30 keys and shapes:')
    for k in keys[:30]:
        v = state[k]
        try:
            print('  ', k, '->', tuple(v.shape))
        except Exception:
            print('  ', k, '->', type(v))

    # print some key name patterns
    print('\nSample key name patterns:')
    patterns = set(k.split('.')[0] for k in keys[:50])
    print(patterns)

print('\nDone')
