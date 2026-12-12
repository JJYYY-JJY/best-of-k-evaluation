"""Fresh enumeration of legal model outputs and two fixed scoring prompts.

No sampled completions and no self-consistency. One draw is a single legal
letter under the temperature-one softmax of the official model's logits.
"""
import gc
import hashlib
import json
import os
from pathlib import Path
import string
import time

import numpy as np
from logging_api import events

SEED = 727211
BATCH = 48
WIDTH = 5
LETTERS = string.ascii_uppercase[:WIDTH]
OUT = Path('out')
MODELS = Path(os.environ['MODEL_ROOT'])
CONFIG = Path('study/prospective_sources.json')


def verify_file(path, part):
    if not path.is_file() or path.stat().st_size != part['size']:
        raise ValueError('Missing or wrong size for '+str(path.name))
    if 'sha256' in part:
        h = hashlib.sha256()
        want = part['sha256']
    else:
        h = hashlib.sha1(f"blob {part['size']}\0".encode())
        want = part['git_blob']
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1 << 23), b''):
            h.update(data)
    if h.hexdigest() != want:
        raise ValueError('Checksum failed for '+str(path.name))


def records(key, row):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    # These small public test splits are pinned by immutable revision AND digest.
    cache = os.environ.get('QA_ROOT')
    if cache:
        path = Path(cache)/key/row['file']
    else:
        path = Path(hf_hub_download(row['repository'], filename=row['file'], repo_type='dataset',
                                    revision=row['revision'], token=False, local_dir=OUT/'data'/key))
    verify_file(path, row)
    result = []
    for ex in pq.read_table(path).to_pylist():
        question = ex['question' if key == 'ARC' else 'question_stem']
        labels, choices = (ex['choices'][k] for k in ('label', 'text'))
        ans = labels.index(ex['answerKey'])
        assert 2 <= len(labels) == len(choices) <= WIDTH and len(labels) == len(set(labels))
        options = '\n'.join(f'{l}. {a}' for l, a in zip(LETTERS, choices))
        result.append((question+'\n'+options, len(choices), ans))
    assert len(result) == row['n']
    print('DATA', key, len(result), 'choice counts', np.bincount([x[1] for x in result]).tolist())
    return result


def ask(task):
    return "Choose the correct answer. Reply with only its letter.\n\n"+task


def check(task, k):
    return (task+f"\n\nProposed answer: {LETTERS[k]}."
            "\nIs the proposed answer correct? Reply with only Yes or No.")


def chat(tokenizer, text):
    out = tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    return tokenizer.encode(out, add_special_tokens=False)


def logits(model, ids, tokens, pad):
    import torch
    values = np.empty((len(ids),len(tokens)), dtype=np.float64)
    order = sorted(range(len(ids)),key=lambda j:len(ids[j]), reverse=True)
    tok_id = torch.as_tensor(tokens, device=model.device)
    for start in range(0,len(ids),BATCH):
        rows = order[start:start+BATCH]
        t = len(ids[rows[0]])
        if t > model.config.max_position_embeddings:
            raise ValueError('No truncation allowed')
        mask = np.zeros((len(rows), t), np.int64)
        x = np.full((len(rows), t), pad, dtype=np.int64)
        for j,i in enumerate(rows):
            mask[j,-len(ids[i]):] = 1
            x[j,-len(ids[i]):] = ids[i]
        a = torch.from_numpy(x).to(model.device)
        b = torch.from_numpy(mask).to(model.device)
        pos = (b.cumsum(-1)-1).clamp(min=0)
        with torch.inference_mode():
            vals = model(input_ids=a, attention_mask=b, position_ids=pos, use_cache=False,
                         logits_to_keep=1).logits[:, -1].index_select(1, tok_id)
        values[rows] = vals.float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ArithmeticError('Nonfinite logit')
    return values


def evaluate(model, tokenizer, tasks, phase, name, ident, step):
    words = list(LETTERS)+['Yes','No']
    codes = [tokenizer.encode(w, add_special_tokens=False) for w in words]
    assert all(len(c)==1 and tokenizer.decode(c)==w for c,w in zip(codes,words))
    tokens = [c[0] for c in codes]
    print('TOKENS', name, tokens)
    start = time.monotonic()
    ids = [chat(tokenizer, text) for text, _, _ in tasks['question']]
    l = logits(model, ids, tokens[:WIDTH], tokenizer.pad_token_id)
    print('DIRECT',name,ident,len(l),'seconds',time.monotonic()-start, 'lengths', min(map(len,ids)),max(map(len,ids)))
    phase.step(step+1)
    start = time.monotonic()
    ids = [chat(tokenizer, x) for x in tasks['binary']]
    b = logits(model, ids, tokens[WIDTH:], tokenizer.pad_token_id)
    score = np.zeros_like(l)
    r, c = np.where(tasks['legal'])
    assert len(b) == len(r)
    score[r,c] = b[:,0]-b[:,1]
    print('BINARY',name,ident,len(b),'seconds',time.monotonic()-start, 'lengths', min(map(len,ids)),max(map(len,ids)))
    phase.step(step+2)
    return l, score


def main():
    job = events.progress(phase='input', total=2, unit='test splits', interval=0)
    meta = json.loads(CONFIG.read_text())
    problems = {}
    for i, (key, spec) in enumerate(meta['datasets'].items(), 1):
        examples = records(key,spec)
        legal = np.arange(WIDTH)[None,:] < np.array([x[1] for x in examples])[:,None]
        y = (np.arange(WIDTH)[None,:] == np.array([x[2] for x in examples])[:,None]).astype(int)
        assert (y.sum(1) == 1).all() and np.all(y <= legal)
        questions = [(ask(task), k, correct) for task, k, correct in examples]
        binary = [check(task, j) for task, k, _ in examples for j in range(k)]
        problems[key] = dict(legal=legal, y=y, question=questions, binary=binary)
        job.step(i)
    with job.phase('weights', total=2, unit='checkpoints') as stage:
        for i,(name, spec) in enumerate(meta['models'].items(), 1):
            for part in spec['files']:
                verify_file(MODELS/name/part['file'],part)
            print('VERIFIED',name, spec['revision'], len(spec['files']), 'assets')
            stage.step(i)

    import torch, transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    assert torch.cuda.is_available()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    print('VERSIONS',torch.__version__,torch.version.cuda,transformers.__version__,np.__version__)
    print('DEVICE',torch.cuda.get_device_name(0),'batch',BATCH)
    with job.phase('models', total=10, unit='operations') as stage:
        for i,(name,spec) in enumerate(meta['models'].items()):
            place = MODELS/name
            tokenizer = AutoTokenizer.from_pretrained(place,local_files_only=True,trust_remote_code=False)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(place,dtype=torch.bfloat16,
                            device_map={'':'cuda:0'}, attn_implementation='sdpa',
                            local_files_only=True,trust_remote_code=False).eval()
            assert next(model.parameters()).dtype == torch.bfloat16 and model.device.type == 'cuda'
            stage.step(i*5+1)
            for t,(key,tasks) in enumerate(problems.items()):
                l,b = evaluate(model,tokenizer,tasks,stage,name,key,i*5+1+t*2)
                # Store no benchmark or generated text. Raw question rows are never modified.
                save = OUT/f'{key}_{name}.npz'
                np.savez_compressed(save,legal=tasks['legal'], y=tasks['y'], logits=l, verifier=b)
                print('SAVED',save.name,'array digest',hashlib.sha256(l.tobytes()+b.tobytes()).hexdigest())
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    print('GPU PEAK GiB', torch.cuda.max_memory_allocated()/2**30)
    from prospective_analysis import run
    with job.phase('evaluate',total=16,unit='configurations') as stage:
        run(OUT, stage)


if __name__ == '__main__':
    main()
