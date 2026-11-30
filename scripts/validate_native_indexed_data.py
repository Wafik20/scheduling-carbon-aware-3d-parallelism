import hashlib
import json
from pathlib import Path
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.tokenizers import MegatronTokenizer

base = Path(__file__).resolve().parents[1] / 'data/native_indexed'
tok = MegatronTokenizer.from_pretrained(tokenizer_path='GPT2BPETokenizer', metadata_path={'library': 'megatron'}, vocab_file='/opt/data/tokenizers/megatron/gpt2-vocab.json', merges_file='/opt/data/tokenizers/megatron/gpt2-merges.txt')
old = IndexedDataset('/opt/data/datasets/train/test_text_document')
new = IndexedDataset(str(base / 'dclm_text_document'))
with (base / 'dclm_text.jsonl').open() as source_file:
    rows = [json.loads(line)['text'] for line in source_file]
assert len(new) == len(rows)
for i, text in enumerate(rows):
    ids = new[i].tolist()
    assert ids[-1] == tok.eod, i
    assert ids[:-1] == tok.tokenize(text), i
    assert tok.detokenize(ids[:-1]) == text, i
result = {'documents': len(new), 'tokens_with_eod': int(new.sequence_lengths.sum()), 'all_documents_token_ids_and_decoded_text_match': True, 'old_fixture_decoded_sample': tok.detokenize(old[0].tolist()), 'decoded_sample': tok.detokenize(new[0].tolist())[:1200], 'hashes': {str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'dclm_source.jsonl', base/'dclm_text.jsonl', base/'dclm_text_document.bin', base/'dclm_text_document.idx', Path('/opt/data/tokenizers/megatron/gpt2-vocab.json'), Path('/opt/data/tokenizers/megatron/gpt2-merges.txt')]}}
(base/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
