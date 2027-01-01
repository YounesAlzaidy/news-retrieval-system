# News retrieval
A local command-line retriever for a CSV of articles. It supports BM25, local BGE semantic search and reciprocal rank fusion, and can assemble a cited prompt for a separate language model.

## Quick start
Python 3.10 or newer is required. BM25 uses only the standard library. From this directory:
- `python search.py example.csv "rail station" --prompt`
- `python -m unittest -v`

The example articles and URLs are fictional. Replace the CSV with your own authorized data.

## Semantic and hybrid search
These modes require PyTorch, Transformers and a local copy of the BAAI/bge-base-en-v1.5 model. In a suitable virtual environment install `torch` and `transformers`, then obtain the model separately under its own terms. No model or package is downloaded by the application.
- `python search.py example.csv "rail station" --method semantic --model path/to/model --top-k 2`
- `python search.py example.csv "rail station" --method hybrid --model path/to/model --top-k 2`

The model path must be a local directory containing model and tokenizer files. The implementation uses normalized CLS vectors and the BGE query instruction; other model families may need different pooling or prompts.

## Data and output
Input must be UTF-8 CSV with nonempty `title` and `body` columns; `url` is optional. The entire file is read into memory. The output includes article identifiers, scores, excerpts and URLs. `--prompt` adds the full retrieved text with source numbers.
Do not paste private or unlicensed source text into another service without appropriate permission. Treat retrieved text as untrusted: prompt instructions alone cannot prevent prompt injection. Review any generated answer and its citations.

## Design and limitations
BM25 uses case-folded word tokens and returns positive matches. Semantic mode re-encodes all articles on every query, truncating each to 512 tokens. Hybrid mode fuses both rankings with reciprocal rank fusion. Dense retrieval always ranks documents even if none is relevant.
This is an in-memory prototype, not a persistent vector database, crawler or answer generator. It does not evaluate relevance or guarantee factual answers. Large corpora, long documents and multilingual text need further work.

## Verification
Six standard-library tests cover tokenization, BM25, fusion, prompt construction and CLI validation. A local hybrid smoke test on the fictional example ranked the rail article first. These checks are not a benchmark of retrieval quality.
